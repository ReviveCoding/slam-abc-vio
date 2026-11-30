import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import yaml


def reference(cache, ns, kind="raw_vicon"):
    if kind not in ("raw_vicon", "fused"):
        raise ValueError(kind)
    meta = json.loads(cache.with_suffix(".json").read_text())
    sensor_key = "vicon0" if kind == "raw_vicon" else "state_groundtruth_estimate0"
    sensor = yaml.safe_load(meta["sensors"][sensor_key])
    Tbs = np.asarray(sensor['T_BS']['data']).reshape(4, 4)
    with np.load(cache) as d:
        stamp = d['vicon_ns'] if kind == 'raw_vicon' else d['gt_ns']
        v = d['vicon'] if kind == 'raw_vicon' else d['gt'][:, :7]
    if len(v[0]) != 7:
        raise ValueError("Independent six-axis Vicon reference unavailable")
    if not np.all(np.diff(stamp) > 0):
        raise ValueError("Nonmonotonic reference")
    # File data = pose of tracked sensor in reference frame, T_RS. T_RB = T_RS inv(T_BS).
    trans = v[:, :3]
    Rs = Rotation.from_quat(v[:, [4, 5, 6, 3]]).as_matrix()
    inv = np.linalg.inv(Tbs)
    tb = trans+Rs@inv[:3, 3]
    rb = Rs@inv[:3, :3]
    base = stamp[0]
    s = (stamp-base)*1e-9
    x = (ns-base)*1e-9
    i = np.searchsorted(stamp, ns).clip(1, len(stamp)-1)
    ok = (ns >= stamp[0]) & (ns <= stamp[-1]) & ((stamp[i]-stamp[i-1]) <= 30_000_000)
    exact = stamp[np.searchsorted(stamp, ns).clip(0, len(stamp)-1)] == ns
    ok |= exact
    xp = np.clip(x, s[0], s[-1])
    pos = np.array([np.interp(xp, s, tb[:, k]) for k in range(3)]).T
    rot = Slerp(s, Rotation.from_matrix(rb))(xp)
    return pos, rot, ok


def alignment(state, cache, ns, kind="raw_vicon"):
    pos, rot, ref_ok = reference(cache, ns, kind)
    valid = ref_ok & np.isfinite(state[:, 0])
    i = np.flatnonzero(valid)[0]
    R = rot[i]*Rotation.from_quat(state[i, 3:7]).inv()
    return R, pos[i]-R.apply(state[i, :3]), i


def rms(x):
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else None


def trajectory(cache, path, kind="raw_vicon", shift_ms=0):
    with np.load(path/'trajectory.npz') as d:
        ns = d['ns']
        x = d['state']
    reference_ns = ns+int(shift_ms*1e6)
    gps, gr, ref = reference(cache, reference_ns, kind)
    valid = ref & np.isfinite(x[:, 0])
    idx = np.flatnonzero(valid)
    m = json.loads((path/'run.json').read_text())
    if not len(idx):
        return dict(reference_frames=int(ref.sum()), matched=0, hard_failure=m['failure'])
    R, t, anchor = alignment(x, cache, reference_ns, kind)
    pos = R.apply(x[idx, :3])+t
    rot = R*Rotation.from_quat(x[idx, 3:7])
    e = np.linalg.norm(pos-gps[idx], axis=1)
    a = (gr[idx].inv()*rot).magnitude()
    delta = []
    rot_err = []
    # All frame pairs whose timestamp difference is 1s +/- 10ms, using valid endpoints only.
    for j0 in idx:
        k = np.searchsorted(ns, ns[j0]+1_000_000_000)
        candidates = [j for j in (k-1, k) if j0 < j < len(ns)]
        if not candidates:
            continue
        j = min(candidates, key=lambda v: abs(int(ns[v]-ns[j0])-1_000_000_000))
        if abs(int(ns[j]-ns[j0])-1_000_000_000) > 10_000_000 or not valid[j]:
            continue
        a0, a1 = Rotation.from_quat(x[[j0, j], 3:7])
        po = a0.inv().apply(x[j, :3]-x[j0, :3])
        pg = gr[j0].inv().apply(gps[j]-gps[j0])
        delta.append(np.linalg.norm(po-pg))
        rot_err.append(((gr[j0].inv()*gr[j]).inv()*(a0.inv()*a1)).magnitude())
    # Predetermined tracking-quality failure: >1 m or >15 deg. Report as a diagnostic.
    bad = (e > 1.) | (np.rad2deg(a) > 15)
    mask = np.zeros(len(ns), bool)
    mask[idx] = bad
    adjacent = valid[:-1] & valid[1:]
    onsets = int(np.sum(mask[1:] & ~mask[:-1] & adjacent))+int(bad[0])
    recovery = int(np.sum(~mask[1:] & mask[:-1] & adjacent))
    dur = np.diff(ns)*1e-9
    return dict(reference_kind=kind, relative_reference_shift_ms=shift_ms, frames=len(ns), seq_s=float((ns[-1]-ns[0])*1e-9), published=m['published'], reference_frames=int(ref.sum()), matched=len(idx),
                anchor_frame=int(anchor), anchor_ns=int(ns[anchor]), matched_begin_ns=int(ns[idx[0]]), matched_end_ns=int(ns[idx[-1]]),
                position_rmse_m=rms(e), attitude_rmse_deg=rms(np.rad2deg(a)), endpoint_m=float(e[-1]),
                rpe_1s_translation_m=rms(delta), rpe_1s_rotation_deg=rms(np.rad2deg(rot_err)), rpe_pairs=len(delta),
                matched_seconds=float(np.sum(dur[adjacent])),
                ref_supported_seconds=float(np.sum(dur[ref[:-1] & ref[1:]])), quality_failure_frames=int(bad.sum()), quality_failure_onsets=onsets,
                quality_recoveries=recovery, quality_failure_seconds=float(np.sum(dur[mask[:-1] & adjacent])),
                no_output_frames=int(np.sum(~np.isfinite(x[:, 0]))), resets=len(m['reset_frames']), hard_failure=m['failure'],
                backend_s=m['wall_sec'], backend_peak_rss_mib=m['process_peak_rss_bytes']/2**20)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("run", type=Path)
    a = p.parse_args()
    print(json.dumps(trajectory(a.cache, a.run), indent=2))
