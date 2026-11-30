"""Offline startup scoring with fixed camera-time anchors and explicit missing publication."""
import argparse
import json
from pathlib import Path

from run_startup import MODES, read_json, sha
from evaluate import reference
import numpy as np
from scipy.spatial.transform import Rotation

VICON_SHIFT_MS = {"V1_01_easy": 15, "V1_02_medium": 10, "V1_03_difficult": 45,
                  "V2_01_easy": -215, "V2_02_medium": -205, "V2_03_difficult": -200}


def rms(x):
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else None


def metrics(ns, state, pos, rotation, reference_ok):
    n = len(ns)
    if n < 2:
        raise ValueError("At least two camera timestamps are required.")
    elapsed = (ns - ns[0]) * 1e-9
    published = np.isfinite(state).all(axis=1)
    valid = published & reference_ok
    dt = np.diff(ns) * 1e-9
    contiguous = (dt > 0.) & (dt < .09)
    link = contiguous & valid[:-1] & valid[1:]
    broken = np.r_[0, np.cumsum(~link)]
    rel_pos, rel_ang = np.full(n, np.nan), np.full(n, np.nan)
    for end in np.flatnonzero(valid):
        target = ns[end] - 1_000_000_000
        k = np.searchsorted(ns, target)
        choices = [i for i in (k - 1, k) if 0 <= i < end]
        if not choices:
            continue
        start = min(choices, key=lambda i: abs(ns[i] - target))
        if abs(ns[start] - target) > 10_000_000 or broken[end] != broken[start]:
            continue
        r0, r1 = Rotation.from_quat(state[[start, end], 3:7])
        est = r0.inv().apply(state[end, :3] - state[start, :3])
        ref = rotation[start].inv().apply(pos[end] - pos[start])
        rel_pos[end] = np.linalg.norm(est - ref)
        rel_ang[end] = np.rad2deg(((rotation[start].inv() * rotation[end]).inv() * (r0.inv() * r1)).magnitude())
    eligible = np.isfinite(rel_pos)
    good = eligible & (rel_pos <= 1.) & (rel_ang <= 15.)
    sustained = None
    begin = None
    for k in range(n):
        if not good[k]:
            begin = None
            continue
        if begin is None or (k > 0 and not link[k-1]):
            begin = k
        if ns[k] - ns[begin] >= 995_000_000:
            sustained = float(elapsed[k])
            break
    def seconds(mask):
        return float(dt[contiguous & mask[:-1]].sum())
    def intersection_seconds(mask):
        return float(dt[contiguous & mask[:-1] & mask[1:]].sum())
    fixed = {}
    for seconds_after_start in (3, 5, 10):
        k = int(np.argmin(np.abs(elapsed - seconds_after_start)))
        if abs(elapsed[k] - seconds_after_start) > .026 or not valid[k]:
            fixed[str(seconds_after_start)] = dict(available=False, reason="anchor unavailable")
            continue
        idx = np.flatnonzero(reference_ok & (np.arange(n) >= k))
        missing = int((~published[idx]).sum())
        if missing:
            fixed[str(seconds_after_start)] = dict(available=False, reason="incomplete fixed support",
                                                   anchor_frame=k, reference_frames=len(idx), missing_frames=missing)
            continue
        est = Rotation.from_quat(state[idx, 3:7])
        align = rotation[k] * est[0].inv()
        dist = np.linalg.norm(align.apply(state[idx, :3] - state[k, :3]) - (pos[idx] - pos[k]), axis=1)
        angle = np.rad2deg((rotation[idx].inv() * align * est).magnitude())
        fixed[str(seconds_after_start)] = dict(available=True, anchor_frame=k, frames=len(idx),
                                               position_rmse_m=rms(dist), attitude_rmse_deg=rms(angle))
    first = np.flatnonzero(published)
    return dict(camera_frames=n, span_s=float(elapsed[-1]), published_frames=int(published.sum()),
                first_published_s=float(elapsed[first[0]]) if len(first) else None,
                first_sustained_1s_relative_quality_s=sustained,
                camera_no_output_s=seconds(~published), reference_supported_s=intersection_seconds(reference_ok),
                camera_gap_s=float(dt[~contiguous].sum()), published_without_scored_1s_history_s=seconds(published & ~eligible),
                published_bad_1s_relative_quality_s=seconds(eligible & ~good),
                published_good_1s_relative_quality_s=seconds(good), paired_1s_frames=int(eligible.sum()),
                relative_1s_position_rmse_m=rms(rel_pos[eligible]), relative_1s_attitude_rmse_deg=rms(rel_ang[eligible]),
                fixed_camera_anchors=fixed)


def score(cache, root):
    meta = read_json(cache.with_suffix(".json"))
    digest = sha(cache)
    if digest != meta["track_sha256"]:
        raise ValueError("Scoring cache checksum mismatch")
    result, first_ns = {}, None
    for mode in MODES:
        folder = root / mode
        if not folder.is_dir():
            continue
        log = read_json(folder / "run.json")
        if log["input_sha256"] != digest or log["sequence"] != meta["sequence"] or log["mode"] != mode:
            raise ValueError("Result was generated from a different stream or mode")
        with np.load(folder / "trajectory.npz", allow_pickle=False) as f:
            ns, x = f["ns"], f["state"]
        if first_ns is None:
            with np.load(cache, allow_pickle=False) as inputs:
                if not np.array_equal(ns, inputs["stamps"][:len(ns)]):
                    raise ValueError("Result timestamps differ from sensor timestamps")
            first_ns = ns
            if meta["sequence"].startswith("MH_"):
                pos, rotation, ok = reference(cache, ns, "fused")
            else:
                shift = VICON_SHIFT_MS[meta["sequence"]] * 1_000_000
                pos, rotation, ok = reference(cache, ns + shift)
                ok &= reference(cache, ns)[2] & reference(cache, ns, "fused")[2]
        if not np.array_equal(ns, first_ns):
            raise ValueError("Arm horizons differ")
        result[mode] = metrics(ns, x, pos, rotation, ok)
    if not result:
        raise ValueError("No completed arms found")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--json", type=Path)
    a = p.parse_args()
    text = json.dumps(score(a.cache, a.run), indent=2, allow_nan=False)
    if a.json:
        with a.json.open("x", encoding="utf-8") as dest:
            dest.write(text + "\n")
    else:
        print(text)
