"""Replay native callbacks in timestamp order and optionally audit or vary measurement covariance."""
import argparse
from collections import Counter, namedtuple
from contextlib import redirect_stdout
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import zipfile

import numpy as np
import psutil
from scipy.spatial.transform import Rotation

from covariance import NATIVE, effective, for_update, null_basis, score, sigma_rows, square_root_score

Imu = namedtuple("Imu", "timestamp angular_velocity linear_acceleration")
Stereo = namedtuple("Stereo", "timestamp features")
Obs = namedtuple("Obs", "id u0 v0 u1 v1")
ORDER = ["frame", "phase", "feature", "reason", "dof", "nis", "threshold", "n_views"]
PIN = {"msckf.py": "9887ee3281e40d7a2fc0c0140f920e9a6ab87926", "feature.py": "894e2f80ae9f9fa7137e325762ad7ad95bf430bf",
       "utils.py": "aab8f9fdfd69f996d9433d1167f752b7adc37492", "config.py": "097bb25554993655c7a0e0cb22dd066a2f29c3ff",
       "image.py": "df15dfdcf35dff7d271fbf0ddbc86fd7ed87a43f"}


def load_upstream(source):
    for filename, git_blob in PIN.items():
        raw = (source/filename).read_bytes()
        b = (f"blob {len(raw)}\0").encode()+raw
        if hashlib.sha1(b).hexdigest() != git_blob:
            raise ValueError(f"Upstream file mismatch: {filename}. Use a checkout with original line endings.")
    sys.path.insert(0, str(source.resolve()))
    import msckf
    return msckf


def config_from_trace(d):
    def convert(v, key=""):
        if isinstance(v, list):
            return np.asarray(v, dtype=int if key.endswith("_resolution") else float)
        if isinstance(v, dict):
            return SimpleNamespace(**{k: convert(x, k) for k, x in v.items()})
        return v
    return convert(d)


def write_packet(archive, phase, frame, frozen, packets):
    if not packets:
        return
    P, state, cam_ids, clone_states = frozen
    names = ["indices", "hx", "hf", "r", "q"]
    arrays = {k: np.concatenate([p[k] for p in packets]) for k in names}
    for k in ["fid", "dof", "accept"]:
        arrays[k] = np.array([p[k] for p in packets])
    arrays.update(P=P, state=state, cam_ids=cam_ids, clone_states=clone_states,
                  offsets=np.r_[0, np.cumsum([len(p["indices"]) for p in packets])])
    b = io.BytesIO()
    np.savez(b, **arrays)
    archive.writestr(f"{frame:05d}_{phase}.npz", b.getvalue())


def instrument(module, weight, gate, writer, archive, stride, counters):
    class Instrumented(module.MSCKF):
        def add_feature_observations(self, msg):
            self.frame_by_clone[self.state_server.imu_state.id] = self.frame
            super().add_feature_observations(msg)

        def _start(self, phase):
            self.phase = phase
            self.reasons = {}
            self.records = []
            self.frozen = None
            self.capture = archive is not None and self.frame % stride == 0

        def _finish(self):
            if self.frozen is not None:
                write_packet(archive, self.phase, self.frame, self.frozen, self.records)
            for fid, (reason, dof, nis, threshold, n) in self.reasons.items():
                counters[reason] += 1
                if writer:
                    writer.writerow([self.frame, self.phase, fid, reason, dof, nis, threshold, n])

        def _candidate(self, fid, n, initial):
            self.reasons[fid] = (initial, "", "", "", n)

        def remove_lost_features(self):
            self._start("lost")
            if writer:
                cur = self.state_server.imu_state.id
                for fid, f in self.map_server.items():
                    if cur not in f.observations:
                        n = len(f.observations)
                        self._candidate(fid, n, "too_short" if n < 3 else "row_cap")
            super().remove_lost_features()
            self._finish()

        def find_redundant_cam_states(self):
            rm = super().find_redundant_cam_states()
            if writer:
                for fid, f in self.map_server.items():
                    n = sum(idx in f.observations for idx in rm)
                    if n:
                        self._candidate(fid, n, "single_prune_view" if n == 1 else "ineligible")
            return rm

        def prune_cam_state_buffer(self):
            self._start("prune")
            super().prune_cam_state_buffer()
            self._finish()
            keep = self.state_server.cam_states
            self.frame_by_clone = {k: v for k, v in self.frame_by_clone.items() if k in keep}

        def feature_jacobian(self, fid, cam_ids):
            ss = self.state_server
            ids = [i for i in cam_ids if i in self.map_server[fid].observations]
            states = list(ss.cam_states)
            indices = np.array([states.index(i) for i in ids], dtype="int32")
            local_h, local_f, local_r = map(np.asarray, zip(*(self.measurement_jacobian(i, fid) for i in ids)))
            rows = 4*len(ids)
            h = np.zeros((rows, len(ss.state_cov)))
            for j, k in enumerate(indices):
                h[4*j:4*j+4, 21+6*k:27+6*k] = local_h[j]
            hf = local_f.reshape(rows, 3)
            res = local_r.reshape(rows)
            quality = np.asarray([self.qualities[self.frame_by_clone[i]][fid] for i in ids])
            fixed = null_basis(hf)
            hp = fixed.T@h
            r0 = fixed.T@res
            self.last = (fid, indices, hp, r0, fixed, quality)
            if self.capture:
                if self.frozen is None:
                    imu = ss.imu_state
                    x = np.r_[imu.position, imu.orientation, imu.velocity, imu.gyro_bias,
                              imu.acc_bias, imu.R_imu_cam0.ravel(), imu.t_cam0_imu]
                    clones = np.asarray([np.r_[c.position, c.orientation, c.position_null,
                                        c.orientation_null] for c in ss.cam_states.values()])
                    self.frozen = (ss.state_cov.copy(), x, np.array(states), clones)
                self.raw = dict(fid=fid, indices=indices, hx=local_h, hf=local_f, r=local_r, q=quality)
            if weight is None:
                return hp, r0
            return for_update(h, hf, res, sigma_rows(quality, weight))

        def gating_test(self, h, r, dof):
            fid, idx, hp, rp, basis, q = self.last
            v = sigma_rows(q, gate)
            if gate is None:
                cov = hp@self.state_server.state_cov@hp.T+NATIVE**2*np.eye(len(rp))
                nis = float(rp@np.linalg.solve(cov, rp))
            else:
                cov = effective(basis, hp@self.state_server.state_cov@hp.T, v)
                try:
                    nis, _ = score(cov, rp)
                except np.linalg.LinAlgError:
                    nis, _, details = square_root_score(hp, self.state_server.state_cov, basis, v, rp)
                    counters["square_root_gate_evaluations"] += 1
                    if not hasattr(self, "numerical_events"):
                        self.numerical_events = []
                    self.numerical_events.append(
                        dict(frame=self.frame, phase=self.phase, feature=int(fid), nis=nis, **details))
            threshold = self.chi_squared_test_table[dof]
            ok = nis < threshold
            self.reasons[fid] = ("accept" if ok else "gate_reject", dof, nis, threshold, len(idx))
            if self.capture:
                self.raw.update(dof=dof, accept=ok)
                self.records.append(self.raw)
            return ok

    return Instrumented


def main():
    p = argparse.ArgumentParser()
    p.add_argument("upstream", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--weight", default="native")
    p.add_argument("--gate", default="native")
    p.add_argument("--models", type=Path)
    p.add_argument("--audit", action="store_true")
    p.add_argument("--original", action="store_true")
    p.add_argument("--stride", type=int, default=13)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    module = load_upstream(a.upstream)
    info = json.loads(a.cache.with_suffix(".json").read_text())
    if hashlib.file_digest(a.cache.open("rb"), "sha256").hexdigest() != info["track_sha256"]:
        raise ValueError("Frontend cache hash mismatch")
    cfg = config_from_trace(info["config"])
    cfg.observation_noise = float(cfg.observation_noise)
    assert cfg.observation_noise == NATIVE**2
    models = json.loads(a.models.read_text())["models"] if a.models else {}

    def model(name):
        return None if name == "native" else np.array(models[name])
    weight = model(a.weight)
    gate = model(a.gate)
    with np.load(a.cache) as d:
        arrays = {k: d[k] for k in ("stamps", "imu_ns", "imu", "ptr", "ids", "z", "quality")}
    stamps = arrays["stamps"]
    it = arrays["imu_ns"]
    imu = arrays["imu"]
    ptr = arrays["ptr"]
    ids = arrays["ids"]
    obs = arrays["z"]
    q = arrays["quality"]
    if a.limit:
        stamps = stamps[:a.limit]
    counts = Counter()
    import gzip
    stream = gzip.open(a.out/"candidates.csv.gz", "wt", newline="") if a.audit else None
    writer = csv.writer(stream) if stream else None
    if writer:
        writer.writerow(ORDER)
    archive = zipfile.ZipFile(a.out/"packets.zip", "w", compression=zipfile.ZIP_DEFLATED,
                              compresslevel=2) if a.audit else None
    typ = module.MSCKF if a.original else instrument(module, weight, gate, writer, archive, a.stride, counts)
    core = typ(cfg)
    module.IMUState.next_id = 0
    # Log upstream pre-gate rejection paths without changing their decisions.
    if a.audit:
        for method, reason in (("check_motion", "insufficient_motion"), ("initialize_position", "triangulation_failed")):
            orig = getattr(module.Feature, method)

            def observed(self, *args, _method=orig, _reason=reason):
                ok = _method(self, *args)
                if not ok and self.id in core.reasons:
                    _, d, ns, t, n = core.reasons[self.id]
                    core.reasons[self.id] = (_reason, d, ns, t, n)
                return ok
            setattr(module.Feature, method, observed)
    core.qualities = {}
    core.frame_by_clone = {}
    ip = 0
    data = []
    resets = []
    hard = None
    proc = psutil.Process()
    rss = proc.memory_info().rss
    quiet = open(os.devnull, "w")
    times = []
    start = time.perf_counter()
    try:
        for frame, ns in enumerate(stamps):
            tick = time.perf_counter()
            core.frame = frame
            while ip < len(it) and it[ip] <= ns:
                core.imu_callback(Imu(int(it[ip])*1e-9, imu[ip, :3], imu[ip, 3:]))
                ip += 1
            sl = slice(ptr[frame], ptr[frame+1])
            msg = Stereo(int(ns)*1e-9, [Obs(int(fid), *z) for fid, z in zip(ids[sl], obs[sl])])
            if not a.original:
                core.qualities[frame] = {int(fid): qq for fid, qq in zip(ids[sl], q[sl])}
            with redirect_stdout(quiet):
                out = core.feature_callback(msg)
            if out is None:
                data.append(np.full(10, np.nan))
            else:
                row = np.r_[out.pose.t, Rotation.from_matrix(out.pose.R).as_quat(), out.velocity]
                if not np.all(np.isfinite(row)):
                    raise FloatingPointError("nonfinite pose")
                data.append(row)
                if not core.state_server.cam_states:
                    resets.append(frame)
            if not a.original:
                for old in set(core.qualities).difference(core.frame_by_clone.values()):
                    del core.qualities[old]
            rss = max(rss, proc.memory_info().rss)
            times.append(time.perf_counter()-tick)
    except Exception as ex:
        import traceback
        hard = dict(frame=frame, error=repr(ex), trace=traceback.format_exc())
    finally:
        elapsed = time.perf_counter()-start
        quiet.close()
        if archive:
            archive.close()
        if stream:
            stream.close()
    data.extend([np.full(10, np.nan) for _ in range(len(stamps)-len(data))])
    np.savez_compressed(a.out/"trajectory.npz", ns=stamps, state=np.asarray(data),
                        seconds=times, resets=np.asarray(resets, dtype=int))
    meta = dict(sequence=info["sequence"], original=a.original, weight=a.weight, gate=a.gate, frames=len(stamps),
                published=int(np.isfinite(np.asarray(data)[:, 0]).sum()), wall_sec=elapsed,
                process_peak_rss_bytes=__import__("resource").getrusage(__import__(
                    "resource").RUSAGE_SELF).ru_maxrss*1024 if sys.platform.startswith("linux") else rss,
                sampled_rss_bytes=rss, frame_p50_ms=float(np.median(times)*1000) if times else None,
                frame_p95_ms=float(np.quantile(times, .95)*1000) if times else None,
                input_imu_used=ip, audit=a.audit, packet_frame_stride=a.stride, reset_frames=resets,
                gate_and_eligibility_counts=dict(counts), numerical_events=getattr(core, "numerical_events", []), failure=hard)
    (a.out/"run.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta))
    if hard:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
