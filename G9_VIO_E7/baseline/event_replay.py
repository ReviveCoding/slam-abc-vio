"""Paired native MSCKF ablations on an identical process image at measurement_update."""

import os

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import csv
import gzip
import hashlib
import json
import pickle
import subprocess
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

PHASES = ("lost", "prune")
ONSET = 93
HORIZON_NS = 10_000_000_000


def selected_events(root):
    with gzip.open(root / "results/test_native/candidates.csv.gz", "rt") as f:
        events = {
            (int(r["frame"]), r["phase"])
            for r in csv.DictReader(f)
            if r["reason"] == "accept" and int(r["frame"]) <= ONSET
        }
    return sorted(events, key=lambda e: (e[0], PHASES.index(e[1])))


def json_write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def read_stream(root, seq, replay):
    path = root / "data" / f"{seq}.npz"
    meta = json.loads(path.with_suffix(".json").read_text())
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != meta["track_sha256"]:
            raise ValueError("Input observation cache hash mismatch")
    with np.load(path, allow_pickle=False) as cache:
        stream = {k: cache[k] for k in ("stamps", "imu_ns", "imu", "ptr", "ids", "z")}
    return stream, replay.config_from_trace(meta["config"])


def add_imu(est, stream, last, now, replay):
    times, values = stream["imu_ns"], stream["imu"]
    end = int(np.searchsorted(times, now, side="right"))
    for j in range(last, end):
        est.imu_callback(replay.Imu(int(times[j]) * 1e-9, values[j, :3], values[j, 3:]))
    return end


def feature_msg(stream, frame, replay):
    lo, hi = stream["ptr"][frame : frame + 2]
    return replay.Stereo(
        int(stream["stamps"][frame]) * 1e-9,
        [replay.Obs(int(i), *z) for i, z in zip(stream["ids"][lo:hi], stream["z"][lo:hi])],
    )


def output_row(result):
    if result is None:
        return np.full(10, np.nan)
    row = np.r_[result.pose.t, Rotation.from_matrix(result.pose.R).as_quat(), result.velocity]
    if not np.isfinite(row).all():
        raise FloatingPointError("Nonfinite published state")
    return row


def imu_summary(est):
    imu = est.state_server.imu_state
    return (
        imu.position.copy(),
        imu.velocity.copy(),
        imu.orientation.copy(),
        imu.gyro_bias.copy(),
        imu.acc_bias.copy(),
        np.diag(est.state_server.state_cov).copy(),
    )


def run_pair(base, source, output, frame, phase, sham):
    sys.path.insert(0, str(base.resolve()))
    import replay

    module = replay.load_upstream(source)
    stream, config = read_stream(base, "V2_01_easy", replay)
    stamps = stream["stamps"]
    last = int(np.searchsorted(stamps, stamps[frame] + HORIZON_NS, side="right") - 1)
    if int(stamps[last] - stamps[frame]) != HORIZON_NS:
        raise ValueError("No exact 10-second endpoint")
    label = f"{frame:03d}_{phase}" + ("_sham" if sham else "")
    out = output / label
    out.mkdir(parents=True, exist_ok=True)
    gates, resets, trajectory = [], [], []
    split_pid = None
    meta = {}

    class Observed(module.MSCKF):
        def remove_lost_features(self):
            self.phase = "lost"
            return super().remove_lost_features()

        def prune_cam_state_buffer(self):
            self.phase = "prune"
            return super().prune_cam_state_buffer()

        def feature_jacobian(self, fid, cam_ids):
            self.fid = fid
            return super().feature_jacobian(fid, cam_ids)

        def gating_test(self, H, r, dof):
            ok = super().gating_test(H, r, dof)
            gates.append((self.frame, PHASES.index(self.phase), self.fid, dof, int(ok)))
            return ok

        def measurement_update(self, H, r):
            nonlocal split_pid, meta
            if (self.frame, self.phase) != (frame, phase) or not len(r):
                return super().measurement_update(H, r)
            if split_pid is not None:
                raise RuntimeError("Duplicate nonempty update at selected point")
            # Copy the live Python stack and heap, including aliased FEJ arrays,
            # feature/clone cleanup cursors and class-level state, at this call.
            split_pid = os.fork()
            apply_update = split_pid != 0 or sham
            digest_source = (
                self.config,
                self.state_server,
                self.map_server,
                self.imu_msg_buffer,
                self.tracking_rate,
                self.is_gravity_set,
                self.is_first_img,
                self.chi_squared_test_table,
                module.IMUState.next_id,
                module.IMUState.gravity,
                module.IMUState.T_imu_body,
                module.CAMState.R_cam0_cam1,
                module.CAMState.t_cam0_cam1,
                module.Feature.R_cam0_cam1,
                module.Feature.t_cam0_cam1,
                H,
                r,
            )
            digest = hashlib.sha256(pickle.dumps(digest_source, protocol=5)).hexdigest()
            before = imu_summary(self)
            if apply_update:
                super().measurement_update(H, r)
            after = imu_summary(self)
            correction_deg = (
                Rotation.from_quat(before[2]).inv() * Rotation.from_quat(after[2])
            ).magnitude()
            meta = {
                "frame": frame,
                "phase": phase,
                "last": last,
                "sham": sham,
                "update_applied": apply_update,
                "signature": digest,
                "prior_gate_count": len(gates),
                "rows": len(r),
                "state_dimension": H.shape[1],
                "position_step_m": float(np.linalg.norm(after[0] - before[0])),
                "velocity_step_mps": float(np.linalg.norm(after[1] - before[1])),
                "attitude_step_deg": float(np.rad2deg(correction_deg)),
                "gyro_bias_step_radps": float(np.linalg.norm(after[3] - before[3])),
                "acc_bias_step_mps2": float(np.linalg.norm(after[4] - before[4])),
                "diagnostic_diagonal_cov_change": float(np.linalg.norm(after[5] - before[5])),
            }

    module.IMUState.next_id = 0
    est = Observed(config)
    status = 0
    try:
        ip = 0
        with open(os.devnull, "w") as quiet, redirect_stdout(quiet):
            for k in range(last + 1):
                est.frame = k
                ip = add_imu(est, stream, ip, stamps[k], replay)
                result = est.feature_callback(feature_msg(stream, k, replay))
                trajectory.append(output_row(result))
                if result is not None and not est.state_server.cam_states:
                    resets.append(k)
        if split_pid is None or not meta:
            raise RuntimeError("Selected measurement update was never reached")
        arm = "clone" if split_pid == 0 else "keep"
        np.savez_compressed(
            out / f"{arm}.npz",
            ns=stamps[: last + 1],
            state=np.stack(trajectory),
            gates=np.asarray(gates, dtype="int32").reshape(-1, 5),
            resets=np.array(resets, dtype=int),
        )
        json_write(out / f"{arm}.json", dict(meta, imu_count=ip, frames=len(trajectory)))
    except BaseException:  # noqa: BLE001 - release both process copies on interruption
        traceback.print_exc()
        status = 1
    if split_pid == 0:
        os._exit(status)
    if split_pid is not None:
        _, child = os.waitpid(split_pid, 0)
        if os.waitstatus_to_exitcode(child) != 0:
            status = 1
    if status:
        raise RuntimeError(f"Incomplete pair {label}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--case", nargs=2, metavar=("FRAME", "PHASE"))
    p.add_argument("--sham", action="store_true")
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    if args.case:
        run_pair(args.base, args.source, args.output, int(args.case[0]), args.case[1], args.sham)
        return
    jobs = [(f, ph, False) for f, ph in selected_events(args.base)] + [(81, "prune", True)]

    def run(job):
        frame, phase, sham = job
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            str(args.base),
            str(args.source),
            str(args.output),
            "--case",
            str(frame),
            phase,
        ]
        if sham:
            command.append("--sham")
        subprocess.run(command, check=True)
        print(f"{frame:03d} {phase} " + ("sham" if sham else "paired"), flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run, jobs))


if __name__ == "__main__":
    main()
