"""Replay G9 E7 on the same feature/IMU stream as E6. Scoring is a separate command."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "baseline"
sys.path.insert(0, str(BASE))
from event_replay import add_imu, feature_msg, output_row
from method import visual_extension
from policies import MotionEvidence, estimator_type
import replay
from startup import Startup

MODES = ("A", "fixed_g", "wait_rest", "stereo_imu")
SENSOR_KEYS = ("stamps", "imu_ns", "imu", "ptr", "ids", "z", "quality")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def json_val(value):
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    raise TypeError(type(value).__name__)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=json_val) + "\n", encoding="utf-8")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_sensors(path):
    info = read_json(path.with_suffix(".json"))
    if sha(path) != info["track_sha256"]:
        raise ValueError("Sensor cache checksum mismatch")
    with np.load(path, allow_pickle=False) as archive:
        stream = {k: archive[k] for k in SENSOR_KEYS}
    t, it, ptr = stream["stamps"], stream["imu_ns"], stream["ptr"]
    if len(t) == 0 or len(it) < 2 or np.any(np.diff(t) <= 0) or np.any(np.diff(it) <= 0):
        raise ValueError("Missing or nonmonotonic sensor times")
    if len(ptr) != len(t) + 1 or ptr[0] != 0 or np.any(np.diff(ptr) < 0):
        raise ValueError("Invalid stereo frame index")
    if any(len(stream[k]) != ptr[-1] for k in ("ids", "z", "quality")) or stream["imu"].shape != (len(it), 6):
        raise ValueError("Inconsistent sensor lengths")
    return stream, info


def set_seed(core, mod, seed):
    imu = core.state_server.imu_state
    mod.IMUState.gravity = np.array([0., 0., -seed["gravity_m_s2"]])
    imu.gyro_bias = np.copy(seed["gyro_bias"])
    if seed["kind"] == "dynamic":
        imu.orientation = mod.to_quaternion(seed["rotation"].T)
        imu.velocity = np.copy(seed["velocity"])
        imu.acc_bias = np.copy(seed["acc_bias"])
        # Conservative pilot priors. These floors do not represent a fitted initialization covariance.
        cov = core.state_server.state_cov
        for sl, sd in ((slice(0, 3), np.deg2rad(5.)), (slice(6, 9), .75), (slice(9, 12), .25)):
            idx = np.arange(sl.start, sl.stop)
            cov[idx, idx] = np.maximum(cov[idx, idx], sd ** 2)
    else:
        imu.orientation = mod.from_two_vectors(-mod.IMUState.gravity, seed["accel"])
    imu.orientation_null = imu.orientation.copy()
    imu.velocity_null = imu.velocity.copy()
    imu.position_null = imu.position.copy()
    core.is_gravity_set = True


def replay_arm(stream, info, source, mode, limit=0):
    if mode not in MODES or limit < 0:
        raise ValueError("Invalid arm or frame limit")
    mod = replay.load_upstream(source)
    proto = read_json(BASE / "e6_protocol.json")
    rule = read_json(BASE / "stationary_protocol.json")
    cfg = replay.config_from_trace(info["config"])
    cfg.observation_noise = float(cfg.observation_noise)
    orig = replay.instrument(mod, None, None, None, None, 1, Counter())
    parent = visual_extension("full", proto["vision"]["rank_tolerance"], [])(orig)
    baseline = estimator_type(parent, mod, proto)
    class FixedGravity(baseline):
        def initialize_gravity_and_bias(self):
            super().initialize_gravity_and_bias()
            mod.IMUState.gravity = np.array([0., 0., -np.linalg.norm(cfg.gravity)])
    core = (FixedGravity if mode == "fixed_g" else baseline)(cfg)
    core.start("A", set())
    mod.IMUState.next_id = 0
    init = Startup(cfg, mode) if mode in ("wait_rest", "stereo_imu") else None
    detector, seed_log, decision_log = None, None, []
    ns = stream["stamps"][:limit or None]
    x = np.full((len(ns), 10), np.nan)
    cov = np.full((len(ns), 2, 3, 3), np.nan)
    ip = 0
    with open(os.devnull, "w") as quiet, redirect_stdout(quiet):
        for frame, stamp in enumerate(ns):
            previous_ip = ip
            lo, hi = stream["ptr"][frame:frame+2]
            ids, z = stream["ids"][lo:hi], stream["z"][lo:hi]
            if init is not None and not core.is_gravity_set:
                ip = int(np.searchsorted(stream["imu_ns"], stamp, side="right"))
                proposal = init.observe(int(stamp), ids, z, stream["imu_ns"][previous_ip:ip], stream["imu"][previous_ip:ip])
                if proposal is None:
                    continue
                set_seed(core, mod, proposal)
                seed_log = dict(frame=frame, stamp=int(stamp), **proposal)
            else:
                ip = add_imu(core, stream, previous_ip, stamp, replay)
                if core.is_gravity_set and seed_log is None:
                    imu = core.state_server.imu_state
                    seed_log = dict(frame=frame, stamp=int(stamp), kind=mode, gyro_bias=imu.gyro_bias.copy(),
                                    gravity_m_s2=float(np.linalg.norm(mod.IMUState.gravity)))
            decision = None
            if core.is_gravity_set:
                if detector is None:
                    detector = MotionEvidence(rule, cfg, core.state_server.imu_state.gyro_bias, np.linalg.norm(mod.IMUState.gravity))
                decision = detector.observe(frame, int(stamp), ids, z, stream["imu"][previous_ip:ip], proto["detector"])
            core.frame, core.decision = frame, decision
            core.qualities[frame] = {int(i): q for i, q in zip(ids, stream["quality"][lo:hi])}
            pose = core.feature_callback(feature_msg(stream, frame, replay))
            for old in set(core.qualities).difference(core.frame_by_clone.values()):
                del core.qualities[old]
            if pose is not None:
                x[frame] = output_row(pose)
                p = core.state_server.state_cov
                cov[frame] = (p[12:15, 12:15], p[6:9, 6:9])
            if decision is not None:
                decision_log.append(core.decision)
    log = dict(sequence=info["sequence"], mode=mode, frames=len(ns),
               input_sha256=info["track_sha256"], source_blobs=replay.PIN,
               published=int(np.isfinite(x).all(axis=1).sum()), initialization=seed_log,
               reset_frames=[row["frame"] for row in core.reset_log],
               zupt_frames=[row["end"] for row in decision_log if row.get("applied")],
               preinit_blocks=init.events if init else [])
    return ns, x, cov, log


def run(cache, source, output, modes, limit):
    if output.exists():
        raise FileExistsError(f"Choose a new result directory: {output}")
    stream, info = load_sensors(cache)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=output.name + ".partial-", dir=output.parent))
    try:
        for mode in modes:
            ns, state, cov, log = replay_arm(stream, info, source, mode, limit)
            target = tmp / mode
            target.mkdir()
            np.savez_compressed(target / "trajectory.npz", ns=ns, state=state, cov_pv=cov,
                                resets=np.asarray(log["reset_frames"], dtype=int))
            write_json(target / "run.json", log)
            init = log["initialization"]
            print(mode, "published", log["published"], "of", len(ns),
                  "initialization", (init["kind"], init["frame"]) if init else "pending", flush=True)
        tmp.rename(output)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, default=ROOT.parent / "stereo_msckf")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--frames", type=int, default=0, help="0 replays the entire supplied cache")
    args = parser.parse_args()
    if len(set(args.modes)) != len(args.modes):
        parser.error("arm names must be unique")
    run(args.cache, args.upstream, args.out, args.modes, args.frames)
