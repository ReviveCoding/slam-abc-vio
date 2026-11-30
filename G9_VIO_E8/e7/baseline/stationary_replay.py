"""Closed-loop startup zero-velocity observation with a frozen stereo/IMU detector."""

import os

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import hashlib
import json
try:
    import resource
except ImportError:
    resource = None
import sys
import time
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from event_replay import add_imu, feature_msg, json_write, output_row


class StartupDetector:
    def __init__(self, protocol, config, gyro_bias, gravity_norm):
        self.params = protocol
        self.focal = np.r_[config.cam0_intrinsics[:2], config.cam1_intrinsics[:2]]
        self.gyro_bias = gyro_bias.copy()
        self.gravity_norm = gravity_norm
        self.anchor = None
        self.imu_blocks = []
        self.misses = 0
        self.released = False

    def observe(self, frame, stamp, ids, coordinates, imu_since_last):
        if self.released:
            return None
        if self.anchor is None:
            self.anchor = (frame, stamp, ids, coordinates)
            return None
        self.imu_blocks.append(imu_since_last)
        initial_frame, previous_stamp, previous_ids, previous_z = self.anchor
        delta_ns = stamp - previous_stamp
        if delta_ns < self.params["block_ns"] - 10_000_000:
            return None
        samples = np.concatenate(self.imu_blocks)
        common, old, new = np.intersect1d(previous_ids, ids, return_indices=True)
        flow = gyro = gravity_difference = None
        if len(common):
            flow_xy = ((coordinates[new] - previous_z[old]) * self.focal).reshape(-1, 2, 2)
            flow = float(np.median(np.linalg.norm(flow_xy, axis=2).max(axis=1)))
        if len(samples):
            gyro = float(np.linalg.norm(samples[:, :3].mean(axis=0) - self.gyro_bias))
            gravity_difference = abs(
                float(np.linalg.norm(samples[:, 3:].mean(axis=0))) - self.gravity_norm
            )
        accepted = bool(
            abs(delta_ns - self.params["block_ns"]) <= 10_000_000
            and len(common) >= self.params["min_tracks"]
            and len(samples)
            and flow <= self.params["max_flow_px"]
            and gyro <= self.params["max_mean_gyro_rad_s"]
            and gravity_difference <= self.params["max_gravity_difference_m_s2"]
        )
        self.misses = 0 if accepted else self.misses + 1
        self.released = self.misses >= self.params["release_after_nonqualifying_blocks"]
        self.anchor = (frame, stamp, ids, coordinates)
        self.imu_blocks.clear()
        return {
            "start": int(initial_frame),
            "end": frame,
            "dt_ns": int(delta_ns),
            "shared": len(common),
            "imu_samples": len(samples),
            "median_flow_px": flow,
            "mean_gyro_rad_s": gyro,
            "gravity_delta_m_s2": gravity_difference,
            "accepted": accepted,
            "released": self.released,
        }


def zero_velocity_observation(est, native_type, sd):
    H = np.zeros((3, len(est.state_server.state_cov)))
    # Match R_v = sd^2 I under the native scalar-noise measurement update.
    scale = np.sqrt(est.config.observation_noise) / sd
    H[:, 6:9] = scale * np.eye(3)
    r = -scale * est.state_server.imu_state.velocity.copy()
    native_type.measurement_update(est, H, r)


def run(base, source, cache, protocol_path, weight_name, mode, out, *, replay_frames=None, filter_extension=None):
    sys.path.insert(0, str(base.resolve()))
    import replay

    module = replay.load_upstream(source)
    params = json.loads(protocol_path.read_text())
    selective_path = protocol_path.with_name("selective_protocol.json")
    minimum_speed = None
    if mode == "selective":
        rule = json.loads(selective_path.read_text())
        minimum_speed = rule["minimum_speed_multiple_of_observation_sd"] * params["velocity_sd_m_s"]
    if (mode == "recorded_schedule") != (replay_frames is not None):
        raise ValueError(
            "A recorded schedule is required only for the retrospective crossed comparison"
        )
    use_stationary = mode != "off"
    info = json.loads(cache.with_suffix(".json").read_text())
    with cache.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != info["track_sha256"]:
            raise ValueError("Cache hash mismatch")
    with np.load(cache, allow_pickle=False) as data:
        stream = {k: data[k] for k in ("stamps", "imu_ns", "imu", "ids", "z", "quality", "ptr")}
    cfg = replay.config_from_trace(info["config"])
    cfg.observation_noise = float(cfg.observation_noise)
    if cfg.observation_noise != replay.NATIVE**2:
        raise ValueError("Unexpected native noise")
    models = json.loads((base / "results/models.json").read_text())["models"]
    weight = None if weight_name == "native" else np.asarray(models[weight_name])
    sense_counts, events = Counter(), []
    parent = replay.instrument(module, weight, None, None, None, 1, sense_counts)

    if filter_extension is not None:
        parent = filter_extension(parent)

    class Filter(parent):
        def prune_cam_state_buffer(self):
            super().prune_cam_state_buffer()
            if self.decision is not None and self.decision["accepted"]:
                v = self.state_server.imu_state.velocity
                self.decision["speed_before_m_s"] = float(np.linalg.norm(v))
                if replay_frames is not None:
                    self.decision["applied"] = self.frame in replay_frames
                    if not self.decision["applied"]:
                        return
                if minimum_speed is not None:
                    self.decision["applied"] = self.decision["speed_before_m_s"] > minimum_speed
                    if not self.decision["applied"]:
                        return
                zero_velocity_observation(self, module.MSCKF, params["velocity_sd_m_s"])
                self.decision["speed_after_m_s"] = float(
                    np.linalg.norm(self.state_server.imu_state.velocity)
                )

    core = Filter(cfg)
    module.IMUState.next_id = 0
    core.qualities = {}
    core.frame_by_clone = {}
    detector = None
    ip = 0
    states = []
    frame_cost = []
    resets = []
    stamps = stream["stamps"]
    begin = time.perf_counter()
    with open(os.devnull, "w") as quiet, redirect_stdout(quiet):
        for frame, ns in enumerate(stamps):
            tic = time.perf_counter()
            core.frame = frame
            previous = ip
            ip = add_imu(core, stream, ip, ns, replay)
            lo, hi = stream["ptr"][frame : frame + 2]
            ids = stream["ids"][lo:hi]
            coordinates = stream["z"][lo:hi]
            core.qualities[frame] = {int(i): q for i, q in zip(ids, stream["quality"][lo:hi])}
            core.decision = None
            if use_stationary and core.is_gravity_set:
                if detector is None:
                    detector = StartupDetector(
                        params,
                        cfg,
                        core.state_server.imu_state.gyro_bias,
                        np.linalg.norm(module.IMUState.gravity),
                    )
                core.decision = detector.observe(
                    frame, int(ns), ids, coordinates, stream["imu"][previous:ip]
                )
                if core.decision is not None:
                    events.append(core.decision)
            result = core.feature_callback(feature_msg(stream, frame, replay))
            states.append(output_row(result))
            if result is not None and not core.state_server.cam_states:
                resets.append(frame)
            for old in set(core.qualities).difference(core.frame_by_clone.values()):
                del core.qualities[old]
            frame_cost.append(time.perf_counter() - tic)
    wall = time.perf_counter() - begin
    states = np.asarray(states)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "trajectory.npz",
        ns=stamps,
        state=states,
        resets=np.asarray(resets, dtype=int),
        seconds=np.asarray(frame_cost),
    )
    json_write(out / "detector.json", events)
    json_write(
        out / "run.json",
        {
            "sequence": info["sequence"],
            "weight": weight_name,
            "gate": "native",
            "startup_zupt": use_stationary,
            "mode": mode,
            "selective_protocol_sha256": hashlib.sha256(selective_path.read_bytes()).hexdigest()
            if mode == "selective"
            else None,
            "params_sha256": hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
            "track_sha256": info["track_sha256"],
            "frames": len(stamps),
            "published": int(np.isfinite(states[:, 0]).sum()),
            "input_imu_used": ip,
            "wall_sec": wall,
            "frame_p50_ms": float(np.quantile(frame_cost, 0.5) * 1000),
            "frame_p95_ms": float(np.quantile(frame_cost, 0.95) * 1000),
            "process_peak_rss_bytes": (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
                                       if resource is not None else replay.psutil.Process().memory_info().peak_wset),
            "gate_and_eligibility_counts": dict(sense_counts),
            "failure": None,
            "reset_frames": resets,
            "accepted_velocity_observations": sum(e.get("applied", e["accepted"]) for e in events),
            "release_frame": events[-1]["end"] if events and events[-1]["released"] else None,
        },
    )
    print(info["sequence"], weight_name, mode, len(stamps), f"{wall:.2f}s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("protocol", type=Path)
    p.add_argument("weight", choices=("native", "global"))
    p.add_argument("arm", choices=("off", "on", "selective"))
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.base, a.source, a.cache, a.protocol, a.weight, a.arm, a.out)
