"""Compare a local baseline to the frozen E6 trajectory and verify causal prefix invariance."""
import argparse
import json
from pathlib import Path

from run_startup import BASE, ROOT, load_sensors, read_json, replay_arm, sha
import numpy as np
from scipy.spatial.transform import Rotation


def verify(cache, root, upstream):
    for name, origin in read_json(BASE / "origins.json").items():
        if sha(BASE / name) != origin["local_sha256"]:
            raise ValueError(f"Baseline dependency changed: {name}")
    stream, meta = load_sensors(cache)
    expected = ROOT / "fixtures" / (meta["sequence"] + "_A_expected.npz")
    with np.load(expected, allow_pickle=False) as ref, np.load(root / "A" / "trajectory.npz") as local:
        n = min(len(local["ns"]), len(ref["ns"]))
        if n != 241:
            raise ValueError("Regression check requires at least 241 input frames")
        x, y = local["state"][:n], ref["state"][:n]
        mask = np.isfinite(x).all(axis=1)
        np.testing.assert_array_equal(np.isfinite(y), np.isfinite(x))
        np.testing.assert_array_equal(local["ns"][:n], ref["ns"][:n])
        np.testing.assert_array_equal(local["resets"][local["resets"] < n], ref["resets"][ref["resets"] < n])
        p, q = local["cov_pv"][:n], ref["cov_pv"][:n]
        def maxdiff(sl):
            return float(np.linalg.norm(x[mask, sl] - y[mask, sl], axis=1).max())
        rot_err = (Rotation.from_quat(x[mask, 3:7]).inv() * Rotation.from_quat(y[mask, 3:7])).magnitude()
        out = dict(flight=meta["sequence"], frames=n, exact_state=np.array_equal(x, y, equal_nan=True),
                   exact_covariance=np.array_equal(p, q, equal_nan=True), max_position_delta_m=maxdiff(slice(0, 3)),
                   max_velocity_delta_m_s=maxdiff(slice(7, 10)), max_attitude_delta_rad=float(rot_err.max()),
                   max_covariance_abs_delta=float(np.nanmax(abs(p-q))))
        # Independent OS/BLAS builds can differ below trajectory resolution.
        assert out["max_position_delta_m"] < .001 and out["max_velocity_delta_m_s"] < .01
        assert out["max_attitude_delta_rad"] < .001
        np.testing.assert_allclose(p, q, atol=1e-5, rtol=1e-5, equal_nan=True)
    full_log = read_json(root / "stereo_imu" / "run.json")
    initialized = full_log["initialization"]
    if not initialized:
        raise ValueError("Expected this regression stream to exercise initialization")
    stop = min(n - 1, initialized["frame"] + 6)
    end_ns = stream["stamps"][stop]
    end_imu = np.searchsorted(stream["imu_ns"], end_ns, side="right")
    end_obs = stream["ptr"][stop + 1]
    prefix = {"stamps":stream["stamps"][:stop+1], "ptr":stream["ptr"][:stop+2],
              "imu_ns":stream["imu_ns"][:end_imu], "imu":stream["imu"][:end_imu]}
    prefix.update({k:stream[k][:end_obs] for k in ("ids", "z", "quality")})
    _, short, short_cov, short_log = replay_arm(prefix, meta, upstream, "stereo_imu")
    with np.load(root / "stereo_imu" / "trajectory.npz") as full:
        np.testing.assert_array_equal(short, full["state"][:stop+1])
        np.testing.assert_array_equal(short_cov, full["cov_pv"][:stop+1])
    assert short_log["initialization"]["frame"] == initialized["frame"]
    assert short_log["initialization"]["kind"] == initialized["kind"]
    out["causal_prefix_exact_through_frame"] = int(stop)
    out["matching_output_mask_timestamps_resets"] = True
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--upstream", type=Path, default=ROOT.parent / "stereo_msckf")
    a = p.parse_args()
    print(json.dumps(verify(a.cache, a.run, a.upstream), indent=2))
