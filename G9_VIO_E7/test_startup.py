import unittest
from types import SimpleNamespace

from score_startup import metrics
from startup import NotReady, estimate_motion, interval, stereo_frame, stereo_step
import numpy as np
from scipy.spatial.transform import Rotation


class StartupTests(unittest.TestCase):
    def test_stereo_geometry_and_extrinsic_direction(self):
        rng = np.random.default_rng(441)
        rig = np.eye(4)
        rig[0, 3] = -.11
        ext = np.eye(4)
        ext[:3, :3] = Rotation.from_rotvec([.3, -.1, .14]).as_matrix()
        ext[:3, 3] = [.05, .02, -.01]
        cfg = SimpleNamespace(T_cn_cnm1=rig, T_imu_cam0=ext,
                              cam0_intrinsics=[460., 456.], cam1_intrinsics=[461., 459.])
        old = rng.uniform([-1.5, -1., 2.], [1.5, 1., 9.], (60, 3))
        transform = np.eye(4)
        transform[:3, :3] = Rotation.from_rotvec([.08, -.05, .04]).as_matrix()
        transform[:3, 3] = [.06, -.04, .02]
        new = old @ transform[:3, :3].T + transform[:3, 3]
        def project(points):
            right = points + rig[:3, 3]
            return np.c_[points[:, :2] / points[:, 2:], right[:, :2] / right[:, 2:]]
        z = project(new)
        z[:7] = z[:7][::-1]
        ids = np.arange(len(old))
        a, b = stereo_frame(0, ids, project(old), rig), stereo_frame(1, ids, z, rig)
        actual, count = stereo_step(a, b, cfg)
        np.testing.assert_allclose(actual, np.linalg.inv(ext) @ np.linalg.inv(transform) @ ext, atol=2e-7)
        self.assertGreaterEqual(count, 53)

    def test_preintegration_recovers_body_frame_velocity_and_gravity(self):
        t = np.arange(401) * .005
        ns = np.arange(len(t), dtype=np.int64) * 5_000_000
        rate = np.column_stack((.5 * np.cos(t * 2), .8 * np.sin(t * 3), .4 + .2 * np.cos(t * 5)))
        world_acc = np.column_stack((np.sin(t * 2), .6 * np.cos(t * 3), .3 * np.sin(t)))
        gravity = np.array([0., 0., -9.81])
        bg = np.array([.008, -.012, .025])
        ba = np.array([.018, -.013, .009])
        pose = np.tile(np.eye(4), (len(t), 1, 1))
        pose[0, :3, :3] = Rotation.from_rotvec([.5, -.2, .7]).as_matrix()
        velocity = np.array([.25, -.12, .16])
        for k in range(1, len(t)):
            w = (rate[k-1] + rate[k]) / 2
            a = (world_acc[k-1] + world_acc[k]) / 2
            pose[k, :3, :3] = pose[k-1, :3, :3] @ Rotation.from_rotvec(w * .005).as_matrix()
            pose[k, :3, 3] = pose[k-1, :3, 3] + velocity * .005 + a * .005**2 / 2
            velocity += a * .005
        force = np.einsum("nji,nj->ni", pose[:, :3, :3], world_acc - gravity) + ba
        x = estimate_motion(ns[::50], pose[::50], ns, np.c_[rate + bg, force], 9.81)
        np.testing.assert_allclose(x["gyro_bias"], bg, atol=1e-5)
        np.testing.assert_allclose(x["rotation"].T @ x["velocity"], pose[-1, :3, :3].T @ velocity, atol=.03)
        np.testing.assert_allclose(x["rotation"].T @ gravity, pose[-1, :3, :3].T @ gravity, atol=.06)

    def test_no_moving_seed_for_unobservable_constant_velocity(self):
        ns = np.arange(401, dtype=np.int64) * 5_000_000
        key = ns[::50]
        pose = np.tile(np.eye(4), (len(key), 1, 1))
        pose[:, 0, 3] = key * 1e-9 * .1
        imu = np.tile([0., 0., 0., 0., 0., 9.81], (len(ns), 1))
        with self.assertRaises(NotReady):
            estimate_motion(key, pose, ns, imu, 9.81)

    def test_imu_gap_is_rejected(self):
        ns = np.array([0, 5, 40, 45]) * 1_000_000
        with self.assertRaises(NotReady):
            interval(ns, np.zeros((4, 6)), ns[0], ns[-1])

    def test_delayed_publication_costs_time_and_cannot_move_the_anchor(self):
        ns = np.arange(161, dtype=np.int64) * 50_000_000
        rot = Rotation.identity(len(ns))
        p = np.zeros((len(ns), 3))
        state = np.full((len(ns), 10), np.nan)
        no_data = metrics(ns, state, p, rot, np.ones(len(ns), dtype=bool))
        self.assertIsNone(no_data["relative_1s_position_rmse_m"])
        self.assertAlmostEqual(no_data["camera_no_output_s"], 8.)
        state[80:] = 0.
        state[80:, 6] = 1.
        delayed = metrics(ns, state, p, rot, np.ones(len(ns), dtype=bool))
        self.assertFalse(delayed["fixed_camera_anchors"]["3"]["available"])
        self.assertTrue(delayed["fixed_camera_anchors"]["5"]["available"])
        self.assertAlmostEqual(delayed["first_published_s"], 4.)
        self.assertAlmostEqual(delayed["first_sustained_1s_relative_quality_s"], 6.)
        state[120] = np.nan
        missing = metrics(ns, state, p, rot, np.ones(len(ns), dtype=bool))
        self.assertEqual(missing["fixed_camera_anchors"]["5"]["missing_frames"], 1)


if __name__ == "__main__":
    unittest.main()
