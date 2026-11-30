import importlib.util
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import Mock, patch

from development.contracts import InputRejected, validate_schedule
from development.restart_pilot import CONDITIONS, E8, inspect_start, request, seed_key


class PilotContracts(unittest.TestCase):
    def test_denominator_and_exogenous_schedule(self):
        cases = request()['cases']
        self.assertEqual(len({c['id'] for c in cases}), 15)
        self.assertEqual({c['condition'] for c in cases}, set(CONDITIONS))
        self.assertEqual({c['start'] for c in cases if not c['restart']}, {0})
        log = dict(sequence='dev', input_sha256='abc', arm_name='E7', frames=3,
                   failure=None, zupt_frames=[1])
        info = dict(sequence='dev', track_sha256='abc')
        with self.assertRaises(InputRejected):
            validate_schedule(log, info, {'arm': 'fixed_fixed'}, 3)
        native = dict(log, arm_name='measured_auto', zupt_frames=[0, 2])
        self.assertEqual(validate_schedule(native, info, {'arm': 'fixed_fixed'}, 3), [0, 2])
        self.assertEqual(validate_schedule(log, info, {'schedule_arm': 'E7'}, 3), [1])


@unittest.skipUnless(all(importlib.util.find_spec(k) for k in ('cv2','scipy','numpy','psutil','yaml')),
                     'requires numerical environment')
class PilotNumerics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(E8))
        import numpy as np
        import runner
        from development import restart_policy
        from development.launch import read_json
        cls.np, cls.policy, cls.runner = np, restart_policy, runner
        meta = read_json(E8 / 'development_data/V1_03_difficult.json')
        cls.cfg = runner.replay.config_from_trace(meta['config'])

    def test_priority_at_same_frame_and_no_restart(self):
        np = self.np
        model = self.policy.PriorityStart(self.cfg, 'depth', True)
        model.primary = Mock()
        model.recovery = Mock()
        model.primary.observe.return_value = {'kind': 'static'}
        z = np.array([[0., 1., np.nan, 1.], [1., 2., 3., 4.]])
        self.assertEqual(model.observe(0, np.arange(2), z, [], []), {'kind': 'static'})
        model.recovery.observe.assert_not_called()
        np.testing.assert_array_equal(model.primary.observe.call_args.args[1], [1])
        self.assertIsNone(self.policy.PriorityStart(self.cfg, 'depth', False).recovery)

    def recovery(self, policy, angle=0., gap=False):
        np = self.np
        rec = self.policy.Recovery(self.cfg, policy)
        rec.last_frame = SimpleNamespace(stamp=0)
        rec.events.append({})
        rec.imu.extend((i * 5_000_000, np.zeros(6)) for i in (range(1) if gap else range(51)))
        ids, old = np.arange(12), np.zeros((12, 4))
        z = old.copy()
        z[:, 0] = .025
        z[:, 2:] = np.nan
        rec.previous_left, rec.left = (ids, old), (ids, z)
        pose = np.eye(4)
        pose[:3, :3] = self.policy.Rotation.from_euler('z', angle, degrees=True).as_matrix()
        return rec, SimpleNamespace(stamp=250_000_000), ids, z, pose

    def test_failure_reason_motion_and_imu_coverage(self):
        p = self.policy
        for mode, reason, gap, stationary in (
                ('depth', p.CONSENSUS, False, False), ('depth', p.DEPTH, True, False),
                ('depth', p.DEPTH, False, True), ('depth_consensus', 'other rejection', False, False)):
            with self.subTest(mode=mode, reason=reason, gap=gap, stationary=stationary):
                r, f, ids, z, _ = self.recovery(mode, gap=gap)
                if stationary:
                    r.left = r.previous_left
                with patch.object(p, 'stereo_step', side_effect=p.NotReady(reason)), patch.object(p, 'pnp_step') as solver:
                    with self.assertRaises(p.NotReady):
                        r.metric(f, ids, z)
                    solver.assert_not_called()

    def test_gyro_rejects_bad_local_rotation_keeps_left_only_for_pnp(self):
        p = self.policy
        for mode, angle, accepted in [('depth_consensus', 14., True),
                                      ('depth_consensus_gyro', 14., False),
                                      ('depth_consensus_gyro', 3.9, True)]:
            r, f, ids, z, pose = self.recovery(mode, angle)
            with patch.object(p, 'stereo_step', side_effect=p.NotReady(p.CONSENSUS)), patch.object(p, 'pnp_step', return_value=(pose, 12)) as solver:
                if accepted:
                    self.assertEqual(r.metric(f, ids, z)[2], 'pnp')
                else:
                    with self.assertRaisesRegex(p.NotReady, 'gyro disagreement'):
                        r.metric(f, ids, z)
                self.assertIs(solver.call_args.args[2], z)

    def test_no_imu_or_nonfinite_imu_cannot_trigger_recovery(self):
        p = self.policy
        for missing in (True, False):
            r, f, ids, z, _ = self.recovery('depth')
            if missing:
                r.imu.clear()
            else:
                r.imu[20][1][:] = self.np.nan
            with patch.object(p, 'stereo_step', side_effect=p.NotReady(p.DEPTH)), patch.object(p, 'pnp_step') as solver:
                with self.assertRaisesRegex(p.NotReady, 'IMU'):
                    r.metric(f, ids, z)
                solver.assert_not_called()

    def test_missing_right_at_recovery_entry_preserves_metric_and_requires_confirmation(self):
        np = self.np
        rng = np.random.default_rng(731)
        points = rng.uniform([-1, -1, 2], [1, 1, 4], (40, 3))
        rig = self.cfg.T_cn_cnm1
        right = points @ rig[:3, :3].T + rig[:3, 3]
        z = np.c_[points[:, :2] / points[:, 2:], right[:, :2] / right[:, 2:]]
        later = points + [.065, 0, 0]
        current = np.c_[later[:, :2] / later[:, 2:], np.full((40, 2), np.nan)]
        times = np.arange(0, 250_000_001, 5_000_000)
        imu = np.tile([0., 0., 0., 0., 0., 9.81], (len(times), 1))
        model = self.policy.PriorityStart(self.cfg, 'depth_consensus_gyro', True)
        ids = np.arange(40)
        self.assertIsNone(model.observe(0, ids, z, times[:1], imu[:1]))
        self.assertIsNone(model.observe(times[-1], ids, current, times[1:], imu[1:]))
        self.assertEqual(model.links[-1]['method'], 'pnp')
        self.assertIsNone(model.winner)

    @unittest.skipUnless((E8 / 'development_data/V2_03_difficult.npz').is_file(),
                         'requires the optional local V2_03 development cache')
    def test_prefix_seed_and_winner_are_causal(self):
        from development.restart_pilot import initializer
        case = {'condition': 'depth_consensus_gyro', 'restart': True}
        stream, meta = self.runner.e7.load_sensors(E8 / 'development_data/V2_03_difficult.npz')
        sensors = self.runner.cut(stream, 20, 6)
        cfg = self.runner.replay.config_from_trace(meta['config'])
        got = inspect_start(sensors, initializer(cfg, case))
        self.assertIsNotNone(got['initialization'])
        end = got['initialization']['frame']
        # Physically remove future camera, IMU and feature samples.
        dt = int(sensors['stamps'][end] - sensors['stamps'][0]) * 1e-9
        prefix = self.runner.cut(stream, 20, dt)
        self.assertEqual(prefix['stamps'][-1], sensors['stamps'][end])
        short = inspect_start(prefix, initializer(cfg, case))
        self.assertEqual(seed_key(got['initialization']), seed_key(short['initialization']))
        self.assertEqual(got['winner'], short['winner'])
        self.assertEqual(got['links'], short['links'])
