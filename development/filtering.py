"""Process-scoped adapters for the pinned runner and its numerical dependencies."""
from collections import Counter
from contextlib import contextmanager, ExitStack

import numpy as np


MAX_IMU_GAP_NS = 20_100_000  # Same coverage limit as frozen startup.interval.


class DevelopmentFilter:
    """Opt-in numerical changes. All filter algebra is inherited from the pinned core."""

    def process_model(self, time, gyro, accel):
        super().process_model(time, gyro, accel)
        imu = self.state_server.imu_state
        imu.position_null = imu.position.copy()
        imu.velocity_null = imu.velocity.copy()

    def state_augmentation(self, time):
        super().state_augmentation(time)
        clone = self.state_server.cam_states[self.state_server.imu_state.id]
        clone.position_null = clone.position.copy()

    def batch_imu_processing(self, time_bound):
        imu = self.state_server.imu_state
        last = getattr(self, '_last_real_imu', None)
        start = imu.timestamp
        limit = MAX_IMU_GAP_NS * 1e-9 + np.spacing(time_bound)
        for msg in self.imu_msg_buffer:
            if msg.timestamp > time_bound:
                break
            if msg.timestamp >= start:
                previous = last.timestamp if last is not None else start
                if msg.timestamp - previous > limit:
                    raise ValueError('IMU gap during filter propagation')
            last = msg
        if ((last is None and start < time_bound)
                or (last is not None and time_bound - last.timestamp > limit)):
            raise ValueError('Missing IMU support at camera time')
        self._last_real_imu = last
        super().batch_imu_processing(time_bound)
        if imu.timestamp < time_bound:
            self.process_model(time_bound, last.angular_velocity, last.linear_acceleration)
            imu.timestamp = time_bound

    def add_feature_observations(self, msg):
        features = [f for f in msg.features if np.isfinite((f.u0, f.v0, f.u1, f.v1)).all()]
        super().add_feature_observations(msg._replace(features=features))


def causal_interval(original, not_ready, times, values, start, end):
    # Use real samples for stationarity counts. Only interval endpoints are held.
    lo = np.searchsorted(times, start, side='right') - 1
    hi = np.searchsorted(times, end, side='right')
    if lo < 0 or hi <= lo or end <= start:
        raise not_ready('Missing IMU coverage')
    t, v = times[lo:hi], values[lo:hi]
    if end - t[-1] > MAX_IMU_GAP_NS or np.any(np.diff(t) > MAX_IMU_GAP_NS):
        raise not_ready('IMU gap in stereo interval')
    if t[0] == start and t[-1] == end:
        return original(t, v, start, end)
    # Boundary values are causal even when a later invocation has more samples.
    interior = (t > start) & (t < end)
    return original(np.r_[start, t[interior], end],
                    np.vstack((v[0], v[interior], v[-1])), start, end)


class ReplayAudit:
    def __init__(self):
        self.gates = Counter()
        self.thresholds = {}
        self.resets = {}
        self.rejections = Counter()

    def finish(self, arrays, log):
        groups = []
        for key, threshold in sorted(self.thresholds.items()):
            phase, dof, dimension = key
            groups.append(dict(phase=phase, dof=dof, projected_dim=dimension,
                               threshold=float(threshold), accepted=self.gates[key, True],
                               rejected=self.gates[key, False]))
        log['gate_policy'] = dict(quantile=.05, comparison='nis < threshold', groups=groups)
        log['feature_rejections'] = dict(self.rejections)
        published = arrays['cov_pv']
        if self.resets:
            published = published.copy()
            for frame, before in self.resets.items():
                # feature_callback also runs its reset in a finally block when
                # publication fails. Such a frame has no published covariance.
                if np.isfinite(arrays['state'][frame]).all():
                    published[frame] = before
        arrays['cov_pv_at_publish'] = published
        log['covariance_epochs'] = dict(cov_pv='after callback including reset',
                                        cov_pv_at_publish='at pose publication before reset')


def observed_filter(parent, audit):
    class Observed(parent):
        def gating_test(self, h, r, dof):
            accepted = super().gating_test(h, r, dof)
            key = (self.phase, dof, len(self.last[3]))
            audit.thresholds[key] = self.chi_squared_test_table[dof]
            audit.gates[key, bool(accepted)] += 1
            return accepted

        def online_reset(self):
            count = len(self.reset_log)
            super().online_reset()
            if len(self.reset_log) > count:
                prior = np.asarray(self.reset_log[-1]['marginal_before'])
                audit.resets[self.frame] = np.stack((prior[12:15, 12:15], prior[6:9, 6:9]))
    return Observed


def install_startup(bind, runner):
    import motion
    import startup

    original_interval = startup.interval

    def interval(times, values, start, end):
        return causal_interval(original_interval, startup.NotReady, times, values, start, end)

    for owner in (startup, motion):
        bind(owner, 'interval', interval)

    add_original = runner.add_imu

    def add_imu(core, stream, first, end, replay):
        # Startup consumed these raw samples directly, outside imu_callback.
        # Carry the last real measurement across seed release without recounting it.
        if core.is_gravity_set and first and getattr(core, '_last_real_imu', None) is None:
            sample = stream['imu'][first - 1]
            stamp = int(stream['imu_ns'][first - 1]) * 1e-9
            core._last_real_imu = replay.Imu(stamp, sample[:3], sample[3:])
        return add_original(core, stream, first, end, replay)

    bind(runner, 'add_imu', add_imu)

    original_stereo = startup.stereo_frame

    def stereo_frame(stamp, ids, z, rig):
        valid = np.isfinite(z).all(axis=1)
        return original_stereo(stamp, ids[valid], z[valid], rig)

    for owner in (startup, motion):
        bind(owner, 'stereo_frame', stereo_frame)

    # The rest detector uses stereo flow. Keep partial observations separately
    # in MotionStart.previous_raw for the past-depth/current-left PnP path.
    original_observe = startup.Startup.observe

    def observe(self, stamp, ids, z, times, values):
        valid = np.isfinite(z).all(axis=1)
        return original_observe(self, stamp, ids[valid], z[valid], times, values)

    bind(startup.Startup, 'observe', observe)

    class StereoEvidence(runner.MotionEvidence):
        def observe(self, frame, stamp, ids, z, imu, rule):
            valid = np.isfinite(z).all(axis=1)
            return super().observe(frame, stamp, ids[valid], z[valid], imu, rule)

    bind(runner, 'MotionEvidence', StereoEvidence)

    original_pnp = motion.pnp_step

    def pnp(old, ids, z, cfg):
        left = np.isfinite(z[:, :2]).all(axis=1)
        return original_pnp(old, ids[left], z[left], cfg)

    bind(motion, 'pnp_step', pnp)


def guard_triangulation(bind, module, audit):
    feature = module.Feature
    original_guess = feature.generate_initial_guess

    def guess(self, pose, first, last):
        bearing = pose.R @ np.r_[first, 1.]
        direction = bearing[:2] - last * bearing[2]
        if direction @ direction <= np.finfo(float).eps:
            raise FloatingPointError('degenerate depth denominator')
        point = original_guess(self, pose, first, last)
        # LM can recover a finite negative initial estimate. Cheirality is
        # checked on the optimized point in every camera by the pinned solver.
        if not np.isfinite(point).all() or abs(point[2]) <= np.finfo(float).eps:
            raise FloatingPointError('invalid initial depth')
        return point

    bind(feature, 'generate_initial_guess', guess)
    original_init = feature.initialize_position

    def initialize(self, cams):
        previous = self.position
        try:
            with np.errstate(invalid='raise', divide='raise', over='raise'):
                if original_init(self, cams) and np.isfinite(self.position).all():
                    return True
            reason = 'invalid optimized feature'
        except (FloatingPointError, np.linalg.LinAlgError) as exc:
            reason = str(exc)
        self.position, self.is_initialized = previous, False
        audit.rejections[reason] += 1
        return False

    bind(feature, 'initialize_position', initialize)


@contextmanager
def replay_hooks(runner, module, variant):
    """Restore bindings on exit. The launcher supplies one single-thread worker per case."""
    if variant not in ('audit', 'frozen'):
        raise ValueError('Unknown filter variant')
    audit = ReplayAudit()
    make_parent = runner.estimator_type

    def estimator_type(parent, mod, proto):
        original = make_parent(parent, mod, proto)
        if variant == 'audit':
            class Corrected(DevelopmentFilter, original):
                pass
            original = Corrected
        return observed_filter(original, audit)

    with ExitStack() as stack:
        def bind(owner, name, value):
            stack.callback(setattr, owner, name, getattr(owner, name))
            setattr(owner, name, value)
        bind(runner, 'estimator_type', estimator_type)
        if variant == 'audit':
            install_startup(bind, runner)
            guard_triangulation(bind, module, audit)
        yield audit
