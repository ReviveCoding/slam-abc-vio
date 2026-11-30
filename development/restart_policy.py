"""Sensor-only recovery policies used in the bounded development pilot."""
import numpy as np
from scipy.spatial.transform import Rotation

from motion import MotionStart, pnp_step
from startup import NotReady, Startup, gyro_rotation, interval, stereo_step


DEPTH = 'too few shared stereo landmarks'
CONSENSUS = 'insufficient stereo reprojection consensus'
POLICIES = ('depth', 'depth_consensus', 'depth_consensus_gyro')


class Recovery(MotionStart):
    def __init__(self, cfg, policy):
        super().__init__(cfg, 'candidate')
        self.policy = policy
        self.fit_start = None
        self.left = None
        self.previous_left = None

    def metric(self, frame, ids, z):
        try:
            pose, n = stereo_step(self.last_frame, frame, self.cfg)
            return pose, n, '3d'
        except NotReady as exc:
            reason = str(exc)
        event = self.events[-1]
        event['stereo_failure'] = reason
        if reason != DEPTH and not (reason == CONSENSUS and self.policy != 'depth'):
            raise NotReady(reason)

        if not self.imu:
            raise NotReady('missing IMU coverage')
        times, values = zip(*self.imu)
        samples = interval(np.asarray(times), np.asarray(values), self.last_frame.stamp, frame.stamp)
        if not np.isfinite(samples[1]).all():
            raise NotReady('nonfinite IMU interval')
        old_ids, old_z = self.previous_left
        now_ids, now_z = self.left
        _, a, b = np.intersect1d(old_ids, now_ids, return_indices=True)
        if len(a) < 8:
            raise NotReady('insufficient left bearings for motion evidence')
        flow = (now_z[b, :2] - old_z[a, :2]) * self.cfg.cam0_intrinsics[:2]
        event['left_flow_px'] = float(np.median(np.linalg.norm(flow, axis=1)))
        if event['left_flow_px'] <= 2.:
            raise NotReady('insufficient observed motion')
        event['pnp_attempt'] = True
        pose, n = pnp_step(self.last_frame, now_ids, now_z, self.cfg)
        gyro = gyro_rotation(samples, np.zeros(3))
        angle = float(np.rad2deg(Rotation.from_matrix(gyro.T @ pose[:3, :3]).magnitude()))
        event['pnp_gyro_deg'] = angle
        if not np.isfinite(angle) or (self.policy == 'depth_consensus_gyro' and angle > 4.):
            event['pnp_gyro_reject'] = True
            raise NotReady('PnP gyro disagreement')
        return pose, n, 'pnp'

    def observe(self, ns, ids, z, t, imu):
        # Keep current-left bearings for PnP even when the right camera is missing.
        valid_left = np.isfinite(z[:, :2]).all(axis=1)
        self.left = ids[valid_left], z[valid_left]
        stereo = np.isfinite(z).all(axis=1)
        links_before = len(self.links)
        previous_pending = self.pending
        seed = super().observe(ns, ids[stereo], z[stereo], t, imu)
        if self.previous_left is None or len(self.links) != links_before:
            self.previous_left = self.left
        if len(self.links) == links_before:
            return None
        if self.links[-1]['kind'] != 'relative_pose':
            self.pending = None
            self.fit_start = None
            return None
        if self.pending is not None and self.pending is not previous_pending:
            self.fit_start = self.chain[0][0]
        if seed is not None and seed['kind'] == 'dynamic' and self.fit_start is not None:
            if any(x.get('method') == 'pnp' and x['start'] >= self.fit_start for x in self.links):
                return seed
        return None


class PriorityStart:
    def __init__(self, cfg, policy, restart):
        if policy not in POLICIES or type(restart) is not bool:
            raise ValueError('Invalid pilot policy or restart flag')
        self.primary = Startup(cfg, 'stereo_imu')
        self.recovery = Recovery(cfg, policy) if restart else None
        self.winner = None

    @property
    def events(self):
        return self.primary.events

    @property
    def links(self):
        return self.recovery.links if self.recovery is not None else []

    def observe(self, ns, ids, z, t, imu):
        valid = np.isfinite(z).all(axis=1)
        seed = self.primary.observe(ns, ids[valid], z[valid], t, imu)
        if seed is not None:
            self.winner = 'E7'
            return seed
        if self.recovery is not None:
            seed = self.recovery.observe(ns, ids, z, t, imu)
            if seed is not None:
                self.winner = 'confirmed_pnp'
            return seed
        return None
