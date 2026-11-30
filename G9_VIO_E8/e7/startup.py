"""Causal stereo/IMU initialization. All rotations named world_from_body map body to world."""
from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


class NotReady(ValueError):
    """Current inputs do not identify a usable initial state."""


@dataclass
class StereoFrame:
    stamp: int
    ids: np.ndarray
    z: np.ndarray
    xyz: np.ndarray


def stereo_frame(stamp, ids, z, rig):
    """Triangulate undistorted normalized observations with both calibrated projection matrices."""
    if not len(ids):
        return StereoFrame(stamp, ids, z, np.empty((0, 3)))
    left = np.eye(4)[:3]
    right = rig[:3]
    rows = np.stack([z[:, 0, None] * left[2] - left[0], z[:, 1, None] * left[2] - left[1],
                     z[:, 2, None] * right[2] - right[0], z[:, 3, None] * right[2] - right[1]], axis=1)
    _, _, vh = np.linalg.svd(rows)
    w = vh[:, -1, 3]
    xyz = vh[:, -1, :3] / np.where(abs(w) > 1e-10, w, np.nan)[:, None]
    other = xyz @ right[:, :3].T + right[:, 3]
    ok = (xyz[:, 2] > .25) & (xyz[:, 2] < 40.) & (other[:, 2] > .25)
    return StereoFrame(stamp, ids[ok], z[ok], xyz[ok])


def fit_rigid(a, b):
    center_a, center_b = a.mean(axis=0), b.mean(axis=0)
    u, s, vt = np.linalg.svd((a - center_a).T @ (b - center_b))
    if s[1] < 1e-8:
        raise NotReady("collinear stereo landmarks")
    sign = np.array([1., 1., np.linalg.det(vt.T @ u.T)])
    rot = (vt.T * sign) @ u.T
    return rot, center_b - rot @ center_a


def stereo_step(old, new, cfg, minimum=12):
    _, i, j = np.intersect1d(old.ids, new.ids, return_indices=True)
    if len(i) < minimum:
        raise NotReady("too few shared stereo landmarks")
    a, b, target = old.xyz[i], new.xyz[j], new.z[j]
    rig = cfg.T_cn_cnm1[:3]
    focal = np.r_[cfg.cam0_intrinsics[:2], cfg.cam1_intrinsics[:2]]

    def px(rot, tran, chosen):
        left = a[chosen] @ rot.T + tran
        right = left @ rig[:, :3].T + rig[:, 3]
        est = np.c_[left[:, :2] / np.maximum(left[:, 2:3], .05),
                    right[:, :2] / np.maximum(right[:, 2:3], .05)]
        err = (est - target[chosen]) * focal
        err[(left[:, 2] <= .05) | (right[:, 2] <= .05)] = 1e4
        return err

    all_rows = np.arange(len(i))
    rng = np.random.default_rng(731)
    best, score = None, (-1, -np.inf)
    for k in range(49):
        idx = all_rows if k == 0 else rng.choice(len(i), 3, replace=False)
        try:
            rot, tran = fit_rigid(a[idx], b[idx])
        except NotReady:
            continue
        e = np.max(np.linalg.norm(px(rot, tran, all_rows).reshape(-1, 2, 2), axis=2), axis=1)
        good = np.flatnonzero(e <= 3.)
        if len(good):
            rank = (len(good), -float(np.median(e[good])))
            if rank > score:
                score, best = rank, (rot, tran, good)
    if best is None or score[0] < max(minimum, int(np.ceil(.5 * len(i)))):
        raise NotReady("insufficient stereo reprojection consensus")
    rot, tran, good = best
    if np.linalg.svd((target[good, :2] - target[good, :2].mean(axis=0)) * focal[:2],
                     compute_uv=False)[-1] / np.sqrt(len(good)) < 8.:
        raise NotReady("stereo landmarks lack image spread")
    def residual(x):
        return px(Rotation.from_rotvec(x[:3]).as_matrix(), x[3:], good).ravel()
    fit = least_squares(residual, np.r_[Rotation.from_matrix(rot).as_rotvec(), tran],
                        loss="soft_l1", f_scale=1., max_nfev=25)
    if not fit.success:
        raise NotReady("stereo pose refinement failed")
    step = np.eye(4)
    step[:3, :3] = Rotation.from_rotvec(fit.x[:3]).as_matrix()
    step[:3, 3] = fit.x[3:]
    camera_from_body = cfg.T_imu_cam0
    body_old_from_new = np.linalg.solve(camera_from_body, np.linalg.solve(step, camera_from_body))
    return body_old_from_new, int(len(good))


def interval(imu_ns, imu, start, end):
    if len(imu_ns) < 2 or imu_ns[0] > start or imu_ns[-1] < end:
        raise NotReady("missing IMU coverage")
    inside = np.flatnonzero((imu_ns > start) & (imu_ns < end))
    bounds = np.r_[start, imu_ns[inside], end]
    dt = np.diff(bounds) * 1e-9
    if not len(dt) or dt.min() <= 0 or dt.max() > .0201:
        raise NotReady("IMU gap in stereo interval")
    t = (imu_ns - start) * 1e-9
    endpoints = np.array([0., (end - start) * 1e-9])
    edge = np.column_stack([np.interp(endpoints, t, v) for v in imu.T])
    values = np.vstack((edge[0], imu[inside], edge[1]))
    return dt, (values[:-1] + values[1:]) * .5


def gyro_rotation(samples, bias):
    dt, signal = samples
    dr = Rotation.from_rotvec((signal[:, :3] - bias) * dt[:, None]).as_matrix()
    result = np.eye(3)
    for step in dr:
        result = result @ step
    return result


def estimate_motion(times, poses, imu_ns, imu, gmag, model="joint", ensemble=False):
    """Metric visual positions constrain initial velocity, gravity direction and accelerometer bias."""
    times = np.asarray(times, dtype=np.int64)
    poses = np.asarray(poses)
    segments = [interval(imu_ns, imu, a, b) for a, b in zip(times[:-1], times[1:])]
    rotations = poses[:, :3, :3]
    deltas = rotations[:-1].transpose(0, 2, 1) @ rotations[1:]
    if np.rad2deg(Rotation.from_matrix(deltas).magnitude().sum()) < 8.:
        raise NotReady("insufficient rotation for moving initialization")
    def gyro_err(bias):
        errors = [gyro_rotation(seg, bias).T @ target for seg, target in zip(segments, deltas)]
        return Rotation.from_matrix(np.stack(errors)).as_rotvec().ravel()
    bg_fit = least_squares(gyro_err, np.zeros(3), loss="soft_l1", f_scale=.01, max_nfev=25)
    bg = bg_fit.x
    gyro_rms = float(np.rad2deg(np.sqrt(np.mean(gyro_err(bg) ** 2))))
    if not bg_fit.success or np.linalg.norm(bg) > .5 or gyro_rms > 1.5:
        raise NotReady("gyro and stereo rotations disagree")
    v_free, p_free = np.zeros(3), np.zeros(3)
    v_bias, p_bias = np.zeros((3, 3)), np.zeros((3, 3))
    positions, bias_terms, final_velocities = [], [], []
    for k, (dt, signal) in enumerate(segments):
        rot = rotations[k].copy()
        increments = Rotation.from_rotvec((signal[:, :3] - bg) * dt[:, None] * .5).as_matrix()
        for duration, vec, half in zip(dt, signal[:, 3:], increments):
            mid = rot @ half
            acc = mid @ vec
            p_free += v_free * duration + .5 * acc * duration ** 2
            p_bias += v_bias * duration + .5 * mid * duration ** 2
            v_free += acc * duration
            v_bias += mid * duration
            rot = mid @ half
        positions.append(p_free.copy())
        bias_terms.append(p_bias.copy())
        final_velocities.append((v_free.copy(), v_bias.copy()))
    elapsed = (times[1:] - times[0]) * 1e-9
    vmat = np.concatenate([t * np.eye(3) for t in elapsed])
    gmat = np.concatenate([.5 * t * t * np.eye(3) for t in elapsed])
    bmat = np.concatenate(bias_terms)
    y = (poses[1:, :3, 3] - poses[0, :3, 3] - positions).ravel()
    initial = np.linalg.lstsq(np.c_[vmat, gmat], y, rcond=None)[0]
    if not 5. < np.linalg.norm(initial[3:]) < 15.:
        raise NotReady("inconsistent unconstrained gravity estimate")
    axis = initial[3:] / np.linalg.norm(initial[3:])
    basis = np.linalg.svd(axis[None, :], full_matrices=True)[2][1:].T
    def gravity(tilt):
        direction = axis + basis @ tilt
        return direction * (gmag / np.linalg.norm(direction))
    design = np.c_[vmat, gmat @ (gmag * basis), -bmat]
    reduced = model == "zero_bias"
    if reduced:
        design = design[:, :5]
    singular = np.linalg.svd(design / np.maximum(np.linalg.norm(design, axis=0), 1e-12),
                             compute_uv=False)
    ratio = float(singular[-1] / singular[0])
    if not np.isfinite(ratio) or (model != "regularized" and ratio < .001):
        raise NotReady("gravity and acceleration bias are weakly observable")
    def position_err(x):
        return vmat @ x[:3] + gmat @ gravity(x[3:5]) - (0. if reduced else bmat @ x[5:]) - y
    def objective(x):
        if reduced:
            return position_err(x) / .035
        return np.r_[position_err(x) / .035, x[5:] / .25]
    fit = least_squares(objective, np.r_[initial[:3], np.zeros(2 if reduced else 5)], loss="soft_l1", max_nfev=60)
    rms = float(np.sqrt(np.mean(position_err(fit.x) ** 2)))
    ba = np.zeros(3) if reduced else fit.x[5:]
    if not fit.success or rms > .12 or np.linalg.norm(ba) > 1. or np.linalg.norm(fit.x[:3]) > 10.:
        raise NotReady("inconsistent stereo/IMU displacement")
    g = gravity(fit.x[3:5])
    duration = elapsed[-1]
    vel = fit.x[:3] + g * duration + final_velocities[-1][0] - final_velocities[-1][1] @ ba
    # Choose a yaw gauge by using the shortest rotation from estimated gravity to world down.
    down = np.array([0., 0., -1.])
    align, _ = Rotation.align_vectors(down[None, :], (g / gmag)[None, :])
    world_from_body = align.as_matrix() @ rotations[-1]
    out = dict(rotation=world_from_body, velocity=align.apply(vel), gyro_bias=bg, acc_bias=ba,
                gravity_m_s2=gmag, gyro_rms_deg=gyro_rms, position_fit_rms_m=rms,
                singular_ratio=ratio, window_s=float(duration))

    if ensemble:
        # Use the robustified residual Jacobian and the physical accelerometer-bias prior.
        # Each member has the same initial camera gauge. Predictions are compared in body coordinates.
        _, scales, vt = np.linalg.svd(fit.jac, full_matrices=False)
        if scales.min() <= 1e-9:
            raise NotReady("unbounded seed covariance")
        members = []
        def member(x, bgyro):
            gg = gravity(x[3:5])
            bb = np.zeros(3) if reduced else x[5:]
            vv = x[:3] + gg*duration + final_velocities[-1][0] - final_velocities[-1][1] @ bb
            aa, _ = Rotation.align_vectors(down[None,:], (gg/gmag)[None,:])
            return dict(rotation=aa.as_matrix() @ rotations[-1], velocity=aa.apply(vv),
                        gyro_bias=bgyro, acc_bias=bb, gravity_m_s2=gmag)
        for direction, precision in zip(vt, scales):
            for sign in (-1.,1.):
                members.append(member(fit.x + sign*1.645*direction/precision, bg))
        for basis_vector in np.eye(3):
            for sign in (-1.,1.):
                members.append(member(fit.x, bg + sign*.02*basis_vector))
        out["members"] = members
    return out


class Startup:
    def __init__(self, cfg, mode):
        self.cfg, self.mode = cfg, mode
        self.gmag = float(np.linalg.norm(cfg.gravity))
        self.focal = np.r_[cfg.cam0_intrinsics[:2], cfg.cam1_intrinsics[:2]]
        self.imu = deque()
        self.anchor = None
        self.peak_flow = 0.
        self.rest_since = None
        self.previous_stereo = None
        self.poses = deque(maxlen=9)
        self.events = []

    def observe(self, ns, ids, z, imu_ns, imu):
        self.imu.extend(zip(imu_ns, imu))
        while len(self.imu) > 1 and self.imu[1][0] < ns - 3_500_000_000:
            self.imu.popleft()
        if self.anchor is None:
            self.anchor = (ns, ids.copy(), z.copy())
            if self.mode == "stereo_imu":
                self.previous_stereo = stereo_frame(ns, ids, z, self.cfg.T_cn_cnm1)
                self.poses.append((ns, np.eye(4)))
            return None
        prior, a_ids, a_z = self.anchor
        _, old, new = np.intersect1d(a_ids, ids, return_indices=True)
        flow = np.inf
        if len(old) >= 20:
            pixels = ((z[new] - a_z[old]) * self.focal).reshape(-1, 2, 2)
            flow = float(np.median(np.linalg.norm(pixels, axis=2).max(axis=1)))
        self.peak_flow = max(flow, self.peak_flow)
        if ns - prior < 240_000_000:
            return None
        rate_times = np.array([t for t, _ in self.imu], dtype=np.int64)
        values = np.array([v for _, v in self.imu]).reshape(-1, 6)
        block = values[(rate_times > prior) & (rate_times <= ns)]
        covered = False
        if len(block):
            try:
                interval(rate_times, values, prior, ns)
                covered = True
            except NotReady:
                pass
        rest = False
        if covered and ns - prior <= 260_000_000 and self.peak_flow <= 2.:
            mean_rate = block[:, :3].mean(axis=0)
            rest = (np.linalg.norm(mean_rate) <= .14 and
                    np.sqrt(np.mean(np.sum((block[:, :3] - mean_rate) ** 2, axis=1))) <= .065 and
                    abs(np.linalg.norm(block[:, 3:].mean(axis=0)) - self.gmag) <= .25)
        if rest:
            if self.rest_since is None:
                self.rest_since = prior
        else:
            self.rest_since = None
        event = dict(stamp=int(ns), shared=int(len(old)), path_flow_px=self.peak_flow if np.isfinite(self.peak_flow) else None,
                     static_block=bool(rest))
        self.events.append(event)
        self.anchor = ns, ids.copy(), z.copy()
        self.peak_flow = 0.
        if self.rest_since is not None and ns - self.rest_since >= 990_000_000:
            samples = values[(rate_times >= self.rest_since) & (rate_times <= ns)]
            if len(samples) >= 200:
                event["choice"] = "static"
                return dict(kind="static", accel=samples[-200:, 3:].mean(axis=0),
                            gyro_bias=samples[-200:, :3].mean(axis=0), gravity_m_s2=self.gmag,
                            window_s=float((ns-self.rest_since)*1e-9))
        if self.mode != "stereo_imu":
            return None
        new_frame = stereo_frame(ns, ids, z, self.cfg.T_cn_cnm1)
        try:
            if ns - prior > 300_000_000:
                raise NotReady("keyframe gap")
            step, count = stereo_step(self.previous_stereo, new_frame, self.cfg)
            event["stereo_inliers"] = count
            self.poses.append((ns, self.poses[-1][1] @ step))
        except NotReady as exc:
            self.poses.clear()
            self.poses.append((ns, np.eye(4)))
            event["stereo_rejected"] = str(exc)
        self.previous_stereo = new_frame
        if self.rest_since is not None or len(self.poses) < 7:
            return None
        times, poses = zip(*self.poses)
        try:
            seed = estimate_motion(times, poses, rate_times, values, self.gmag)
        except NotReady as exc:
            event["dynamic_rejected"] = str(exc)
            return None
        seed["kind"] = "dynamic"
        event["choice"] = "dynamic"
        return seed
