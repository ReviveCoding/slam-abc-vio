"""Clone covariance and lost/prune batch observation variants for the frozen experiment."""
import numpy as np


def clone_jacobian(rotation, extrinsic_rotation, lever_arm, skew):
    J = np.zeros((6, 21))
    J[:3, :3] = extrinsic_rotation
    J[:3, 15:18] = np.eye(3)
    J[3:, :3] = -rotation.T @ skew(lever_arm)
    J[3:, 12:15] = np.eye(3)
    J[3:, 18:21] = rotation.T
    return J


def rotation_observation(H, residual, tolerance):
    if (H.shape[1] - 21) % 6:
        raise ValueError("Invalid clone state layout")
    columns = np.arange(21, H.shape[1]).reshape(-1, 6)
    rotation, translation = columns[:, :3].ravel(), columns[:, 3:].ravel()
    Ht, Hr = H[:, translation], H[:, rotation]
    if np.any(H[:, :21]):
        raise ValueError("Expected a clone-only visual Jacobian")
    U, s, _ = np.linalg.svd(Ht, full_matrices=False)
    Ut = U[:, s > tolerance * s.max(initial=0)]
    projected = Hr - Ut @ (Ut.T @ Hr)
    projected -= Ut @ (Ut.T @ projected)
    Ur, sr, _ = np.linalg.svd(projected, full_matrices=False)
    scale = np.linalg.norm(Hr, 2) if Hr.size else 0
    B = Ur[:, sr > tolerance * scale]
    rank = B.shape[1]
    audit = {"translation_rank": Ut.shape[1], "rotation_rank": rank,
             "translation_leakage": 0., "orthogonality_error": 0.}
    if rank == 0:
        return H[:0], residual[:0], audit
    B = B - Ut @ (Ut.T @ B)
    B, _ = np.linalg.qr(B, mode="reduced")
    small_H = B.T @ H
    leakage = np.linalg.norm(small_H[:, translation], 2) / max(s.max(initial=0), 1e-300)
    orthogonality = np.linalg.norm(B.T @ B - np.eye(rank), 2)
    if leakage > 3*tolerance or orthogonality > 1e-10:
        raise ArithmeticError("Translation projection or whitening lost orthogonality")
    small_H[:, translation] = 0.
    audit.update(translation_leakage=float(leakage), orthogonality_error=float(orthogonality))
    return small_H, B.T @ residual, audit


def visual_extension(variant, tolerance, audit):
    from utils import skew, to_rotation

    def extend(parent):
        class VisualFilter(parent):
            in_rest = False

            def state_augmentation(self, stamp):
                server = self.state_server
                imu = server.imu_state
                old = server.state_cov
                rotation = to_rotation(imu.orientation)
                super().state_augmentation(stamp)
                J = clone_jacobian(rotation, imu.R_imu_cam0, imu.t_cam0_imu, skew)
                cross = J @ old[:21, :]
                corner = J @ old[:21, :21] @ J.T
                P = server.state_cov
                P[-6:, :-6] = cross
                P[:-6, -6:] = cross.T
                P[-6:, -6:] = (corner + corner.T) * .5

            def feature_callback(self, msg):
                if self.decision is not None:
                    self.in_rest = self.decision["accepted"] and not self.decision["released"]
                return super().feature_callback(msg)

            def measurement_update(self, H, r):
                if not len(H) or not self.in_rest:
                    return super().measurement_update(H, r)
                record = {"frame": self.frame, "phase": self.phase, "rows": len(H)}
                audit.append(record)
                if variant == "hold":
                    return
                if variant == "partial":
                    H, r, ranks = rotation_observation(H, r, tolerance)
                    record.update(ranks)
                return super().measurement_update(H, r)
        return VisualFilter
    return extend
