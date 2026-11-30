"""Measurement models in native undistorted normalized-image coordinates."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve

NATIVE = .035
LO, HI = .0004, .070


def design(quality):
    """Two camera observations per stereo timestamp. One sigma per (u,v) observation."""
    quality = np.asarray(quality)
    textures = quality[:, :2].reshape(-1).astype(float)
    age = np.repeat(quality[:, 2], 2)
    return np.column_stack((np.ones(len(textures)),
                            np.clip(np.log((textures + 4.) / 24.), -2., 2.),
                            np.clip(np.log(np.minimum(age, 32.) / 4.), -2., 2.)))


def sigma_rows(quality, model):
    if model is None:
        return np.full(4*len(quality), NATIVE)
    raw = np.exp(design(quality) @ np.asarray(model))
    return np.repeat(np.clip(raw, LO, HI), 2)


def null_basis(hf):
    return np.linalg.svd(hf, full_matrices=True)[0][:, 3:]


def effective(basis, projected_state_cov, sigma):
    return projected_state_cov + (basis.T * np.square(sigma)) @ basis


def score(cov, residual):
    factor = cho_factor(cov, lower=True, check_finite=False)
    nis = float(residual @ cho_solve(factor, residual, check_finite=False))
    logdet = 2 * np.log(factor[0].diagonal()).sum()
    return nis, .5 * (nis + logdet + len(residual)*np.log(2*np.pi))


def for_update(hx, hf, residual, sigma, native_basis=None):
    # Keep upstream measurement_update's native scalar variance after whitening.
    if np.all(sigma == NATIVE):
        basis = native_basis if native_basis is not None else null_basis(hf)
        return basis.T @ hx, basis.T @ residual
    scale = NATIVE / sigma
    basis = null_basis(scale[:, None] * hf)
    return basis.T @ (scale[:, None] * hx), basis.T @ (scale * residual)


def posterior(P, H, r, variance=NATIVE**2, compress=True):
    if not len(r):
        return np.zeros(len(P)), P.copy()
    if compress and H.shape[0] > H.shape[1]:
        q, H = np.linalg.qr(H, mode="reduced")
        r = q.T @ r
    cov = H @ P @ H.T + variance * np.eye(len(r))
    k = cho_solve(cho_factor(cov, lower=True), H @ P).T
    delta = k @ r
    a = np.eye(len(P)) - k @ H
    after = a @ P @ a.T + variance * k @ k.T
    return delta, (after + after.T)/2


def unpack_tracks(data):
    offsets = data["offsets"]
    for i, fid in enumerate(data["fid"]):
        sl = slice(offsets[i], offsets[i+1])
        indices = data["indices"][sl]
        small = data["hx"][sl]
        hx = np.zeros((len(indices)*4, len(data["P"])))
        for j, idx in enumerate(indices):
            hx[4*j:4*j+4, 21+6*idx:27+6*idx] = small[j]
        yield int(fid), hx, data["hf"][sl].reshape(-1, 3), data["r"][sl].reshape(-1), data["q"][sl], int(data["dof"][i]), bool(data["accept"][i])


def square_root_score(h, P, basis, sigma, residual):
    """Evaluate a fixed-coordinate Gaussian through its measurement and state factors."""
    from scipy.linalg import solve_triangular
    m = (basis.T * np.square(sigma)) @ basis
    chol = np.linalg.cholesky((m + m.T) / 2)
    values, vectors = np.linalg.eigh((P + P.T) / 2)
    tolerance = 32 * len(P) * np.finfo(float).eps * max(abs(values).max(), np.finfo(float).tiny)
    if values[0] < -tolerance:
        raise np.linalg.LinAlgError(
            f"Indefinite state prior: min eigenvalue {values[0]}, tolerance {tolerance}")
    prior_factor = vectors * np.sqrt(np.maximum(values, 0))
    z = solve_triangular(chol, residual, lower=True)
    g = solve_triangular(chol, h @ prior_factor, lower=True)
    u, singular, _ = np.linalg.svd(g, full_matrices=True)
    coordinates = u.T @ z
    coordinates[:len(singular)] /= np.hypot(1, singular)
    nis = float(coordinates @ coordinates)
    logdet = 2 * (np.log(chol.diagonal()).sum() + np.log(np.hypot(1, singular)).sum())
    nll = float(.5 * (nis + logdet + len(z)*np.log(2*np.pi)))
    return nis, nll, dict(min_prior_eigenvalue=float(values[0]), roundoff_tolerance=float(tolerance),
                          largest_whitened_state_singular_value=float(singular[0]))
