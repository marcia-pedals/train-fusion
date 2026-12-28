"""Joint multiplicative (log-additive) track comfort inference (Model 1).

Models each ride's observed continuous comfort (or MTVV) at spatial bin `k` on a given
axis as the product of a ride-specific sensitivity gain `g_r` and a shared track profile
`B_k`:

    log C[r, k] = alpha[r] + b[k] + eps[r, k]

Fitted jointly via iteratively reweighted least squares (IRLS) with Huber loss and
per-ride heteroscedastic variance `sigma[r]^2`, anchored so `median(g_r) = 1.0`.
"""

from __future__ import annotations

import numpy as np


def fit_joint_profile(
    mat: np.ndarray,
    *,
    n_iter: int = 30,
    huber_k: float = 1.5,
    prior_sd_alpha: float = 0.75,
    min_sigma: float = 0.06,
    min_val: float = 1e-4,
    tol: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit `log mat[r, k] = alpha[r] + b[k] + eps[r, k]` on `[R, K]` positive values.

    Returns `(profile [K], gains [R], sigmas [R])`:
      - `profile`: inferred track comfort `exp(b)` (m/s^2), NaN in uncovered bins
      - `gains`:   per-ride multiplicative sensitivity `exp(alpha)` (median = 1.0 over active rides)
      - `sigmas`:  per-ride relative residual SD in log-space (NaN for rides with no valid bins)
    """
    mat = np.asarray(mat, dtype=np.float64)
    if mat.ndim != 2:
        raise ValueError(f"expected 2-D array, got {mat.shape}")
    R, K = mat.shape
    if R == 0 or K == 0:
        return np.full(K, np.nan), np.full(R, 1.0), np.full(R, np.nan)

    valid = np.isfinite(mat) & (mat > min_val)
    bin_counts = valid.sum(axis=0)
    ride_counts = valid.sum(axis=1)
    active_k = bin_counts > 0
    active_r = ride_counts > 0

    if not active_k.any():
        return np.full(K, np.nan), np.full(R, 1.0), np.full(R, np.nan)

    L = np.where(valid, np.log(np.where(valid, mat, 1.0)), np.nan)
    b = np.full(K, np.nan, dtype=np.float64)
    b[active_k] = np.nanmedian(L[:, active_k], axis=0)
    alpha = np.zeros(R, dtype=np.float64)

    if active_r.sum() == 1:
        r0 = int(np.flatnonzero(active_r)[0])
        out_prof = np.where(active_k, np.exp(b), np.nan)
        gains = np.ones(R, dtype=np.float64)
        sigmas = np.full(R, np.nan, dtype=np.float64)
        sigmas[r0] = min_sigma
        return out_prof, gains, sigmas

    multi = valid & (bin_counts[None, :] >= 2)
    lambda_a = 1.0 / (prior_sd_alpha ** 2)
    sigma = np.full(R, 0.15, dtype=np.float64)
    w = valid.astype(np.float64)

    L0 = np.where(valid, L, 0.0)
    for _ in range(n_iter):
        alpha_prev = alpha.copy()
        b_prev = b.copy()

        # 1. Update per-ride log-sensitivities alpha[r] with weak ridge prior toward 0
        b0 = np.where(active_k, b, 0.0)
        num_r = (w * (L0 - b0[None, :])).sum(axis=1)
        den_r = w.sum(axis=1) + lambda_a
        alpha = np.where(active_r, num_r / den_r, 0.0)
        alpha[active_r] -= float(np.median(alpha[active_r]))

        # 2. Update per-bin log-comfort b[k]
        num_k = (w * (L0 - alpha[:, None])).sum(axis=0)
        den_k = w.sum(axis=0)
        b = np.where(active_k & (den_k > 0), num_k / np.maximum(den_k, 1e-12), np.nan)

        # 3. Compute residuals and update heteroscedastic per-ride scale sigma[r]
        b0 = np.where(active_k, b, 0.0)
        e = np.where(valid, L0 - alpha[:, None] - b0[None, :], 0.0)

        if multi.any():
            e_multi = np.abs(e[multi])
            sigma_glob = max(1.4826 * float(np.median(e_multi)), min_sigma)
        else:
            sigma_glob = 0.15

        for r in np.flatnonzero(active_r):
            mr = multi[r]
            nm = int(mr.sum())
            if nm >= 10:
                s_raw = 1.4826 * float(np.median(np.abs(e[r, mr])))
                # Shrink mildly toward global scale (10 pseudo-observations)
                s_shrunk = np.sqrt((nm * s_raw * s_raw + 10.0 * sigma_glob * sigma_glob) / (nm + 10.0))
                sigma[r] = max(float(s_shrunk), min_sigma)
            else:
                sigma[r] = sigma_glob

        # 4. Update Huber IRLS weights w[r, k]
        inv_var = 1.0 / (sigma[:, None] ** 2)
        u = np.abs(e) / sigma[:, None]
        h = np.where(u <= huber_k, 1.0, huber_k / np.maximum(u, 1e-12))
        w = np.where(valid, inv_var * h, 0.0)

        da = float(np.max(np.abs(alpha - alpha_prev)))
        db = float(np.nanmax(np.abs(b[active_k] - b_prev[active_k])))
        if da < tol and db < tol:
            break

    profile = np.where(active_k, np.exp(b), np.nan)
    gains = np.where(active_r, np.exp(alpha), 1.0)
    sigmas = np.where(active_r, sigma, np.nan)
    return profile, gains, sigmas
