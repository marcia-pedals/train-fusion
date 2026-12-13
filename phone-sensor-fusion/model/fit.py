"""Learn the model's parameters from labelled recordings.

Input: the per-frame measurements (features/) and per-frame labels (labels/frames.py) of
the training recordings. Output: one JSON-able dict (written to params/all.json, or to data/ for the leave-one-out fits):

  phone        features/phone_state.py's classifier
  tone, wheel  features/comb.py's tables, for the audio and the accelerometer line spectra
               (wheel: separately for a resting and for a held phone)
  chime        P(chime measurement category | that chime's mode / any other mode)
  level        rumble_db and vib_db as Gaussians whose mean depends on speed (vib: for a
               resting phone only), with a weight < 1 that discounts the frame-to-frame
               correlation of their residuals (an HMM assumes there is none)
  dynamics     per regime (braking, coasting, accelerating at part or at full traction)
               and per speed: P(speed change over the next second), P(next second's
               regime); P(regime | pulling away)
  dwell        mean time spent in each stopped mode (the chimes; the waits are LONG_WAIT_S)

Every block has a prior (a few pseudo-observations of a sensible default), so a training
set lacking some situation, e.g. no resting phone, still yields a complete model.
"""

from __future__ import annotations

import numpy as np

from features import comb, phone_state
from labels.frames import CLOSE_CHIME, OPEN, OPEN_CHIME, POST, PRE, UNKNOWN, FrameLabels
from model import states

CHIME_EDGES = [0.15, 0.7]  # measurement (fraction of the second) -> 3 categories
# pseudo-count per category. Small: in ~4000 labelled seconds the detector never fired
# outside a chime, and we'd rather believe that than the 1/N a count of one would claim
CHIME_PSEUDO = 0.05
LEVEL_V_KNOTS = np.array([0.0, 1.5, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0])  # m/s
DYN_MAX_STEP = 6  # speed change per frame in units of DV: +-1.5 m/s^2
# regimes: the labelled speed change over 2 * REGIME_HALF + 1 s against +-A_COAST. Traction
# never gives less than ~0.35 m/s^2 and braking rarely less than ~0.2; coasting (line speed,
# drag) stays within ~0.1
REGIME_HALF = 2
A_COAST = 0.15  # m/s^2
# dynamics tables per speed, smoothed over speed (kernel_weights()). A table over 13 steps
# whose common entries (p ~ 0.1-0.3) should be known to ~+-0.03 needs ~200-300 independent
# seconds; neighbouring seconds of one ride aren't independent, so this errs high
DYN_N_EFF = 300.0  # seconds of data each speed's table should rest on
DYN_H_MIN, DYN_H_MAX = 0.25, 10.0  # m/s: kernel sd limits (one grid step; most of a speed range)
DYN_H_GRID = np.geomspace(DYN_H_MIN, DYN_H_MAX, 60)
DYN_PRIOR = 10.0  # pseudo-seconds of the regime's distribution over all speeds
CLAMP_N = 20  # seconds: a step table's centre isn't extended past the speeds with fewer than this beyond them
# the part / full traction mixture (fit_split())
SPLIT_GRID = np.arange(0.0, 38.01, 0.5)  # m/s: where its parameters are kept
SPLIT_H = 1.5  # m/s: kernel sd of the M step
SPLIT_SD_MIN = 0.03  # m/s^2
SPLIT_ITER = 200
DWELL_PRIOR_S = {OPEN_CHIME: 6.0, CLOSE_CHIME: 8.0}
DWELL_PRIOR_WEIGHT = 2.0
# Mean dwell of the three waits (stopped before the doors open, doors open, stopped after
# they close), set rather than fitted: a train can be held at a platform for many minutes,
# and the labels have too few such holds to learn it. With the fitted means (2-21 s) every
# second of a long hold cost evidence, and a stand that the sensors can't tell from slow
# motion (phone in a hand) read as moving. At 1200 s a second's wait costs ~0.001 nats, and
# leaving the wait costs log(1200) ~ 7 nats once, which a door chime or a departure pays easily.
LONG_WAIT_S = 1200.0
MIN_LEVEL_FRAMES = 15


def _autocorr(res_runs: list[np.ndarray], max_lag=30) -> np.ndarray:
    """[max_lag + 1] sample autocorrelation rho[0..max_lag] of residuals given as contiguous runs."""
    num, den = np.zeros(max_lag + 1), 0.0
    for r in res_runs:
        if len(r) <= max_lag + 1:
            continue
        r = r - r.mean()
        den += np.sum(r * r)
        for k in range(1, max_lag + 1):
            num[k] += np.sum(r[k:] * r[:-k])
    if den == 0:
        out = np.zeros(max_lag + 1)
        out[0] = 1.0
        return out
    rho = num / den
    rho[0] = 1.0
    return rho


def _autocorr_time(res_runs: list[np.ndarray], max_lag=30) -> float:
    """Integrated autocorrelation time (frames) of residuals given as contiguous runs."""
    rho = _autocorr(res_runs, max_lag)
    tau = 1.0
    for k in range(1, max_lag + 1):
        if rho[k] < 0.05:
            break
        tau += 2 * rho[k]
    return float(tau)


def _ar1_phi(rho: np.ndarray) -> float:
    """AR(1) persistence phi that zeroes the lag-2 autocorrelation of innovations e_t - phi e_{t-1}:
    rho[2] phi^2 - (rho[1] + rho[3]) phi + rho[2] = 0 (exact for slow AR(1) + white frame noise).
    Falls back to rho[1] when the quadratic has no real root; clamped to [0, 0.85]."""
    r1, r2, r3 = float(rho[1]), float(rho[2]), float(rho[3])
    if r2 > 0.05:
        b = r1 + r3
        disc = b * b - 4.0 * r2 * r2
        if disc >= 0.0:
            return float(np.clip((b - np.sqrt(disc)) / (2.0 * r2), 0.0, 0.85))
    return float(np.clip(r1, 0.0, 0.85))


def _runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
    return list(zip(edges[::2], edges[1::2]))


def fit_level(xs: list[np.ndarray], labels: list[FrameLabels], masks: list[np.ndarray],
              per_ride_offset: bool = False, stopped_modes: bool = False, ar1: bool = False) -> dict | None:
    """x ~ N(mean(v), sd): mean piecewise linear over LEVEL_V_KNOTS (knot 0 = standing).
    With `per_ride_offset=True`, each recording has its own scalar offset (for gain-dependent
    measurements like audio rumble), and `mean` is anchored at 0 for standing (OPEN when
    `stopped_modes=True`, else v = 0). With `stopped_modes=True`, each of the 5 stopped modes
    (PRE, OPEN_CHIME, OPEN, CLOSE_CHIME, POST) gets its own mean (`stopped_mean`). With
    `ar1=True`, also fits AR(1) residual parameters (`ar_phi`, `ar_sd`, `ar_weight`) where
    `ar_weight` preserves the long-run steady-state precision 1 / (tau * sd^2)."""
    knots = LEVEL_V_KNOTS
    n_st = states.N_STOPPED
    open_idx = states.idx(OPEN)
    if stopped_modes:
        oks = [m & l.confident & np.isfinite(l.v) & np.isfinite(x)
               & ((l.v > 0) | ((l.mode >= 1) & (l.mode <= n_st))) for x, m, l in zip(xs, masks, labels)]
        ks = [np.where(l.v == 0, np.clip(l.mode - 1, 0, n_st - 1),
                       n_st + np.digitize(l.v, (knots[1:-1] + knots[2:]) / 2)) for l in labels]
        n_cats = n_st + len(knots) - 1
        anchor_idx = open_idx
    else:
        oks = [m & l.confident & np.isfinite(l.v) & np.isfinite(x) for x, m, l in zip(xs, masks, labels)]
        ks = [np.where(l.v == 0, 0, 1 + np.digitize(l.v, (knots[1:-1] + knots[2:]) / 2)) for l in labels]
        n_cats = len(knots)
        anchor_idx = 0
    ok = np.concatenate(oks)
    k = np.concatenate(ks)
    stand_ok = (ok & (k < n_st)) if stopped_modes else (ok & (k == 0))
    if ok.sum() < 10 * MIN_LEVEL_FRAMES or stand_ok.sum() < MIN_LEVEL_FRAMES:
        return None

    def _fit_means(x_all):
        means = np.full(n_cats, np.nan)
        for j in range(n_cats):
            m = ok & (k == j)
            if m.sum() >= MIN_LEVEL_FRAMES:
                means[j] = np.median(x_all[m])
        if stopped_modes:
            fallback = means[open_idx] if np.isfinite(means[open_idx]) else float(np.nanmedian(means[:n_st]))
            if not np.isfinite(fallback):
                fallback = float(np.median(x_all[stand_ok]))
            for j in range(n_st):
                if not np.isfinite(means[j]):
                    means[j] = fallback
            good_mv = np.isfinite(means[n_st:])
            means[n_st:] = np.interp(knots[1:], knots[1:][good_mv], means[n_st:][good_mv])
        else:
            good = np.isfinite(means)
            means = np.interp(knots, knots[good], means[good])
        return means

    if per_ride_offset:
        deltas = np.array([float(np.median(x[o])) if o.any() else 0.0 for x, o in zip(xs, oks)])
        for _ in range(8):
            x = np.concatenate([xx - d for xx, d in zip(xs, deltas)])
            means = _fit_means(x)
            means = means - means[anchor_idx]
            for i, (xx, o, ki) in enumerate(zip(xs, oks, ks)):
                if o.any():
                    deltas[i] = float(np.median(xx[o] - means[ki[o]]))
        x = np.concatenate([xx - d for xx, d in zip(xs, deltas)])
    else:
        x = np.concatenate(xs)
        means = _fit_means(x)

    # Evaluate residuals against the continuous interpolated curve (matching emissions.py)
    if stopped_modes:
        mv_means = means[n_st:]
        st_means = means[:n_st]
        mu_all = np.concatenate([
            np.where(l.v == 0, st_means[np.clip(l.mode - 1, 0, n_st - 1)],
                     np.interp(np.nan_to_num(l.v), knots[1:], mv_means))
            for l in labels
        ])
        mean_knots = np.r_[st_means[open_idx], mv_means]
    else:
        mu_all = means[k]
        mean_knots = means
    res = x - mu_all
    sd = max(float(1.4826 * np.median(np.abs(res[ok] - np.median(res[ok])))), 0.5)
    res_runs, at = [], 0
    for xx, o in zip(xs, oks):
        for a, b in _runs(o):
            res_runs.append(res[at + a:at + b])
        at += len(xx)
    rho = _autocorr(res_runs)
    tau = 1.0
    for lag in range(1, len(rho)):
        if rho[lag] < 0.05:
            break
        tau += 2 * rho[lag]
    out = {"knots": knots.tolist(), "mean": mean_knots.round(3).tolist(), "sd": round(sd, 3),
           "weight": round(1 / tau, 4), "n_frames": int(ok.sum())}
    if stopped_modes:
        out["stopped_mean"] = st_means.round(3).tolist()
    if ar1:
        phi = _ar1_phi(rho)
        innovs = [r[1:] - phi * r[:-1] for r in res_runs if len(r) > 2]
        if innovs:
            ia = np.concatenate(innovs)
            ar_sd = max(float(1.4826 * np.median(np.abs(ia - np.median(ia)))), 0.5)
            # Match long-run steady-state precision 1 / (tau * sd^2) so sustained constant
            # stretches aren't over-counted while changes gain 1 / (1 - phi)^2 precision.
            ar_w = min(1.0, (ar_sd ** 2) / (tau * (sd ** 2) * max((1.0 - phi) ** 2, 1e-4)))
            out["ar_phi"] = round(phi, 4)
            out["ar_sd"] = round(ar_sd, 3)
            out["ar_weight"] = round(ar_w, 4)
    return out


def fit_chime(xs, labels, mode) -> dict:
    cat = np.digitize(np.concatenate(xs), CHIME_EDGES)
    is_mode = np.concatenate([l.mode == mode for l in labels])
    out = {}
    for name, m in (("in", is_mode), ("out", ~is_mode)):
        n = np.bincount(cat[m], minlength=3) + CHIME_PSEUDO
        # significant figures, not decimals: the pseudo-count must not round to 0 (log 0)
        out[name] = [float(f"{x:.4g}") for x in n / n.sum()]
    return out


def regime_accel(v: np.ndarray) -> np.ndarray:
    """Per frame t, the speed change over the 2 * REGIME_HALF + 1 s centred on the step
    t -> t + 1, m/s^2 (nan where it can't be had). One-second differences of the labels are
    too jittery to classify on their own; this window still resolves a coast of a few seconds."""
    h = REGIME_HALF
    a = np.full(len(v), np.nan)
    i = np.arange(h, len(v) - h - 1)
    a[i] = (v[i + h + 1] - v[i - h]) / ((2 * h + 1) * states.DT)
    return a


def fit_split(labels: list[FrameLabels]) -> dict:
    """Accelerating comes in two kinds: full traction, a narrow curve (~1 m/s^2 up to 12 m/s,
    falling to ~0.36 at line speed), and part traction below it (~0.65 m/s^2 at low speeds,
    ~0.15 below the curve higher up). A two-component Gaussian mixture over the accelerating
    seconds' regime_accel(), whose means, sds and shares vary with speed: EM, each M step
    kernel-smoothed over speed (sd SPLIT_H), started from the 35th and 85th percentiles.
    Returns its parameters on SPLIT_GRID, per component (part, full)."""
    vs, as_ = [], []
    for l in labels:
        c = l.confident & np.isfinite(l.v)
        a = regime_accel(np.where(l.confident, l.v, np.nan))
        m = (a > A_COAST) & c
        vs.append(l.v[m]); as_.append(a[m])
    V, A = np.concatenate(vs), np.concatenate(as_)
    W = np.exp(-0.5 * ((SPLIT_GRID[:, None] - V[None, :]) / SPLIT_H) ** 2)
    W_sum = W.sum(axis=1)
    A2 = A * A
    mu = np.zeros((2, len(SPLIT_GRID)))
    for k, q in ((0, 35), (1, 85)):
        for j, u in enumerate(SPLIT_GRID):
            near = np.abs(V - u) < 2
            mu[k, j] = np.percentile(A[near], q) if near.sum() > 5 else np.nan
    mu = np.array([np.interp(SPLIT_GRID, SPLIT_GRID[np.isfinite(m)], m[np.isfinite(m)]) for m in mu])
    sd, share = np.full_like(mu, 0.1), np.full_like(mu, 0.5)
    pos = np.clip((V - SPLIT_GRID[0]) / (SPLIT_GRID[1] - SPLIT_GRID[0]), 0.0, len(SPLIT_GRID) - 1.0)
    idx = np.minimum(pos.astype(int), len(SPLIT_GRID) - 2)
    frac = pos - idx
    for _ in range(SPLIT_ITER):
        m = mu[:, idx] + frac * (mu[:, idx + 1] - mu[:, idx])
        s = sd[:, idx] + frac * (sd[:, idx + 1] - sd[:, idx])
        p = share[:, idx] + frac * (share[:, idx + 1] - share[:, idx])
        lik = p * np.exp(-0.5 * ((A - m) / s) ** 2) / s
        R = lik / np.maximum(lik.sum(axis=0, keepdims=True), 1e-300)
        # (W * R[k]) @ x == W @ (R[k] * x): one BLAS matmul instead of two [77, N] temporaries
        S = W @ np.stack([R[0], R[0] * A, R[0] * A2, R[1], R[1] * A, R[1] * A2], axis=1)
        prev = (mu.copy(), sd.copy(), share.copy())
        for k in range(2):
            n, s1, s2 = S[:, 3 * k], S[:, 3 * k + 1], S[:, 3 * k + 2]
            mu[k] = s1 / n
            sd[k] = np.sqrt(np.maximum(s2 / n - mu[k] ** 2, SPLIT_SD_MIN**2))
            share[k] = n / W_sum
        if max(np.max(np.abs(mu - prev[0])), np.max(np.abs(sd - prev[1])), np.max(np.abs(share - prev[2]))) < 1e-7:
            break
    return {"speeds": SPLIT_GRID.tolist(), "mean": mu.round(4).tolist(), "sd": sd.round(4).tolist(),
            "share": share.round(4).tolist()}


def _split_resp(V, A, mu, sd, share) -> np.ndarray:
    """[2, n] P(part, full traction | speed, acceleration)."""
    at = lambda x: np.array([np.interp(V, SPLIT_GRID, row) for row in x])
    m, s, p = at(mu), at(sd), at(share)
    lik = p * np.exp(-0.5 * ((A - m) / s) ** 2) / s
    return lik / np.maximum(lik.sum(axis=0, keepdims=True), 1e-300)


def regime_labels(split: dict):
    """A function (v, confident) -> per frame t, the regime (states.REGIMES) of the step from
    t to t + 1, -1 where the labels can't tell: regime_accel() against +-A_COAST, with
    accelerating split into part and full traction by the mixture fit_split() returned."""
    mu, sd, share = (np.asarray(split[k]) for k in ("mean", "sd", "share"))

    def label(v: np.ndarray, confident: np.ndarray) -> np.ndarray:
        a = regime_accel(np.where(confident, v, np.nan))
        g = np.full(len(v), -1)
        g[a < -A_COAST] = states.BRAKING
        g[np.abs(a) <= A_COAST] = states.COASTING
        acc = np.flatnonzero(a > A_COAST)
        if len(acc):
            R = _split_resp(v[acc], a[acc], mu, sd, share)
            g[acc] = np.where(R[1] > 0.5, states.ACCEL_FULL, states.ACCEL_PART)
        return g
    return label


def _kernel_weights_unique(x: np.ndarray, grid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """([len(grid), len(ux)] kernel weight per unique observation, [len(x)] inverse index,
    [len(grid)] kernel sd): compact representation of kernel_weights()."""
    if not len(x):
        return np.zeros((len(grid), 0)), np.zeros(0, dtype=int), np.full(len(grid), DYN_H_MAX)
    ux, inv_idx, counts = np.unique(x, return_inverse=True, return_counts=True)
    du2 = -0.5 * (grid[:, None] - ux[None, :]) ** 2
    lo = np.zeros(len(grid), dtype=int)
    hi = np.full(len(grid), len(DYN_H_GRID) - 1, dtype=int)
    while np.any(lo < hi):
        mid = (lo + hi) // 2
        n = np.exp(du2 / (DYN_H_GRID[mid][:, None] ** 2)) @ counts
        ok = n >= DYN_N_EFF
        hi = np.where(ok, mid, hi)
        lo = np.where(ok, lo, np.minimum(mid + 1, len(DYN_H_GRID) - 1))
    h = DYN_H_GRID[hi]
    w_u = np.exp(du2 / (h[:, None] ** 2))
    return w_u, inv_idx, h


def kernel_weights(x: np.ndarray, grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """([len(grid), len(x)] kernel weight of each observation at each grid speed, [len(grid)]
    the kernel sd): per speed the narrowest Gaussian (from DYN_H_MIN up, at most DYN_H_MAX)
    that holds DYN_N_EFF seconds of data, the nearest-neighbour bandwidth rule. Where data
    is dense, a table describes its own speed; where it is sparse, it pools as widely as it
    must for its probabilities to be about as well determined everywhere."""
    w_u, inv_idx, h = _kernel_weights_unique(x, grid)
    return w_u[:, inv_idx], h


def _switch_table(x: np.ndarray, y: np.ndarray, grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """P(next regime | speed) at every speed of `grid`, from observations (speed x, next
    regime y): kernel-weighted counts (kernel_weights()), plus a Dirichlet prior of
    DYN_PRIOR pseudo-seconds distributed like all the observations at any speed, which is
    what a speed the kernel can't collect enough for falls back on.
    Returns ([len(grid), N_R] probabilities, [len(grid)] kernel sd)."""
    pooled = np.bincount(y, minlength=states.N_R) + 0.5
    pooled = pooled / pooled.sum()
    w_u, inv_idx, h = _kernel_weights_unique(x, grid)
    if len(y):
        # Aggregate counts per (unique speed, next regime) before multiplying by w_u
        n_u = w_u.shape[1]
        u_counts = np.bincount(inv_idx * states.N_R + y, minlength=n_u * states.N_R).reshape(n_u, states.N_R)
        counts = w_u @ u_counts
    else:
        counts = np.zeros((len(grid), states.N_R))
    return (counts + DYN_PRIOR * pooled) / (counts.sum(axis=1, keepdims=True) + DYN_PRIOR), h


def centred_steps(obs: np.ndarray, grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """P(step | speed) at every speed of `grid` from one regime's observations (speed, step,
    speed change in m/s per second; dynamics_observations()), as ([len(grid), steps],
    [len(grid)] kernel sd).

    Simply counting the steps of nearby speeds would flatten a sloping curve wherever the
    kernel has to be wide (few seconds of the regime there), pulling the table towards the
    regime's values at other speeds. Instead the kernel (kernel_weights()) is used twice:
      centre  at each speed, the local-linear fit of the speed change (weighted least squares
              on a line through the speed, its value there), which follows a sloping curve.
              Not extended past the data: beyond the speeds with fewer than CLAMP_N of the
              regime's seconds outside them, held at its value there (a straight line read
              off where all the data is on one side would just continue the trend);
      shape   each observation's deviation from the centre at its own speed, pooled with the
              same weights and placed around the centre at this speed. Each value is shared
              between the two steps it falls between, in proportion.
    Plus DYN_PRIOR pseudo-seconds of all the regime's deviations, equally weighted, around
    the same centre."""
    M, DV = DYN_MAX_STEP, states.DV
    x, a = obs[:, 0], obs[:, 2]
    w_u, inv_idx, h = _kernel_weights_unique(x, grid)
    n_grid = len(grid)
    s0 = np.empty(n_grid)
    s1 = np.empty(n_grid)
    s2 = np.empty(n_grid)
    t0 = np.empty(n_grid)
    t1 = np.empty(n_grid)
    chunk = 16
    for g0 in range(0, n_grid, chunk):
        g1 = min(g0 + chunk, n_grid)
        w = w_u[g0:g1][:, inv_idx]
        d = x[None, :] - grid[g0:g1, None]
        wd = w * d
        s0[g0:g1] = w.sum(1)
        s1[g0:g1] = wd.sum(1)
        s2[g0:g1] = (wd * d).sum(1)
        t0[g0:g1] = w @ a
        t1[g0:g1] = wd @ a
    det = s0 * s2 - s1**2
    flat = det <= 1e-9 * np.maximum(s0 * s2, 1e-300)
    centre = np.where(flat, t0 / np.maximum(s0, 1e-300), (s2 * t0 - s1 * t1) / np.where(flat, 1.0, det))
    xs = np.sort(x)
    lo_x, hi_x = xs[min(CLAMP_N, len(xs) - 1)], xs[max(len(xs) - 1 - CLAMP_N, 0)]
    centre = np.interp(np.clip(grid, lo_x, hi_x), grid, centre)
    e = a - np.interp(x, grid, centre)

    K = 2 * M + 1
    counts = np.empty((n_grid, K))
    prior = np.empty((n_grid, K))
    for g0 in range(0, n_grid, chunk):
        g1 = min(g0 + chunk, n_grid)
        nr = g1 - g0
        pos = np.clip((centre[g0:g1, None] + e[None, :]) / DV + M, 0, 2 * M)
        lo = np.minimum(np.floor(pos).astype(int), 2 * M - 1)
        frac = pos - lo
        idx = (np.arange(nr)[:, None] * K + lo).ravel()
        f_flat = frac.ravel()
        omf_flat = 1.0 - f_flat
        n_bins = nr * K
        w_flat = w_u[g0:g1][:, inv_idx].ravel()
        counts[g0:g1] = (np.bincount(idx, w_flat * omf_flat, minlength=n_bins)
                         + np.bincount(idx + 1, w_flat * f_flat, minlength=n_bins)).reshape(nr, K)
        prior[g0:g1] = (np.bincount(idx, omf_flat, minlength=n_bins)
                        + np.bincount(idx + 1, f_flat, minlength=n_bins)).reshape(nr, K)
    prior = prior / len(x) + 1e-4
    prior /= prior.sum(axis=1, keepdims=True)
    return (counts + DYN_PRIOR * prior) / (counts.sum(axis=1, keepdims=True) + DYN_PRIOR), h


def fit_dynamics(labels: list[FrameLabels]) -> dict:
    """Per regime (states.REGIMES) and per speed (the grid, and 0 for pulling away):

      split     the part / full traction mixture the regimes were labelled with (fit_split())
      p_step    P(speed change over the next second, in steps of DV | regime of that
                second, speed) (centred_steps())
      p_regime  P(regime of the next second | regime of the last one, speed) (_switch_table())
      p_launch  P(regime | pulling away from a stand)
      bandwidth the kernel sd of each speed's tables; n: seconds behind each regime's tables

    From consecutive, confidently labelled frames of which at least one is moving, each
    step labelled by regime_labels()."""
    grid = np.r_[0.0, states.V_MOVING]
    split = fit_split(labels)
    step_obs, switch_obs = dynamics_observations(labels, regime_labels(split))
    p_step, p_regime, h_step, h_regime, n = [], [], [], [], []
    for r in range(states.N_R):
        so, wo = step_obs[r], switch_obs[r]
        ps, hs = centred_steps(so, grid)
        pr, hr = _switch_table(wo[:, 0], wo[:, 1].astype(int), grid)
        p_step.append(ps.round(7).tolist()); p_regime.append(pr.round(7).tolist())
        h_step.append(hs.tolist()); h_regime.append(hr.tolist())
        n.append({"steps": len(so), "switches": int((wo[:, 1] != r).sum()), "of": len(wo)})
    launches = np.array([np.sum((so[:, 0] == 0) & (so[:, 1] > 0)) for so in step_obs]) + 0.5
    return {"max_step": DYN_MAX_STEP, "a_coast": A_COAST, "split": split, "p_step": p_step, "p_regime": p_regime,
            "p_launch": (launches / launches.sum()).round(5).tolist(),
            "bandwidth": {"step": h_step, "regime": h_regime}, "n": n}


def dynamics_observations(labels: list[FrameLabels], label_regimes):
    """What fit_dynamics() counts, per regime, with the regimes `label_regimes` gives
    (regime_labels()):
      steps     [n, 3]: speed, speed change over the next second in steps of DV (clipped to
                +-DYN_MAX_STEP), and the same unrounded, in m/s per second
      switches  [n, 2]: speed, the regime of the next second
    From consecutive, confidently labelled frames of which at least one is moving."""
    M = DYN_MAX_STEP
    step_obs = [[] for _ in range(states.N_R)]
    switch_obs = [[] for _ in range(states.N_R)]
    for l in labels:
        v, c = np.nan_to_num(l.v), l.confident & np.isfinite(l.v)
        g = label_regimes(l.v, l.confident)
        ok = c[:-1] & c[1:] & ((v[:-1] > 0) | (v[1:] > 0)) & (g[:-1] >= 0)
        dv = (v[1:] - v[:-1]) / states.DT
        step = np.clip(np.round(dv * states.DT / states.DV), -M, M)
        for r in range(states.N_R):
            m = ok & (g[:-1] == r)
            step_obs[r].append(np.c_[v[:-1][m], step[m], dv[m]])
        # the regime the train was in at t (that of the step into t) and the one it takes next
        sw = c[1:-1] & (v[1:-1] > 0) & (g[:-2] >= 0) & (g[1:-1] >= 0)
        for r in range(states.N_R):
            m = sw & (g[:-2] == r)
            switch_obs[r].append(np.c_[v[1:-1][m], g[1:-1][m]])
    return [np.concatenate(x) for x in step_obs], [np.concatenate(x) for x in switch_obs]


def fit_dwell(labels: list[FrameLabels]) -> dict:
    """Mean seconds in each stopped mode: the chimes' from complete visits, the waits LONG_WAIT_S."""
    out = {str(mode): LONG_WAIT_S for mode in (PRE, OPEN, POST)}
    for mode in DWELL_PRIOR_S:
        durs = []
        for l in labels:
            for a, b in _runs(l.mode == mode):
                if a > 0 and b < len(l.mode) and l.mode[a - 1] != UNKNOWN and l.mode[b] != UNKNOWN:
                    durs.append(b - a)
        w, m0 = DWELL_PRIOR_WEIGHT, DWELL_PRIOR_S[mode]
        out[str(mode)] = round((sum(durs) + w * m0) / (len(durs) + w), 2)
    return out


def fit(frames: list[dict], labels: list[FrameLabels]) -> dict:
    p = {"phone": phone_state.fit(frames, labels)}
    phones = [phone_state.apply(p["phone"], f) for f in frames]
    # learn each phone-dependent block from frames that are labelled, and classified, as that state
    rest, held = ([(ph.argmax(axis=1) == k) & (l.phone == k) for ph, l in zip(phones, labels)]
                  for k in (phone_state.RESTING, phone_state.HELD))
    vs = [np.nan_to_num(l.v) for l in labels]
    known = [l.confident & np.isfinite(l.v) for l in labels]

    # the tables are fitted on what they are applied to: line spectra with steady lines taken out
    p["tone"] = comb.fit([comb.steady_removed(f, "tone_spec") for f in frames], frames[0]["tone_f"], vs, known,
                         ratio_range=(12.0, 66.0), ratio_step=0.05)
    # wheel-rotation and bogie-geometry lines: one set of tables per phone state they can be
    # seen in (a hand damps and adds to what the phone feels, so the same line is fainter
    # there). Resting phones see both the 1x wheel fundamental (~0.350) and the bogie
    # wheelbase (~0.369) plus fainter car-geometry lines (~0.43, 0.49); joint_wheel_1x models
    # the two colliding 1x lines with a joint 2-D isotonic LLR table over (z_wheel, z_wb).
    acc_specs = [comb.steady_removed(f, "accel_spec") for f in frames]
    p["wheel"] = {
        "resting": comb.fit(acc_specs, frames[0]["accel_f"], vs, [k & m for k, m in zip(known, rest)],
                            ratio_range=(0.2, 1.38), ratio_step=0.0025,
                            peak_prominence=comb.WHEEL_PEAK_PROMINENCE_DB,
                            max_partials=comb.WHEEL_MAX_PARTIALS, joint_wheel_1x=True),
        "held": comb.fit(acc_specs, frames[0]["accel_f"], vs, [k & m for k, m in zip(known, held)],
                         ratio_range=(0.2, 1.38), ratio_step=0.0025),
    }
    p["chime"] = {"open": fit_chime([f["open_chime"] for f in frames], labels, OPEN_CHIME),
                  "close": fit_chime([f["close_chime"] for f in frames], labels, CLOSE_CHIME)}
    p["level"] = {"rumble": fit_level([f["rumble_db"] for f in frames], labels,
                                      [np.ones(len(l.v), bool) for l in labels],
                                      per_ride_offset=True, stopped_modes=True, ar1=True)}
    # vibration only for a resting phone: in a hand it measures the hand (a still hand
    # reads like a train at 30 m/s on the held curves, which barely change with speed)
    for i, band in enumerate(("vib_low", "vib_high")):
        p["level"][f"{band}/resting"] = fit_level([f["vib_db"][:, i] for f in frames], labels, rest)
    p["dynamics"] = fit_dynamics(labels)
    p["dwell"] = fit_dwell(labels)
    return p
