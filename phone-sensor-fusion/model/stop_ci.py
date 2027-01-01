"""Event-time credible intervals and 10-fold CV calibration evaluation for the 10 Hz HMM.

Extracts the exact posterior distribution `p(T* = k | y)` over each detected stop-event
transition time (`wheel_stop`, `open_start`, `open_end`, `close_start`, `close_end`,
`wheel_start`) directly from the 10 Hz HMM's forward-backward pairwise transition
posteriors:

    xi(k) = P(s_{k-1} in BEFORE, s_k in AFTER | y_{0 : k_obs})

Supports all three inference horizons:
  - `filt (0s)`:    causal posterior at `k_obs = k_detect` (when the event first appears)
  - `settled (2s)`: causal posterior at `k_obs = k_detect + 20` (after the 2.0 s settle lag)
  - `smooth`:       full-ride offline posterior `y_{0 : T10 - 1}`

Evaluates both raw HMM credible intervals and out-of-fold calibrated intervals (2-parameter
temperature + Gaussian floor `(tau, sigma_0)` fitted by NLL on training folds) on:
  - empirical coverage at nominal 50%, 80%, 90%, 95%,
  - sharpness (median / p90 width of the 80% and 90% intervals),
  - discrimination (Spearman rank correlation of CI width with |err|, plus median |err|
    in the narrowest vs widest CI quartiles),
  - PIT tail symmetry (`< q05`, `> q95`, PIT median).

    python -m model.stop_ci [--folds 10] [--jobs N]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
from scipy import optimize, stats

from common import parallel, paths
from features import comb, frames, frames10hz, phone_state
from labels.frames import frame_labels
from model import infer as infer1hz, stop_events as se

DT = se.DT  # 0.1 s
HZ = se.HZ  # 10

WINDOW_HALF_S = 4.0
WINDOW_HALF_TICKS = int(round(WINDOW_HALF_S * HZ))  # ±4.0 s local transition window
SETTLE_LAG_TICKS = 20  # 2.0 s
NOMINAL_LEVELS = (0.50, 0.80, 0.90, 0.95)


def _event_state_masks() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return `(before_mask, after_mask)` boolean arrays over `N_STATES` for each event."""
    S = se.N_STATES
    open_m = np.zeros(S, bool); open_m[se.OPEN_CH_STATES] = True
    close_m = np.zeros(S, bool); close_m[se.CLOSE_CH_STATES] = True
    return {
        "wheel_stop": (se.IS_MOVING.copy(), se.IS_STOPPED.copy()),
        "wheel_start": (se.IS_STOPPED.copy(), se.IS_MOVING.copy()),
        "open_start": (~open_m, open_m),
        "open_end": (open_m, ~open_m),
        "close_start": (~close_m, close_m),
        "close_end": (close_m, ~close_m),
    }


EVENT_MASKS = _event_state_masks()


def masked_transitions(A: np.ndarray) -> dict[str, np.ndarray]:
    """Precompute `A_ev[i, j] = A[i, j]` for `i in BEFORE, j in AFTER` else 0."""
    out: dict[str, np.ndarray] = {}
    for kind, (bm, am) in EVENT_MASKS.items():
        out[kind] = A * (bm[:, None] & am[None, :])
    return out


# ---------------------------------------------------------------------------
# Exact transition-time posterior PMF `p(T* = k | y_{0 : k_obs})`
# ---------------------------------------------------------------------------

def full_backward(b: np.ndarray, A: np.ndarray) -> np.ndarray:
    """Full-ride normalized backward vectors `beta [T, S]`."""
    T, S = b.shape
    beta = np.ones((T, S), dtype=np.float64)
    for t in range(T - 2, -1, -1):
        bt = A @ (b[t + 1] * beta[t + 1])
        s = float(bt.sum())
        beta[t] = bt / s if s > 0.0 else np.full(S, 1.0 / S)
    return beta


def local_backward_from(b: np.ndarray, A: np.ndarray, k_lo: int, k_obs: int) -> np.ndarray:
    """Exact causal backward vectors `beta[k_lo .. k_obs]` conditioned ONLY on `y_{0 : k_obs}`."""
    S = b.shape[1]
    n = k_obs - k_lo + 1
    beta = np.ones((n, S), dtype=np.float64)
    for i in range(n - 2, -1, -1):
        bt = A @ (b[k_lo + i + 1] * beta[i + 1])
        s = float(bt.sum())
        beta[i] = bt / s if s > 0.0 else np.full(S, 1.0 / S)
    return beta


def transition_pmf_local(
    alpha: np.ndarray,
    b: np.ndarray,
    A: np.ndarray,
    A_ev: np.ndarray,
    k_lo: int,
    k_hi: int,
    *,
    beta_full: np.ndarray | None = None,
    k_obs: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact normalized transition-time PMF `(ticks [M], probs [M])` for `k in [k_lo .. k_hi]`.

    Transition at tick `k` means `s_{k-1} in BEFORE` and `s_k in AFTER` (spanning bin
    boundary `k * DT`, represented continuously as uniform on `[(k - 0.5)*DT, (k + 0.5)*DT]`).

    If `beta_full` is provided, uses full-ride offline smoothing; otherwise runs exact
    causal backward recursion from `k_obs` (defaulting to `k_hi`), reading zero data after
    `k_obs`.
    """
    T = len(alpha)
    k_lo = max(1, int(k_lo))
    if beta_full is None:
        k_obs_eff = min(T - 1, int(k_hi if k_obs is None else k_obs))
        k_hi = min(k_obs_eff, int(k_hi))
        if k_hi < k_lo:
            return np.array([k_lo], dtype=np.int32), np.array([1.0], dtype=np.float64)
        beta_loc = local_backward_from(b, A, k_lo, k_obs_eff)
        beta_win = beta_loc[:k_hi - k_lo + 1]
    else:
        k_hi = min(T - 1, int(k_hi))
        if k_hi < k_lo:
            return np.array([k_lo], dtype=np.int32), np.array([1.0], dtype=np.float64)
        beta_win = beta_full[k_lo:k_hi + 1]

    a_prev = alpha[k_lo - 1:k_hi]      # [M, S]
    b_cur = b[k_lo:k_hi + 1]           # [M, S]
    wb = b_cur * beta_win              # [M, S]
    num = np.sum((a_prev @ A_ev) * wb, axis=1)
    den = np.sum((a_prev @ A) * wb, axis=1)
    xi = np.where(den > 0.0, num / np.maximum(den, 1e-300), 0.0)
    xi = np.maximum(xi, 0.0)
    tot = float(xi.sum())
    ticks = np.arange(k_lo, k_hi + 1, dtype=np.int32)
    if tot > 0.0:
        return ticks, xi / tot
    # Degenerate fallback: point mass at center
    p = np.zeros(len(ticks), dtype=np.float64)
    p[len(ticks) // 2] = 1.0
    return ticks, p


# ---------------------------------------------------------------------------
# Continuous piecewise-linear CDF, quantiles, PIT, and post-hoc calibration
# ---------------------------------------------------------------------------

def calibrate_pmf(
    ticks: np.ndarray,
    probs: np.ndarray,
    tau: float = 1.0,
    sigma_s: float = 0.0,
    dt: float = DT,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply power-temperature `tau` (`p ** (1/tau)`) and optional Gaussian kernel
    convolution (`sigma_s` seconds) to widen/calibrate a transition PMF while preserving
    its asymmetric shape."""
    p = np.asarray(probs, dtype=np.float64)
    t_out = np.asarray(ticks, dtype=np.int32)
    if tau != 1.0:
        # Smooth tiny floor so zero-probability tail bins stay 0 while near-zero tails scale smoothly
        nz = p > 1e-15
        if np.any(nz):
            log_p = np.full_like(p, -np.inf)
            log_p[nz] = np.log(p[nz]) / max(tau, 1e-3)
            mx = float(np.max(log_p[nz]))
            p_new = np.zeros_like(p)
            p_new[nz] = np.exp(log_p[nz] - mx)
            s = float(p_new.sum())
            if s > 0.0:
                p = p_new / s

    if sigma_s > 1e-4:
        sig_ticks = sigma_s / dt
        rad = max(1, int(math.ceil(4.0 * sig_ticks)))
        grid = np.arange(-rad, rad + 1, dtype=np.float64)
        kern = np.exp(-0.5 * (grid / sig_ticks) ** 2)
        kern /= kern.sum()
        p = np.convolve(p, kern, mode="full")
        t_out = np.arange(int(t_out[0]) - rad, int(t_out[-1]) + rad + 1, dtype=np.int32)
        s = float(p.sum())
        if s > 0.0:
            p = p / s
    return t_out, p


def pmf_cdf_at(ticks: np.ndarray, probs: np.ndarray, t_val: float, dt: float = DT) -> float:
    """Evaluate the continuous CDF `F(t_val)` where tick `k` has uniform density on
    `[(k - 0.5) * dt, (k + 0.5) * dt]`."""
    edges = (np.arange(int(ticks[0]), int(ticks[-1]) + 2, dtype=np.float64) - 0.5) * dt
    cdf = np.r_[0.0, np.cumsum(probs)]
    cdf[-1] = 1.0
    if t_val <= edges[0]:
        return 0.0
    if t_val >= edges[-1]:
        return 1.0
    return float(np.interp(t_val, edges, cdf))


def pmf_log_density_at(ticks: np.ndarray, probs: np.ndarray, t_val: float, dt: float = DT) -> float:
    """Log continuous density at `t_val` (with tiny heavy-tail floor for numerical stability in NLL)."""
    k_lo = int(ticks[0])
    idx = int(math.floor(t_val / dt + 0.5)) - k_lo
    p_bin = float(probs[idx]) / dt if (0 <= idx < len(probs)) else 0.0
    # Tiny 1e-4 outlier floor over ±5 s so a single wild outlier doesn't blow up NLL
    return math.log(max(p_bin, 1e-5))


def pmf_quantiles(ticks: np.ndarray, probs: np.ndarray, qs: np.ndarray | list[float],
                  dt: float = DT) -> np.ndarray:
    """Exact continuous quantiles from piecewise-linear CDF over `[(k - 0.5)*dt, (k + 0.5)*dt]`."""
    edges = (np.arange(int(ticks[0]), int(ticks[-1]) + 2, dtype=np.float64) - 0.5) * dt
    cdf = np.r_[0.0, np.cumsum(probs)]
    cdf[-1] = 1.0
    return np.interp(np.asarray(qs, dtype=np.float64), cdf, edges)


def fit_calibration(
    samples: list[tuple[np.ndarray, np.ndarray, float]],
) -> tuple[float, float]:
    """Fit `(tau, sigma_s)` by minimizing negative log-likelihood of `t_true` on training samples."""
    if len(samples) < 20:
        return 1.0, 0.0

    def nll(theta: np.ndarray) -> float:
        tau = float(math.exp(theta[0]))
        sig = float(math.exp(theta[1])) if theta[1] > -6.0 else 0.0
        tot = 0.0
        for ticks, probs, t_true in samples:
            tc, pc = calibrate_pmf(ticks, probs, tau=tau, sigma_s=sig)
            tot -= pmf_log_density_at(tc, pc, t_true)
        return tot / len(samples)

    # Coarse grid search first so Nelder-Mead never gets stuck in a flat region
    best_val = float("inf")
    best_th = np.array([0.0, -3.0])
    for lt in (-0.3, 0.0, 0.5, 1.0, 1.5, 2.0):
        for ls in (-6.5, -3.0, -2.0, -1.2, -0.5):
            v = nll(np.array([lt, ls]))
            if v < best_val:
                best_val = v
                best_th = np.array([lt, ls])

    res = optimize.minimize(
        nll, best_th, method="Nelder-Mead",
        options={"xatol": 0.05, "fatol": 1e-3, "maxiter": 60},
    )
    th = res.x if res.fun <= best_val else best_th
    tau = float(np.clip(math.exp(th[0]), 0.3, 25.0))
    sig = float(np.clip(math.exp(th[1]), 0.0, 1.5)) if th[1] > -6.0 else 0.0
    return tau, sig


# ---------------------------------------------------------------------------
# Per-ride extraction & 10-fold CV evaluation
# ---------------------------------------------------------------------------

@dataclass
class EventCISample:
    rid: str
    method: str   # "filt", "lag2s", "smooth"
    kind: str     # one of EVENT_NAMES
    phone: str    # "resting", "held", "handled"
    t_true: float
    t_est: float
    ticks: np.ndarray
    probs: np.ndarray


def _extract_ride_ci_samples(args: tuple[str, dict, infer1hz.Result]) -> list[EventCISample]:
    rid, p10, res1 = args
    f10 = frames10hz.load(rid, check=False)
    f1 = frames.load(rid, check=False, exclude=("tone_spec", "accel_spec"))
    lab = frame_labels(rid)
    T10 = len(f10["open_p1"])

    A = se.transition_matrix(p10)
    A_evs = masked_transitions(A)
    prior = se.initial_prior()

    # 1. Causal emissions -> filt (0s) and settled (2s)
    a_c, h_c, pg_c = se.project_accel_causal(f10, f1, res1)
    pf_c, pfc_c, ps_c, ro_c = se.context_1hz_causal(res1, T10)
    ll_c = se.log_emissions(p10, f10, a_c, h_c, pg_c, pf_c, pfc_c, ps_c, ro_c, use_offline_sway=False)
    alpha_c, b_c = se.forward_filter(ll_c, A, prior)
    gamma_2s = se.fixed_lag_smooth(alpha_c, b_c, A, SETTLE_LAG_TICKS)
    evs_filt = se.extract_events_causal(alpha_c, lag_ticks=0, dt=DT)
    evs_lag2 = se.extract_events_causal(gamma_2s, lag_ticks=SETTLE_LAG_TICKS, dt=DT)

    # 2. Offline smoothed emissions -> smooth
    a_s, h_s, pg_s = se.project_accel_smooth(f10, res1)
    pf_s, pfc_s, ps_s, ro_s = se.context_1hz_smooth(res1, T10)
    ll_s = se.log_emissions(p10, f10, a_s, h_s, pg_s, pf_s, pfc_s, ps_s, ro_s, use_offline_sway=True)
    alpha_s, b_s = se.forward_filter(ll_s, A, prior)
    beta_s = full_backward(b_s, A)
    gamma_s = alpha_s * beta_s
    gamma_s /= np.maximum(gamma_s.sum(axis=1, keepdims=True), 1e-300)
    evs_smooth = se.extract_events_causal(gamma_s, lag_ticks=0, dt=DT, offline=True)

    gt, _ = se._ground_truth_events(rid, lab)
    out: list[EventCISample] = []

    for method, evs in (("filt", evs_filt), ("lag2s", evs_lag2), ("smooth", evs_smooth)):
        by_kind: dict[str, list[se.DetectedEvent]] = {k: [] for k in se.EVENT_NAMES}
        for e in evs:
            by_kind[e.kind].append(e)

        for kind in se.EVENT_NAMES:
            gts = gt[kind]
            prs = by_kind[kind]
            pairs = []
            for gi, (tg, _) in enumerate(gts):
                for pi, ev in enumerate(prs):
                    d = abs(ev.t_est - tg)
                    if d <= se.MATCH_TOL_S:
                        pairs.append((d, gi, pi))
            pairs.sort()
            used_g, used_p = set(), set()
            A_ev = A_evs[kind]
            for _, gi, pi in pairs:
                if gi in used_g or pi in used_p:
                    continue
                used_g.add(gi)
                used_p.add(pi)
                tg, ph = gts[gi]
                ev = prs[pi]
                k_est = int(round(ev.t_est / DT))
                k_det = int(round(ev.t_detect / DT)) - 1  # bin index at detection time
                k_lo = max(1, k_est - WINDOW_HALF_TICKS)
                if method == "filt":
                    k_obs = min(T10 - 1, max(k_det, k_est))
                    k_hi = k_obs
                    ticks, probs = transition_pmf_local(alpha_c, b_c, A, A_ev, k_lo, k_hi, k_obs=k_obs)
                elif method == "lag2s":
                    k_obs = min(T10 - 1, max(k_det, k_est + SETTLE_LAG_TICKS))
                    k_hi = min(k_obs, k_est + WINDOW_HALF_TICKS)
                    ticks, probs = transition_pmf_local(alpha_c, b_c, A, A_ev, k_lo, k_hi, k_obs=k_obs)
                else:
                    k_hi = min(T10 - 1, k_est + WINDOW_HALF_TICKS)
                    ticks, probs = transition_pmf_local(alpha_s, b_s, A, A_ev, k_lo, k_hi, beta_full=beta_s)

                out.append(EventCISample(
                    rid=rid, method=method, kind=kind, phone=ph,
                    t_true=tg, t_est=ev.t_est, ticks=ticks, probs=probs,
                ))
    return out


def _score_ci_group(
    samples: list[EventCISample],
    cal_by_rid: dict[str, tuple[float, float]] | None = None,
) -> dict:
    """Compute coverage, sharpness, Spearman width-|err| correlation, and PIT stats."""
    n = len(samples)
    if n == 0:
        return {"n": 0}
    cov = {lvl: 0 for lvl in NOMINAL_LEVELS}
    w80, w90, aerrs, pits = [], [], [], []
    qs = [0.025, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.975]
    for s in samples:
        if cal_by_rid is not None:
            tau, sig = cal_by_rid[s.rid]
            tc, pc = calibrate_pmf(s.ticks, s.probs, tau=tau, sigma_s=sig)
        else:
            tc, pc = s.ticks, s.probs
        qv = pmf_quantiles(tc, pc, qs)
        q025, q05, q10, q25, q50, q75, q90, q95, q975 = qv
        t = s.t_true
        if q25 <= t <= q75: cov[0.50] += 1
        if q10 <= t <= q90: cov[0.80] += 1
        if q05 <= t <= q95: cov[0.90] += 1
        if q025 <= t <= q975: cov[0.95] += 1
        w80.append(q90 - q10)
        w90.append(q95 - q05)
        aerrs.append(abs(s.t_est - t))
        pits.append(pmf_cdf_at(tc, pc, t))

    w80_a = np.array(w80, dtype=np.float64)
    w90_a = np.array(w90, dtype=np.float64)
    ae_a = np.array(aerrs, dtype=np.float64)
    pit_a = np.array(pits, dtype=np.float64)
    rho = float(stats.spearmanr(w90_a, ae_a).statistic) if n >= 5 and np.std(w90_a) > 1e-9 else float("nan")
    q25_w, q75_w = np.percentile(w90_a, [25, 75])
    e_narrow = float(np.median(ae_a[w90_a <= q25_w])) if np.any(w90_a <= q25_w) else float("nan")
    e_wide = float(np.median(ae_a[w90_a >= q75_w])) if np.any(w90_a >= q75_w) else float("nan")
    return {
        "n": n,
        "cov": {lvl: cov[lvl] / n for lvl in NOMINAL_LEVELS},
        "w80_med": float(np.median(w80_a)),
        "w80_p90": float(np.percentile(w80_a, 90)),
        "w90_med": float(np.median(w90_a)),
        "w90_p90": float(np.percentile(w90_a, 90)),
        "rho": rho,
        "e_narrow": e_narrow,
        "e_wide": e_wide,
        "pit_lo": float(np.mean(pit_a < 0.05)),
        "pit_hi": float(np.mean(pit_a > 0.95)),
        "pit_med": float(np.median(pit_a)),
    }


def _print_ci_table(title: str, rows: list[tuple[str, str, dict, tuple[float, float] | None]]) -> None:
    print("\n" + "=" * 124)
    print(title)
    print("=" * 124)
    print(
        f"{'method':7s} {'event':12s} {'n':>4s} | "
        f"{'cov50':>6s} {'cov80':>6s} {'cov90':>6s} {'cov95':>6s} | "
        f"{'w90 med/p90':>13s} | {'rho':>5s} {'|e| Q1/Q4':>13s} | "
        f"{'PIT <5/med/>95':>16s} | {'cal (tau,sig)'}"
    )
    print("-" * 124)
    last_ev = None
    for method, ev, st, cal in rows:
        if last_ev is not None and ev != last_ev:
            print("-" * 124)
        last_ev = ev
        if st["n"] == 0:
            continue
        c = st["cov"]
        cal_s = f"({cal[0]:4.1f}, {cal[1]:.2f}s)" if cal is not None else "raw"
        rho_s = f"{st['rho']:+.2f}" if math.isfinite(st["rho"]) else "  n/a"
        print(
            f"{method:7s} {ev:12s} {st['n']:4d} | "
            f"{c[0.50]:6.1%} {c[0.80]:6.1%} {c[0.90]:6.1%} {c[0.95]:6.1%} | "
            f"{st['w90_med']:5.2f}s/{st['w90_p90']:5.2f}s | "
            f"{rho_s:>5s} {st['e_narrow']:5.2f}s/{st['e_wide']:5.2f}s | "
            f"{st['pit_lo']:4.0%}/{st['pit_med']:.2f}/{st['pit_hi']:4.0%} | {cal_s}"
        )


def main() -> None:
    import pipeline as main_pipe

    ap = argparse.ArgumentParser(description="10-fold CV calibration evaluation of 10 Hz event-time credible intervals")
    ap.add_argument("--folds", type=int, default=main_pipe.DEFAULT_FOLDS)
    ap.add_argument("--jobs", type=int, default=parallel.default_jobs())
    ap.add_argument("--recompute-1hz", action="store_true")
    args = ap.parse_args()

    ids = paths.labelled_ids()
    frames.build_all(ids, False, args.jobs)
    comb.build_steady_all(ids, False, args.jobs)
    frames10hz.build_all(ids, False, args.jobs)

    L = {rid: frame_labels(rid) for rid in ids}
    folds = main_pipe.assign_folds(ids, L, args.folds)
    res1_by_rid = se._load_or_fit_1hz(ids, folds, args.jobs, use_cache=not args.recompute_1hz)

    f10_by_rid = {rid: frames10hz.load(rid, check=False) for rid in ids}
    params_by_rid: dict[str, dict] = {}
    for test_ids in folds:
        test_set = set(test_ids)
        train_ids = [r for r in ids if r not in test_set]
        p10 = se.fit(train_ids, f10_by_rid, res1_by_rid, labels_by_rid=L)
        for rid in test_ids:
            params_by_rid[rid] = p10
    del f10_by_rid, L

    print(f"extracting event-time posteriors across {len(ids)} rides ({args.jobs} workers)...", flush=True)
    tasks = [(rid, params_by_rid[rid], res1_by_rid[rid]) for rid in ids]
    if args.jobs == 1 or len(ids) == 1:
        nested = [_extract_ride_ci_samples(t) for t in tasks]
    else:
        with parallel.pool(min(args.jobs, len(ids))) as ex:
            nested = list(ex.map(_extract_ride_ci_samples, tasks))
    all_samples = [s for sub in nested for s in sub]

    # 1. Raw HMM credible intervals
    raw_rows = []
    for ev in se.EVENT_NAMES:
        for method in ("filt", "lag2s", "smooth"):
            grp = [s for s in all_samples if s.method == method and s.kind == ev]
            raw_rows.append((method, ev, _score_ci_group(grp), None))
    _print_ci_table("RAW 10 Hz HMM event-time credible intervals (10-fold CV, 82 rides)", raw_rows)

    # 2. Out-of-fold calibrated credible intervals (tau, sigma_0 fitted on training folds per (method, event))
    print("\nfitting out-of-fold (tau, sigma_0) calibration across 10 folds...", flush=True)
    cal_rows = []
    cal_maps: dict[tuple[str, str], dict[str, tuple[float, float]]] = {}
    for ev in se.EVENT_NAMES:
        for method in ("filt", "lag2s", "smooth"):
            grp = [s for s in all_samples if s.method == method and s.kind == ev]
            cal_by_rid: dict[str, tuple[float, float]] = {}
            taus, sigs = [], []
            for test_ids in folds:
                tset = set(test_ids)
                tr_s = [(s.ticks, s.probs, s.t_true) for s in grp if s.rid not in tset]
                tau, sig = fit_calibration(tr_s)
                taus.append(tau); sigs.append(sig)
                for r in test_ids:
                    cal_by_rid[r] = (tau, sig)
            cal_maps[(method, ev)] = cal_by_rid
            cal_rows.append((method, ev, _score_ci_group(grp, cal_by_rid), (float(np.median(taus)), float(np.median(sigs)))))
    _print_ci_table("OUT-OF-FOLD CALIBRATED 10 Hz event-time credible intervals (tau, sigma_0 fitted per CV fold)", cal_rows)

    # 3. Phone-state breakdown for wheel_stop & wheel_start (settled lag2s & smooth, calibrated)
    print("\nPhone-state breakdown (calibrated, lag2s & smooth) — wheel_stop / wheel_start:")
    for ev in ("wheel_stop", "wheel_start"):
        for method in ("lag2s", "smooth"):
            parts = []
            for ph in phone_state.STATES:
                grp = [s for s in all_samples if s.method == method and s.kind == ev and s.phone == ph]
                if not grp:
                    continue
                st = _score_ci_group(grp, cal_maps[(method, ev)])
                parts.append(
                    f"{ph} (n={st['n']:3d}): cov90={st['cov'][0.90]:5.1%} "
                    f"w90={st['w90_med']:.2f}s (p90 {st['w90_p90']:.2f}s) rho={st['rho']:+.2f}"
                )
            print(f"  {ev:11s} {method:6s} | " + " ; ".join(parts))


if __name__ == "__main__":
    main()
