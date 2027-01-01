"""Unit tests for 10 Hz event-time credible interval extraction and calibration."""

import itertools

import numpy as np

from model import stop_ci as ci, stop_events as se


def test_transition_pmf_matches_exact_brute_force_enumeration():
    """Verify `transition_pmf_local` matches exact path enumeration over all S^T state
    sequences for both full-ride (`beta_full`) and causal prefix (`k_obs`)."""
    rng = np.random.default_rng(99)
    T, S = 7, 3
    A = rng.random((S, S))
    A /= A.sum(axis=1, keepdims=True)
    prior = rng.random(S)
    prior /= prior.sum()
    log_b = rng.normal(scale=0.8, size=(T, S))
    b_raw = np.exp(log_b)

    # Event: transition from state 0 -> {1, 2}
    before = np.array([True, False, False])
    after = ~before
    A_ev = A * (before[:, None] & after[None, :])

    alpha, b = se.forward_filter(log_b, A, prior)
    beta_full = ci.full_backward(b, A)

    # Exact brute-force joint path weights over T_end steps
    for k_obs, use_full in ((T - 1, True), (4, False)):
        n_steps = k_obs + 1
        xi_exact = np.zeros(n_steps, dtype=np.float64)
        z_tot = 0.0
        for path in itertools.product(range(S), repeat=n_steps):
            w = prior[path[0]] * b_raw[0, path[0]]
            for t in range(1, n_steps):
                w *= A[path[t - 1], path[t]] * b_raw[t, path[t]]
            z_tot += w
            for t in range(1, n_steps):
                if before[path[t - 1]] and after[path[t]]:
                    xi_exact[t] += w
        xi_exact /= z_tot
        want = xi_exact[1:] / xi_exact[1:].sum()

        ticks, got = ci.transition_pmf_local(
            alpha, b, A, A_ev, 1, k_obs,
            beta_full=beta_full if use_full else None,
            k_obs=None if use_full else k_obs,
        )
        assert np.array_equal(ticks, np.arange(1, k_obs + 1))
        assert np.allclose(got, want, atol=1e-11)


def test_causal_transition_pmf_ignores_future():
    """Mutating observations strictly after `k_obs` must not change `transition_pmf_local`."""
    rng = np.random.default_rng(7)
    T, S = 30, 5
    A = rng.random((S, S))
    A /= A.sum(axis=1, keepdims=True)
    prior = rng.random(S); prior /= prior.sum()
    log_b = rng.normal(size=(T, S))
    A_ev = A * (np.array([True, True, False, False, False])[:, None]
                & np.array([False, False, True, True, True])[None, :])

    alpha1, b1 = se.forward_filter(log_b, A, prior)
    k_obs = 15
    t1, p1 = ci.transition_pmf_local(alpha1, b1, A, A_ev, 5, k_obs, k_obs=k_obs)

    log_b2 = log_b.copy()
    log_b2[k_obs + 1:] = rng.normal(scale=10.0, size=(T - k_obs - 1, S))
    alpha2, b2 = se.forward_filter(log_b2, A, prior)
    t2, p2 = ci.transition_pmf_local(alpha2, b2, A, A_ev, 5, k_obs, k_obs=k_obs)

    assert np.array_equal(t1, t2)
    assert np.allclose(p1, p2, atol=1e-12)


def test_cdf_quantiles_inverse_and_calibration_widens():
    ticks = np.arange(100, 120, dtype=np.int32)
    probs = np.exp(-0.5 * ((ticks - 108.0) / 1.5) ** 2)
    probs /= probs.sum()

    qs = np.array([0.05, 0.25, 0.50, 0.75, 0.95])
    vals = ci.pmf_quantiles(ticks, probs, qs)
    back = np.array([ci.pmf_cdf_at(ticks, probs, float(v)) for v in vals])
    assert np.allclose(back, qs, atol=1e-10)

    w_raw = vals[-1] - vals[0]
    t_cal, p_cal = ci.calibrate_pmf(ticks, probs, tau=2.5, sigma_s=0.15)
    assert abs(float(p_cal.sum()) - 1.0) < 1e-12
    vals_cal = ci.pmf_quantiles(t_cal, p_cal, qs)
    assert (vals_cal[-1] - vals_cal[0]) > w_raw
