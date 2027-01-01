"""Unit tests for the 10 Hz stop-event filter, fixed-lag smoother, and full-ride smoother."""

import numpy as np

from features import frames, frames10hz
from labels.frames import CLOSE_CHIME, MOVING, OPEN, OPEN_CHIME, POST, PRE
from model import along, hmm, infer as infer1hz, states as states1hz, stop_events


def _synthetic_params() -> dict:
    """Clean synthetic 10 Hz parameter dict for deterministic unit tests."""
    op_shape = (len(stop_events.OPEN_P1_EDGES) + 1, len(stop_events.OPEN_P2_EDGES) + 1)
    open_llr = np.full(op_shape, -4.0)
    open_llr[3:, 2:] = 5.0

    cl_shape = (len(stop_events.CLOSE_P1_EDGES) + 1, len(stop_events.CLOSE_P2_EDGES) + 1,
                len(stop_events.CLOSE_FUND_EDGES) + 1)
    cl = np.full(cl_shape, -4.0)
    cl[2:, 1:, 1:] = 4.5

    accel = {
        "cruise": {"mu": 0.0, "sd": 0.45},
        "slow": {"mu": 0.0, "sd": 0.35},
        "brake": {"mu": -0.65, "sd": 0.25},
        "brake_end": {"mu": -0.15, "sd": 0.18},
        "launch0": {"mu": 0.14, "sd": 0.10},
        "launch1": {"mu": 0.45, "sd": 0.18},
        "accel": {"mu": 0.75, "sd": 0.25},
        "recoil": {"mu": 0.08, "sd": 0.15},
        "stopped": {"mu": 0.0, "sd": 0.06},
    }
    da = {
        "cruise": {"mu": 0.0, "sd": 0.30},
        "slow": {"mu": 0.0, "sd": 0.25},
        "brake": {"mu": 0.0, "sd": 0.25},
        "brake_end": {"mu": 0.25, "sd": 0.20},
        "launch0": {"mu": 0.12, "sd": 0.12},
        "launch1": {"mu": 0.30, "sd": 0.20},
        "accel": {"mu": 0.05, "sd": 0.25},
        "recoil": {"mu": 0.55, "sd": 0.25},
        "stopped": {"mu": 0.0, "sd": 0.08},
    }
    hmag = {g: {"mu": abs(v["mu"]), "sd": max(v["sd"], 0.08)} for g, v in accel.items()}
    lvl = {g: {"mu": 0.0, "sd": 5.0} for g in stop_events.LEVEL_GROUPS}
    return {
        "dur": {
            "pre_s": 2.0, "brake_end_s": 0.20, "recoil_s": 0.25, "open_chime_s": 6.0,
            "close1_s": 5.0, "close_gap_s": 0.70, "close2_s": 2.7,
            "post_p10_s": 4.4, "launch0_s": 0.30, "launch1_s": 0.60,
        },
        "open_llr": open_llr.tolist(),
        "close_llr": cl.tolist(),
        "accel": accel,
        "da": da,
        "hmag": hmag,
        "vib": lvl,
        "sway_rest": lvl,
        "sway_held": lvl,
        "rumble": lvl,
    }


def _make_synthetic_ride(T: int, a_along: np.ndarray, v_1hz: np.ndarray,
                         open_spans: list[tuple[float, float]] = (),
                         close_spans: list[tuple[float, float]] = ()):
    """Build synthetic `(f10, f1, res1)` matching a scripted along-track accel and chimes."""
    T10 = T * 10
    t10 = (np.arange(T10) + 0.5) * 0.1
    open_p1 = np.full(T10, 8.0, np.float32)
    open_p2 = np.full(T10, 5.0, np.float32)
    for a, b in open_spans:
        m = (t10 >= a) & (t10 < b)
        open_p1[m] = 30.0
        open_p2[m] = 24.0
    close_p1 = np.full(T10, 8.0, np.float32)
    close_p2 = np.full(T10, 5.0, np.float32)
    close_fund = np.full(T10, 5.0, np.float32)
    for a, b in close_spans:
        m = (t10 >= a) & (t10 < b)
        close_p1[m] = 30.0
        close_p2[m] = 22.0
        close_fund[m] = 18.0
        # Insert realistic 0.5 s gap at +5.0..+5.5 s
        if b - a > 6.5:
            mg = (t10 >= a + 5.0) & (t10 < a + 5.5)
            close_p1[mg] = 9.0
            close_p2[mg] = 6.0
            close_fund[mg] = 5.0

    # Gyro frame: gravity along -z, train travels along +x -> acc_x = -a_along / G
    acc_fr = np.zeros((T10, 3), np.float32)
    acc_fr[:, 2] = -1.0
    acc_fr[:, 0] = -a_along / along.G
    f10 = {
        "open_p1": open_p1, "open_p2": open_p2, "open_frac": (open_p2 > 12).astype(np.float32),
        "close_p1": close_p1, "close_p2": close_p2, "close_fund": close_fund,
        "close_frac": (close_p2 > 12).astype(np.float32),
        "rumble_db": np.zeros(T10, np.float32),
        "acc_live": acc_fr.copy(), "acc_frame": acc_fr.copy(),
        "vib_db": np.zeros(T10, np.float32),
        "sway_db_live": np.zeros(T10, np.float32),
        "sway_db_frame": np.zeros(T10, np.float32),
        "gyro_rms": np.full(T10, -2.2, np.float32),  # resting
    }
    f1 = {"live_ok": np.ones(T, bool)}

    # Build 1 Hz posteriors concentrated at v_1hz
    N = states1hz.N
    post1 = np.zeros((T, N), np.float64)
    for t in range(T):
        if v_1hz[t] < 0.25:
            post1[t, 0] = 1.0
        else:
            j = int(np.clip(round(v_1hz[t] / states1hz.DV) - 1, 0, states1hz.N_V - 1))
            post1[t, states1hz.moving(states1hz.COASTING, j)] = 1.0
    g_fr = np.tile([[0.0, 0.0, -1.0]], (T, 1))
    u_fr = np.tile([[1.0, 0.0, 0.0]], (T, 1))
    res1 = infer1hz.Result(
        v=v_1hz, v_sd=np.full(T, 0.5), v_filt=v_1hz,
        mode_p=states1hz.mode_probs(post1), path_mode=np.where(v_1hz < 0.25, PRE, MOVING),
        path_v=v_1hz, path_regime=np.zeros(T, int), phone=np.zeros(T, int), loglik=0.0,
        gamma=post1, alpha=post1, alpha_now=post1,
        along=along.Along(a=np.zeros(T), sd=np.full(T, 0.05), used=np.ones(T, bool),
                          u_frame=u_fr, g_frame=g_fr, b_res=np.zeros(T)),
        live=along.LiveTrace(factor=np.ones((T, 1)), u=np.zeros((T, 2)), known=np.ones(T, bool),
                             y=np.zeros((T, 2)), u_frame=u_fr, g_frame=g_fr, p_g=np.full(T, 0.04 ** 2)),
        rumble_offset=0.0, rumble_offset_live=np.zeros(T),
    )
    return f10, f1, res1


def test_fixed_lag_smooth_matches_exact_prefix_forward_backward():
    rng = np.random.default_rng(42)
    T, S = 35, 8
    A = rng.random((S, S))
    A /= A.sum(axis=1, keepdims=True)
    prior = rng.random(S)
    prior /= prior.sum()
    log_b = rng.normal(scale=1.5, size=(T, S))

    alpha, b = stop_events.forward_filter(log_b, A, prior)
    for lag in (0, 1, 5, 12):
        gl = stop_events.fixed_lag_smooth(alpha, b, A, lag)
        for k in range(T):
            end = min(k + lag, T - 1)
            want_gamma, _, _ = hmm.forward_backward(log_b[:end + 1], lambda _: A, prior)
            assert np.allclose(gl[k], want_gamma[k], atol=1e-10)


def test_full_smooth_and_viterbi_match_hmm_module():
    rng = np.random.default_rng(7)
    T, S = 40, stop_events.N_STATES
    p = _synthetic_params()
    A = stop_events.transition_matrix(p)
    assert np.allclose(A.sum(axis=1), 1.0)
    prior = stop_events.initial_prior()
    log_b = rng.normal(scale=1.0, size=(T, S))

    g1, path1 = stop_events.full_smooth_and_viterbi(log_b, A, prior)
    g2, _, _ = hmm.forward_backward(log_b, lambda _: A, prior)
    path2 = hmm.viterbi(log_b, lambda _: A, prior)
    assert np.allclose(g1, g2, atol=1e-10)
    assert np.array_equal(path1, path2)


def test_causal_filter_and_fixed_lag_ignore_future():
    """Mutating all 10 Hz features and 1 Hz results strictly after time k_cut + lag must not
    change alpha[<= k_cut] or gamma_lag[<= k_cut]."""
    p = _synthetic_params()
    T = 40
    T10 = T * 10
    rng = np.random.default_rng(1)
    a = np.zeros(T10)
    v1 = np.full(T, 10.0)
    f10, f1, res1 = _make_synthetic_ride(T, a, v1, open_spans=[(15.0, 21.0)], close_spans=[(25.0, 33.3)])
    r_orig = stop_events.infer(p, f10, f1, res1, lags_s=(1.0,))

    k_cut = 180  # 18.0 s
    # Mutate strictly after k_cut (for 0-lag) -> k > k_cut, and 1 Hz seconds >= (k_cut // 10)
    f10_m = {k: v.copy() for k, v in f10.items()}
    for k in f10_m:
        f10_m[k][k_cut + 1:] = rng.normal(scale=20.0, size=f10_m[k][k_cut + 1:].shape)
    t_mut = k_cut // 10  # second 18 is NOT used by tick <= 180 (uses t_prev <= 17)!
    res1_m = infer1hz.Result(
        v=res1.v.copy(), v_sd=res1.v_sd.copy(), v_filt=res1.v_filt.copy(),
        mode_p=res1.mode_p.copy(), path_mode=res1.path_mode.copy(), path_v=res1.path_v.copy(),
        path_regime=res1.path_regime.copy(), phone=res1.phone.copy(), loglik=0.0,
        gamma=res1.gamma.copy(), alpha=res1.alpha.copy(), alpha_now=res1.alpha_now.copy(),
        along=res1.along,
        live=along.LiveTrace(
            factor=res1.live.factor.copy(), u=res1.live.u.copy(), known=res1.live.known.copy(),
            y=res1.live.y.copy(), u_frame=res1.live.u_frame.copy(),
            g_frame=res1.live.g_frame.copy(), p_g=res1.live.p_g.copy(),
        ),
        rumble_offset=0.0, rumble_offset_live=res1.rumble_offset_live.copy(),
    )
    res1_m.alpha_now[t_mut:] = 1.0 / states1hz.N
    res1_m.live.g_frame[t_mut:] = 99.0
    res1_m.live.u_frame[t_mut:] = -res1_m.live.u_frame[t_mut:]
    r_mut = stop_events.infer(p, f10_m, f1, res1_m, lags_s=(1.0,))

    assert np.allclose(r_orig.alpha[:k_cut + 1], r_mut.alpha[:k_cut + 1], atol=1e-12)
    # Fixed-lag L=10 (1.0 s) at k <= k_cut - 10 depends only on ticks <= k_cut!
    assert np.allclose(r_orig.gamma_lag[10][:k_cut - 9], r_mut.gamma_lag[10][:k_cut - 9], atol=1e-12)


def test_recovers_all_six_events_and_ignores_mid_leg_coast():
    """Scripted ride: coast at 25 m/s (a=0, must not false-stop), brake into stop at 20.0 s,
    open chime 22.0-28.0 s, close chime 42.0-50.3 s (with 0.5 s gap), depart at 55.5 s."""
    p = _synthetic_params()
    T = 75
    T10 = T * 10
    t10 = (np.arange(T10) + 0.5) * 0.1
    a = np.zeros(T10)
    a[(t10 >= 12.0) & (t10 < 19.9)] = -0.7
    a[(t10 >= 20.0) & (t10 < 20.2)] = +0.10  # brake-release recoil
    a[(t10 >= 55.5) & (t10 < 55.8)] = +0.15  # launch0
    a[(t10 >= 55.8) & (t10 < 56.4)] = +0.45  # launch1
    a[(t10 >= 56.4) & (t10 < 66.0)] = +0.80  # accel

    v1 = np.zeros(T)
    v1[:12] = 25.0
    v1[12:20] = np.linspace(20.0, 0.7, 8)
    v1[56:66] = np.linspace(0.5, 8.0, 10)
    v1[66:] = 15.0

    f10, f1, res1 = _make_synthetic_ride(T, a, v1, open_spans=[(22.0, 28.0)], close_spans=[(42.0, 50.3)])
    res = stop_events.infer(p, f10, f1, res1, lags_s=(1.0, 2.0))

    expected = {
        "wheel_stop": 20.0, "open_start": 22.0, "open_end": 28.0,
        "close_start": 42.0, "close_end": 50.3, "wheel_start": 55.5,
    }
    for mode in ("smooth", "lag2s", "filt"):
        by_k = {}
        for ev in res.events[mode]:
            if ev.t_est >= 2.0:  # ignore t=0..1 s before first 1 Hz frame completes
                by_k.setdefault(ev.kind, []).append(ev)
        for kind, t_true in expected.items():
            assert len(by_k.get(kind, [])) == 1, f"{mode} {kind}: got {by_k.get(kind)}"
            tol = 0.25 if mode == "smooth" else (0.35 if mode == "lag2s" else 0.75)
            assert abs(by_k[kind][0].t_est - t_true) <= tol, (mode, kind, by_k[kind][0].t_est, t_true)


def test_handles_door_reopening_and_closed_door_hold():
    """Verify state machine supports door reopening (CLOSE -> OPEN_CHIME) and closed-door hold."""
    p = _synthetic_params()
    T = 95
    T10 = T * 10
    t10 = (np.arange(T10) + 0.5) * 0.1
    a = np.zeros(T10)
    # 1. Closed-door signal hold from 15.0 to 28.0 s (no chimes!)
    a[(t10 >= 10.0) & (t10 < 14.9)] = -0.65
    a[(t10 >= 15.0) & (t10 < 15.2)] = +0.10
    a[(t10 >= 28.0) & (t10 < 28.3)] = +0.15
    a[(t10 >= 28.3) & (t10 < 29.0)] = +0.45
    a[(t10 >= 29.0) & (t10 < 36.0)] = +0.75
    # 2. Station stop at 45.0 s with door reopening (open 47-53, close 60-68.3, reopen 70-76, close 80-88.3)
    a[(t10 >= 40.0) & (t10 < 44.9)] = -0.65
    a[(t10 >= 45.0) & (t10 < 45.2)] = +0.10

    v1 = np.zeros(T)
    v1[:10] = 12.0
    v1[10:15] = np.linspace(4.0, 0.5, 5)
    v1[29:40] = 6.0
    v1[40:45] = np.linspace(4.0, 0.5, 5)

    f10, f1, res1 = _make_synthetic_ride(
        T, a, v1,
        open_spans=[(47.0, 53.0), (70.0, 76.0)],
        close_spans=[(60.0, 68.3), (80.0, 88.3)],
    )
    res = stop_events.infer(p, f10, f1, res1, lags_s=(2.0,))
    sm = res.events["smooth"]
    ws = [e.t_est for e in sm if e.kind == "wheel_stop"]
    wd = [e.t_est for e in sm if e.kind == "wheel_start"]
    os = [e.t_est for e in sm if e.kind == "open_start"]
    cs = [e.t_est for e in sm if e.kind == "close_start"]
    assert len(ws) == 2 and abs(ws[0] - 15.0) <= 0.3 and abs(ws[1] - 45.0) <= 0.3
    assert len(wd) == 1 and abs(wd[0] - 28.0) <= 0.3
    assert len(os) == 2 and abs(os[0] - 47.0) <= 0.3 and abs(os[1] - 70.0) <= 0.3
    assert len(cs) == 2 and abs(cs[0] - 60.0) <= 0.3 and abs(cs[1] - 80.0) <= 0.3


def test_frames10hz_features_are_strictly_causal():
    """Mutating audio or IMU samples strictly after t_cut must not change 10 Hz bins < t_cut."""
    rng = np.random.default_rng(123)
    T = 4
    T10 = T * 10
    n_aud = T * frames10hz.FS
    x = rng.normal(scale=0.05, size=n_aud).astype(np.float32)
    t_aud = np.arange(n_aud) / frames10hz.FS
    x += (0.2 * np.sin(2 * np.pi * 2200.0 * t_aud)).astype(np.float32)

    k_cut = 20  # 2.0 s
    x_mut = x.copy()
    x_mut[k_cut * frames10hz.SAMPLES_AUD:] = rng.normal(scale=1.0, size=n_aud - k_cut * frames10hz.SAMPLES_AUD).astype(np.float32)

    a1 = frames10hz._extract_audio_10hz(x, T10)
    a2 = frames10hz._extract_audio_10hz(x_mut, T10)
    for key in a1:
        assert np.allclose(a1[key][:k_cut], a2[key][:k_cut], atol=1e-6), f"audio {key} leaked future!"

    n_imu = T * frames10hz.IMU_FS
    g = rng.normal(scale=0.1, size=(n_imu, 3))
    a_fr = rng.normal(scale=0.05, size=(n_imu, 3))
    a_fr[:, 2] -= 1.0
    g_mut = g.copy()
    a_mut = a_fr.copy()
    g_mut[k_cut * frames10hz.SAMPLES_IMU:] = 5.0
    a_mut[k_cut * frames10hz.SAMPLES_IMU:] = 5.0

    assert np.allclose(frames10hz._gyro_ac_rms_10hz(g, T10)[:k_cut],
                       frames10hz._gyro_ac_rms_10hz(g_mut, T10)[:k_cut], atol=1e-6)
    assert np.allclose(frames10hz._sway_db_10hz(a_fr, T10)[:k_cut],
                       frames10hz._sway_db_10hz(a_mut, T10)[:k_cut], atol=1e-6)
    assert np.allclose(frames10hz._band_db_10hz(a_fr[:, 0], frames10hz.IMU_FS, frames.VIB_BAND, T10)[:k_cut],
                       frames10hz._band_db_10hz(a_mut[:, 0], frames10hz.IMU_FS, frames.VIB_BAND, T10)[:k_cut], atol=1e-6)


def test_smooth_cruise_no_false_open_chime_but_real_chime_breaks_through():
    """Smooth 23 m/s cruise on a held phone with mild chime-band noise must not trigger
    false open_start/wheel_stop in filt or short lags, while a real chime still breaks
    through even if 1 Hz speed is stuck high."""
    p = _synthetic_params()
    # Realistic borderline background bins (open_p1 in [16,20), open_p2 in [9.5,12))
    op_tbl = np.asarray(p["open_llr"], dtype=np.float64)
    op_tbl[2, 1] = -1.0
    op_tbl[3, 2] = +0.5
    p["open_llr"] = op_tbl.tolist()

    T = 40
    T10 = T * 10
    a = np.zeros(T10)
    v1 = np.full(T, 23.0)
    # 1. Pure smooth cruise with held phone and intermittent mildly positive chime noise
    f10, f1, res1 = _make_synthetic_ride(T, a, v1)
    f10["gyro_rms"][:] = -1.35  # held phone (disables vib_db)
    f10["open_p1"][:] = 14.0
    f10["open_p2"][:] = 8.5
    f10["open_p1"][100:250:2] = 17.5
    f10["open_p2"][100:250:2] = 10.5
    res = stop_events.infer(p, f10, f1, res1, lags_s=(1.0, 2.0, 3.0))
    for mode in ("filt", "lag1s", "lag2s", "lag3s", "smooth"):
        evs = [e for e in res.events[mode] if e.t_est >= 2.0]
        assert evs == [], f"{mode} emitted false cruise events: {evs}"

    # 2. Genuine open chime (20..26 s) must still break through even when 1 Hz v_filt = 25 m/s
    f10_real, f1_real, res1_real = _make_synthetic_ride(T, a, np.full(T, 25.0), open_spans=[(20.0, 26.0)])
    f10_real["gyro_rms"][:] = -1.35
    res_real = stop_events.infer(p, f10_real, f1_real, res1_real, lags_s=(1.0,))
    for mode in ("filt", "lag1s"):
        os_evs = [e for e in res_real.events[mode] if e.kind == "open_start" and 18.0 <= e.t_est <= 23.0]
        assert len(os_evs) == 1, f"{mode} missed real chime at high v_filt: {res_real.events[mode]}"


def test_fit_hist_llr_empty_bins_are_neutral():
    """Unobserved bins in imbalanced in/out histograms must yield LLR == 0.0, never +log(N_out/N_in)."""
    in_b = [np.zeros(100, dtype=int), np.zeros(100, dtype=int)]
    out_b = [np.ones(3000, dtype=int), np.ones(3000, dtype=int)]
    llr = stop_events._fit_hist_llr(in_b, out_b, (3, 3), pseudo_in=0.5)
    assert abs(float(llr[2, 2])) < 1e-12
    assert llr[0, 0] > 2.0 and llr[1, 1] < -2.0

