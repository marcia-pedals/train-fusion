"""Unit tests for the real-time stop / hold timeline widget tracker and evaluator."""

import numpy as np

from labels.frames import CLOSE_CHIME, MOVING, OPEN, OPEN_CHIME, POST, PRE
from model import stop_events as se, stop_timeline as st


def test_rolling_smoother_matches_vectorized_rolling_mode_probs():
    """Streaming `RollingSmoother` (on-device algorithm) must match vectorized
    `rolling_mode_probs` to machine precision at every tick."""
    rng = np.random.default_rng(123)
    T = 45
    S = se.N_STATES
    A = rng.random((S, S))
    A /= A.sum(axis=1, keepdims=True)
    prior = rng.random(S)
    prior /= prior.sum()
    log_b = rng.normal(scale=1.2, size=(T, S))

    alpha, b = se.forward_filter(log_b, A, prior)
    L = 8
    mp_lag = st.rolling_mode_probs(alpha, b, A, lag_ticks=L)

    rs = st.RollingSmoother(A, prior, lag_ticks=L)
    for now in range(T):
        k_start, tail_mp = rs.step(log_b[now])
        assert k_start == max(0, now - L)
        for i, j in enumerate(range(k_start, now + 1)):
            d = now - j
            assert np.allclose(tail_mp[i], mp_lag[d, j], atol=1e-11)


def _mp_from_modes(modes: np.ndarray, L: int = 20) -> np.ndarray:
    """Create deterministic one-hot `mp_lag [L+1, T10, 6]` from an integer mode sequence."""
    T10 = len(modes)
    mp = np.zeros((T10, 6), dtype=np.float64)
    mp[np.arange(T10), modes] = 1.0
    return np.broadcast_to(mp[None, :, :], (L + 1, T10, 6)).copy()


def test_hold_confirm_filters_short_blip_but_keeps_real_hold():
    """A 1.2 s chimeless blip is discarded in PENDING; a 4.0 s chimeless hold becomes
    ACTIVE at +2.0 s with its start tick back-dated to the wheel_stop time."""
    T10 = 300  # 30 s
    modes = np.full(T10, MOVING, dtype=np.int8)
    modes[50:62] = PRE     # 5.0..6.2 s (1.2 s blip -> must be discarded!)
    modes[150:190] = PRE   # 15.0..19.0 s (4.0 s real hold -> must be kept!)

    mp_lag = _mp_from_modes(modes, L=20)
    v1 = np.full(30, 8.0)
    v1[5:7] = 0.0
    v1[15:20] = 0.0

    insts = st.simulate_timeline(mp_lag, v1, lag_ticks=20, hold_confirm_s=2.0)
    assert len(insts) == 1
    h = insts[0]
    assert not h.has_chime
    assert h.t_start_settled is not None and abs(h.t_start_settled - 15.0) <= 0.15
    assert h.t_end_settled is not None and abs(h.t_end_settled - 19.0) <= 0.15
    assert h.t_visible >= 17.0  # waited HOLD_CONFIRM_S = 2.0 s


def test_chime_opens_without_wheel_stop_and_high_speed_fallback_closes():
    """If wheel_stop is missed (e.g. boarding) open_start still creates an ACTIVE widget;
    if wheel_start is missed, high-speed v_filt fallback force-closes it."""
    T10 = 300  # 30 s
    modes = np.full(T10, OPEN, dtype=np.int8)  # already stopped at t=0 (no wheel_stop!)
    modes[20:80] = OPEN_CHIME
    modes[80:140] = OPEN
    modes[140:220] = CLOSE_CHIME
    modes[220:] = POST  # wheel_start never emitted!

    mp_lag = _mp_from_modes(modes, L=20)
    v1 = np.zeros(30)
    v1[24:] = 8.0  # train accelerates to 8 m/s at t=24 s -> force-closes after 2 s

    insts = st.simulate_timeline(mp_lag, v1, lag_ticks=20)
    assert len(insts) == 1
    s = insts[0]
    assert s.has_chime
    assert s.start_source == "open_start"
    assert s.t_start_filt is not None and abs(s.t_start_filt - 2.0) <= 0.15
    assert s.t_start_settled is not None and abs(s.t_start_settled - 2.0) <= 0.15
    assert s.end_source == "v_fallback"
    assert s.t_end_settled is not None and 26.5 <= s.t_end_settled <= 29.0


def test_high_speed_fallback_does_not_split_boarding_while_v_filt_decays():
    """On boarding (Stop #0), 1 Hz v_filt can stay > 20 m/s for several seconds while
    open_chime pulls it down to 0; v_fallback must NOT prematurely split the stop."""
    T10 = 300
    modes = np.full(T10, MOVING, dtype=np.int8)
    modes[20:80] = OPEN_CHIME
    modes[80:140] = OPEN
    modes[140:200] = CLOSE_CHIME
    modes[200:240] = POST

    mp_lag = _mp_from_modes(modes, L=20)
    v1 = np.zeros(30)
    v1[:6] = 30.0   # 1 Hz v_filt still decaying for 4 s after open_start at t=2 s!
    v1[24:] = 10.0  # normal departure at t=24 s

    insts = st.simulate_timeline(mp_lag, v1, lag_ticks=20)
    assert len(insts) == 1
    assert insts[0].end_source == "wheel_start"
    assert insts[0].t_end_settled is not None and abs(insts[0].t_end_settled - 24.0) <= 0.15


def test_spurious_wheel_start_merges_within_distance_but_separate_stop_splits():
    """A false wheel_start with < 100 m movement followed by a chime or re-stop merges
    into the same widget; a stop after moving > 100 m creates a second widget."""
    T10 = 800  # 80 s
    modes = np.full(T10, MOVING, dtype=np.int8)
    # Stop 1: 5..12s, spurious wheel_start 12..37s (25 s with v=0 m/s -> 0 m), resumes 37..45s
    modes[50:80] = PRE
    modes[80:120] = OPEN_CHIME
    modes[120:370] = MOVING  # spurious departure > 20 s at 0 m/s -> still merges!
    modes[370:430] = CLOSE_CHIME
    modes[430:450] = POST
    # Move 45..65s at 10 m/s = 200 m (> 100 m merge radius!)
    # Stop 2: 65..75s
    modes[650:670] = PRE
    modes[670:730] = OPEN_CHIME
    modes[730:750] = POST

    mp_lag = _mp_from_modes(modes, L=20)
    v1 = np.full(80, 10.0)
    v1[5:45] = 0.0
    v1[65:75] = 0.0

    insts = st.simulate_timeline(mp_lag, v1, lag_ticks=20)
    assert len(insts) == 2
    assert insts[0].n_merges == 1
    assert abs(insts[0].t_start_settled - 5.0) <= 0.15
    assert abs(insts[0].t_end_settled - 45.0) <= 0.15
    assert abs(insts[1].t_start_settled - 65.0) <= 0.15
    assert abs(insts[1].t_end_settled - 75.0) <= 0.15


def test_rolling_smoother_retroactively_updates_start_from_filt_to_settled():
    """Verify `t_start_filt` captures the initial 0-lag estimate while `t_start_settled`
    captures the shifted 2 s settled estimate without creating duplicate instances."""
    T10 = 300
    # At lag 0, transition occurs at tick 105 (10.5 s); at lag >= 10, it settles to tick 100 (10.0 s)
    mp_lag = np.zeros((21, T10, 6), dtype=np.float64)
    for d in range(21):
        k_sw = 100 if d >= 10 else 105
        m = np.full(T10, MOVING, dtype=np.int8)
        m[k_sw:180] = PRE
        m[120:160] = OPEN_CHIME
        mp_lag[d, np.arange(T10), m] = 1.0

    v1 = np.full(30, 8.0)
    v1[10:18] = 0.0

    insts = st.simulate_timeline(mp_lag, v1, lag_ticks=20)
    assert len(insts) == 1
    s = insts[0]
    assert s.t_start_filt is not None and abs(s.t_start_filt - 10.5) <= 0.15
    assert s.t_start_settled is not None and abs(s.t_start_settled - 10.0) <= 0.15
    assert s.t_end_settled is not None and abs(s.t_end_settled - 18.0) <= 0.15
