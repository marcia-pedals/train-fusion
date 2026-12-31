"""The inference code against brute force, and the learned pieces on synthetic data.

    python -m pytest -q tests        (from phone-sensor-fusion/)
"""

import itertools

import numpy as np

from features import comb
from labels.frames import OPEN_CHIME
from model import emissions, hmm, states


def _brute(log_b, A, prior):
    T, N = log_b.shape
    post = np.zeros((T, N))
    best, best_p, total = None, -1.0, 0.0
    for path in itertools.product(range(N), repeat=T):
        p = prior[path[0]] * np.exp(log_b[0, path[0]])
        for t in range(1, T):
            p *= A[path[t - 1], path[t]] * np.exp(log_b[t, path[t]])
        total += p
        for t, s in enumerate(path):
            post[t, s] += p
        if p > best_p:
            best, best_p = path, p
    return post / total, np.log(total), np.array(best)


def test_forward_backward_and_viterbi_match_brute_force():
    rng = np.random.default_rng(0)
    T, N = 6, 3
    A = rng.random((N, N)); A /= A.sum(axis=1, keepdims=True)
    prior = rng.random(N); prior /= prior.sum()
    log_b = rng.normal(size=(T, N))
    gamma, alpha, loglik = hmm.forward_backward(log_b, lambda t: A, prior)
    post, ll, best = _brute(log_b, A, prior)
    assert np.allclose(gamma, post)
    assert np.isclose(loglik, ll)
    assert np.allclose(alpha[-1], post[-1])  # filtered = smoothed at the last frame
    assert (hmm.viterbi(log_b, lambda t: A, prior) == best).all()


def test_sparse_matrices_give_the_same_answers():
    from scipy import sparse
    rng = np.random.default_rng(3)
    T, N = 7, 5
    A = rng.random((N, N)) * (rng.random((N, N)) < 0.5)
    A[np.arange(N), np.arange(N)] += 0.1  # every state reachable
    A[:, 2] = 0.0
    A[0, 2] = 0.3  # a column with a single predecessor
    A /= A.sum(axis=1, keepdims=True)
    prior = rng.random(N); prior /= prior.sum()
    log_b = rng.normal(size=(T, N))
    S = sparse.csc_array(A)
    dense, sp = hmm.messages(log_b, lambda t: A, prior), hmm.messages(log_b, lambda t: S, prior)
    assert np.allclose(dense.gamma, sp.gamma) and np.allclose(dense.alpha, sp.alpha) and np.isclose(dense.loglik, sp.loglik)
    assert (hmm.viterbi(log_b, lambda t: A, prior) == hmm.viterbi(log_b, lambda t: S, prior)).all()
    assert (hmm.viterbi(log_b, lambda t: A, prior) == _brute(log_b, A, prior)[2]).all()
    assert np.allclose(hmm.smooth_upto(dense, log_b, lambda t: A, 4), hmm.smooth_upto(sp, log_b, lambda t: S, 4))


def test_smooth_upto_is_smoothing_the_prefix():
    rng = np.random.default_rng(2)
    T, N = 8, 4
    A = rng.random((N, N)); A /= A.sum(axis=1, keepdims=True)
    prior = rng.random(N); prior /= prior.sum()
    log_b = rng.normal(size=(T, N))
    m = hmm.messages(log_b, lambda t: A, prior)
    prev_g = prev_b = None
    for t1 in (0, 3, T - 1):
        want = hmm.messages(log_b[:t1 + 1], lambda t: A, prior).gamma
        assert np.allclose(hmm.smooth_upto(m, log_b, lambda t: A, t1), want)
        g, prev_b, _ = hmm.smooth_upto_cached(m, log_b, lambda t: A, t1, prev_g, prev_b)
        prev_g = g
        assert np.allclose(g, want)


def _dynamics(M=2):
    """Flat steps for every regime and speed; normal regimes kept 95 % of the time, EBRAKE rare."""
    n = states.N_V + 1
    step = {states.BRAKING: [0.5, 0.3, 0.2, 0.0, 0.0], states.COASTING: [0.1, 0.2, 0.4, 0.2, 0.1],
            states.ACCEL: [0.0, 0.0, 0.2, 0.3, 0.5], states.EBRAKE: [0.7, 0.3, 0.0, 0.0, 0.0]}
    p_step = [[step[r]] * n for r in range(states.N_R)]
    p_regime = []
    for r in range(states.N_R):
        if r == states.EBRAKE:
            row = [0.12, 0.03, 0.0, 0.85]
        else:
            row = [0.95 if r2 == r else (1e-4 if r2 == states.EBRAKE else (0.05 - 1e-4) / 2) for r2 in range(states.N_R)]
        p_regime.append([row] * n)
    return {"max_step": M, "p_step": p_step, "p_regime": p_regime, "p_launch": [0.0, 0.0, 1.0, 0.0]}


def test_transition_matrix_is_a_stop_cycle():
    p = {"dynamics": _dynamics(), "dwell": {"1": 5.0, "2": 6.0, "3": 20.0, "4": 8.0}}
    A = emissions.transition(p)
    assert A.shape == (states.N, states.N) and np.allclose(A.sum(axis=1), 1)
    CLOSED, CHIME, OPEN, CLOSE = range(4)
    assert A[CLOSED, CHIME] >= emissions.P_DOOR_OPEN * 0.99 and A[CHIME, OPEN] > 0.1
    assert A[OPEN, CLOSE] > 0.04 and A[CLOSE, CLOSED] > 0.1
    assert A[OPEN, states.N_STOPPED:].sum() == 0  # doors open: can't pull away
    # pulling away is accelerating, as p_launch says
    out = A[CLOSED, states.N_STOPPED:].sum()
    acc = A[CLOSED, states.moving(states.ACCEL, np.arange(states.N_V))].sum()
    assert out > 0.1 and np.isclose(acc, out)
    assert A[states.moving(states.BRAKING, 0), CLOSED] > 0.2  # slowest braking state can stop
    assert A[states.moving(states.ACCEL, 0), CLOSED] < 0.03  # accelerating can't, unless it switches
    assert A[states.moving(states.BRAKING, 40), :states.N_STOPPED].sum() < 1e-5  # at 10 m/s only via the chime re-anchor
    # braking at 10 m/s: mostly stays braking, and slows down
    row = A[states.moving(states.BRAKING, 40)]
    assert np.isclose(row[states.moving(states.BRAKING, np.arange(states.N_V))].sum(), 0.95, atol=1e-3)
    assert row[states.moving(states.BRAKING, 38)] > row[states.moving(states.BRAKING, 41)]


def test_dynamics_recover_planted_traction_curves():
    # departures at traction a(v) = min(1, 12 / v), a coast, then braking at 0.5 m/s^2
    from labels.frames import FrameLabels
    from model import fit
    labels = []
    for vmax in (25.0, 30.0, 35.0, 28.0):
        v = [0.0] * 20
        while v[-1] < vmax:
            v.append(min(v[-1] + min(1.0, 12.0 / max(v[-1], 1.0)), vmax))
        v += [vmax] * 30
        while v[-1] > 0:
            v.append(max(v[-1] - 0.5, 0.0))
        v = np.r_[v, [0.0] * 20]
        T = len(v)
        labels.append(FrameLabels(v=v, confident=np.ones(T, bool), mode=np.zeros(T, int), on_train=np.ones(T, int),
                                  phone=np.zeros(T, int), leg=np.full(T, ""), source=np.full(T, "")))
    d = fit.fit_dynamics(labels * 10)
    steps = np.arange(-d["max_step"], d["max_step"] + 1) * states.DV
    mean = np.asarray(d["p_step"]) @ steps  # [regime, speed]
    grid = np.r_[0.0, states.V_MOVING]
    for v in (5.0, 15.0, 22.0):
        j = np.argmin(np.abs(grid - v))
        assert abs(mean[states.ACCEL, j] - min(1.0, 12.0 / v)) < 0.1, (v, mean[states.ACCEL, j])
        assert abs(mean[states.BRAKING, j] + 0.5) < 0.1
    j = np.argmin(np.abs(grid - 30.0))
    assert abs(mean[states.COASTING, j]) < 0.05
    p_regime = np.asarray(d["p_regime"])
    assert p_regime[states.BRAKING, :, states.ACCEL].max() < 0.01  # never seen: braking straight into traction
    assert abs(sum(d["p_launch"]) - 1) < 1e-4 and d["p_launch"][states.BRAKING] < 0.05
    A = emissions.transition({"dynamics": d, "dwell": {"1": 2.0, "2": 6.0, "3": 20.0, "4": 8.0, "5": 5.0}})
    assert np.allclose(A.sum(axis=1), 1)


def test_comb_recovers_a_planted_partial():
    rng = np.random.default_rng(1)
    f = np.arange(0, 1200, 2.0)
    v = np.r_[np.linspace(2, 35, 600), np.linspace(35, 2, 600)]
    spec = rng.gamma(2.0, 1.0, size=(len(v), len(f)))
    k = 25.0
    for t, vt in enumerate(v):
        spec[t, int(round(k * vt / 2.0))] += 18.0
    p = comb.fit([spec], f, [v], [np.ones(len(v), bool)], ratio_range=(12.0, 40.0), ratio_step=0.05)
    assert any(abs(r - k) < 0.2 for r in p["ratios"])
    grid = np.arange(1, 150) * 0.25
    ll = comb.apply(p, spec, f, grid)
    fast = v > 12
    assert np.mean(np.abs(grid[ll[fast].argmax(axis=1)] - v[fast]) < 0.5) > 0.95


def test_isotonic():
    assert np.allclose(comb._isotonic(np.array([1.0, 3.0, 2.0, 4.0]), np.ones(4)), [1, 2.5, 2.5, 4])


def test_comb_empty_high_z_tail_has_zero_llr():
    """With symmetric on/off smoothing, an absent partial in a speed band must keep empty
    high-prominence tail cells near 0 instead of jumping to +log(len(DETUNE))."""
    rng = np.random.default_rng(7)
    f = np.arange(0, 60, 0.05)
    v = rng.uniform(1.2, 4.8, 600)  # all in band 0 (< 5 m/s)
    # Pure noise bounded below 8 dB: high-z tail cells (>= 14 dB) are empty in both on and off
    spec = rng.uniform(0.0, 7.0, size=(len(v), len(f))).astype(np.float32)
    items, _ = comb._prepare_items([spec], [v], [np.ones(len(v), bool)])
    table, detail = comb._fit_table_detail(items, f, 0.7)
    assert max(table[0]) < 0.25
    assert abs(detail["raw_llr"][0][-1]) < 1e-3


def test_phone_state_classify_thresholds():
    from features import phone_state
    f = {"gyro_rms": np.array([-2.2, -1.71, -1.7, -1.1, -0.61, -0.6, 0.1])}
    assert phone_state.classify(f).tolist() == [
        phone_state.RESTING, phone_state.RESTING, phone_state.HELD, phone_state.HELD,
        phone_state.HELD, phone_state.HANDLED, phone_state.HANDLED,
    ]


def test_first_chime_only_keeps_boarding_cluster():
    from model import infer
    heard = np.zeros(200, np.int8)
    heard[[15, 16, 17]] = infer.REANCHOR_OPEN
    heard[25] = infer.REANCHOR_CLOSE
    heard[[120, 121]] = infer.REANCHOR_OPEN | infer.REANCHOR_CLOSE
    got = infer._first_chime_only(heard)
    assert np.flatnonzero(got).tolist() == [15, 16, 17, 25]
    assert got[15] == infer.REANCHOR_OPEN and got[25] == infer.REANCHOR_CLOSE
    assert not infer._first_chime_only(np.zeros(10, np.int8)).any()


def test_line_prominence_matches_ndimage_median():
    from scipy import ndimage
    from common.dsp import line_prominence
    rng = np.random.default_rng(4)
    f = np.linspace(0.0, 2400.0, 300)
    db = rng.normal(size=(len(f), 40)).astype(np.float32)
    k = int(160.0 / (f[1] - f[0])) | 1
    want = db - ndimage.median_filter(db, size=(k, 1), mode="nearest")
    assert np.allclose(line_prominence(db, f, 160.0), want, atol=1e-6)


def test_steady_lines_removed():
    """features/comb.py's background removal: a line that stays in one bin goes, after the
    window has seen it, whether steady or flickering; one that moves keeps its level; nothing
    is ever made louder."""
    T, F = 60, 40
    spec = np.zeros((T, F), np.float32)
    spec[:, 5] = 12  # steady
    spec[::2, 10] = 12  # on every other second
    t = np.arange(T)
    spec[t, 15 + t // 3] = 12  # moving one bin every 3 s (beyond the gap: survives)
    for window, gap, pct in comb.BACKGROUND.values():
        out = comb.subtract_background(spec, window, gap, pct)
        assert (out <= spec + 1e-3).all() and (out >= 0).all()
        late = slice(window + gap + 5, None)
        assert out[late, 5].max() < 0.5
        moving = out[t[late], 15 + t[late] // 3]
        assert moving.min() > 11
    p80 = comb.subtract_background(spec, *comb.BACKGROUND["tone_spec"])
    assert p80[20:, 10].max() < 0.5  # the percentile removes the flicker; a mean would leave it


def test_reanchor_is_the_only_way_from_moving_into_the_chime():
    p = {"dynamics": _dynamics(), "dwell": {"1": 2.0, "2": 6.0, "3": 20.0, "4": 8.0, "5": 5.0}}
    CHIME = states.idx(OPEN_CHIME)
    with_, quiet = emissions.transition(p), emissions.transition(p, reanchor=False)
    assert np.allclose(quiet.sum(axis=1), 1)
    assert (with_[states.N_STOPPED:, CHIME] > 0).all() and (quiet[states.N_STOPPED:, CHIME] == 0).all()


def test_stops_start_at_a_chime_then_are_stands_after_a_leg():
    from types import SimpleNamespace
    from labels.frames import CLOSE_CHIME, MOVING, OPEN, OPEN_CHIME, POST, PRE
    from model.stations import STAND_AFTER_MOVING_S as L, STAND_MIN_S as S, stops
    path = ([PRE] * S + [MOVING] * L + [POST] * S         # on the platform, before any chime: none
            + [OPEN_CHIME] * 2 + [OPEN] * S               # the chime: the first stop, and its stand isn't another
            + [MOVING] * L + [POST] * (S - 1)             # too short a stand: none
            + [MOVING] * L + [PRE, OPEN, MOVING, OPEN, CLOSE_CHIME] + [POST] * S  # a blip of moving restarts the count: one
            + [MOVING] * (L - 1) + [POST] * S             # too short a leg: none
            + [MOVING] * L + [CLOSE_CHIME] * S)           # whatever the doors do: one
    T = len(path)
    a = 2 * S + L
    f = {"open_chime": np.zeros(T), "close_chime": np.zeros(T)}
    f["close_chime"][S + 3] = 0.5  # a short tone on the platform doesn't start it
    f["open_chime"][a:a + 2] = 0.6  # heard 1.2 s over two seconds: starts at the second
    t1 = a + 2 + S + L + S - 1 + L
    t2 = t1 + 5 + S + L - 1 + S
    want = [a + 1, t1 + 3 + S - 1, t2 + L + S - 1]
    res = SimpleNamespace(path_mode=np.array(path), mode_p=np.eye(6)[path], mode_p_filt=np.eye(6)[path])
    for causal in (False, True):
        assert stops(res, f, causal).tolist() == want
    # the recording ends during a stand that would have counted: at its last frame
    cut = SimpleNamespace(path_mode=np.array(path[:-1]), mode_p=np.eye(6)[path[:-1]], mode_p_filt=np.eye(6)[path[:-1]])
    assert stops(cut, {k: x[:-1] for k, x in f.items()}, False).tolist() == want[:-1] + [T - 2]
    # no chime, no stops
    assert stops(res, {k: np.zeros(T) for k in f}, False).tolist() == []


def test_current_belief_and_pending_smoothing_match_wheel_delayed_filter():
    """res.alpha_now[t1] and smooth_upto_cached(..., pending=res.pending_at(t1)) must match
    exact settled inference where wheel lines are absent on the last WHEEL_LAG seconds."""
    from model import infer

    rng = np.random.default_rng(31)
    T = 24
    f_acc = np.arange(0, 50.0, 0.25)
    f_tone = np.arange(0, 200.0, 2.0)
    # Plant a strong wheel partial so settled vs current visibly differ
    wheel_table = [[round(-1.0 + 0.3 * z, 3) for z in range(len(comb.Z_EDGES) + 1)]
                   for _ in range(len(comb.V_EDGES) + 1)]
    p = {
        "dynamics": _dynamics(),
        "dwell": {"1": 2.0, "2": 6.0, "3": 20.0, "4": 8.0, "5": 5.0},
        "chime": {
            "open": {"in": [0.1, 0.3, 0.6], "out": [0.98, 0.015, 0.005]},
            "close": {"in": [0.1, 0.3, 0.6], "out": [0.98, 0.015, 0.005]},
        },
        "tone": None,
        "wheel": {"ratios": [0.5], "llr": [wheel_table]},
        "level": {
            "rumble": {
                "knots": [0.0, 1.5, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0],
                "mean": [0.0, -1.0, 1.0, 3.0, 5.0, 7.0, 8.5, 9.5, 10.0],
                "stopped_mean": [-3.0, -1.5, 0.0, -0.5],
                "sd": 2.5, "weight": 0.1, "ar_phi": 0.7, "ar_sd": 1.5, "ar_weight": 0.3,
            },
            "vib": None,
        },
    }
    acc_spec = rng.uniform(0.0, 18.0, (T, len(f_acc))).astype(np.float32)
    q_id = np.tile([0.0, 0.0, 0.0, 1.0], (T, 1)).astype(np.float32)
    acc = np.tile([0.0, 0.0, -1.0], (T, 1)).astype(np.float32)
    acc[5:15, 0] = -0.05
    f = {
        "open_chime": np.zeros(T, np.float32),
        "close_chime": np.zeros(T, np.float32),
        "tone_spec": np.zeros((T, len(f_tone)), np.float32),
        "tone_f": f_tone,
        "accel_spec": acc_spec,
        "accel_f": f_acc,
        "_steady_tone_spec": np.zeros((T, len(f_tone)), np.float32),
        "_steady_accel_spec": acc_spec.copy(),
        "rumble_db": (-50.0 + rng.normal(0.0, 2.0, T)).astype(np.float32),
        "vib_db": np.full(T, -30.0, np.float32),
        "gyro_rms": np.full(T, -2.0, np.float32),
        "acc_frame": acc,
        "frame_q": q_id,
        "acc_live": acc,
        "live_q": q_id,
        "live_ok": np.ones(T, bool),
    }
    f["open_chime"][3:5] = 0.8

    for use in (("chime", "wheel", "rumble", "accel"), ("chime", "wheel", "rumble"), ("chime", "wheel")):
        res = infer.infer(p, f, use=use)
        assert res.alpha_now is not None
        assert not np.allclose(res.alpha_now[10], res.alpha[10])  # wheel actually moves the belief
        prev_g = prev_b = None
        for t1 in (0, 2, 3, 8, 15, 22):
            s_end = t1 - infer.WHEEL_LAG if t1 >= infer.WHEEL_LAG else -1
            # Reference: settled inference with wheel_ll zeroed out on frames s_end + 1 .. t1
            orig_wheel_ll = emissions.wheel_ll
            def _masked_wheel_ll(pm, fm, ph, _s_end=s_end, _orig=orig_wheel_ll):
                wl = _orig(pm, fm, ph).copy()
                wl[_s_end + 1:] = 0.0
                return wl
            emissions.wheel_ll = _masked_wheel_ll
            try:
                ref = infer.infer(p, f, use=use)
            finally:
                emissions.wheel_ll = orig_wheel_ll
            assert np.allclose(res.alpha_now[t1], ref.alpha[t1], atol=1e-11), (use, t1)
            pend = res.pending_at(t1)
            g_uncached, _, _ = hmm.smooth_upto_cached(res.msgs, res.log_b, res.trans, t1, pending=pend)
            if pend is not None and pend.s_end == -1 and t1 >= infer._REPROJ_MIN_T:
                g_ref, _, _ = hmm.smooth_upto_cached(ref.msgs, ref.log_b, ref.trans, t1, pending=ref.pending_at(t1))
            else:
                g_ref = hmm.smooth_upto(ref.msgs, ref.log_b, ref.trans, t1)
            assert np.allclose(g_uncached, g_ref, atol=1e-10), (use, t1)
            g_cached, b_msg, _ = hmm.smooth_upto_cached(res.msgs, res.log_b, res.trans, t1, prev_g, prev_b, pending=pend)
            assert np.allclose(g_cached, g_ref, atol=1e-7), (use, t1)
            if pend.s_end >= 0:
                prev_g, prev_b = g_cached[:pend.s_end + 1], b_msg[:pend.s_end + 1]
            else:
                prev_g = prev_b = None


def test_causal_stop_reprojection_is_strictly_causal_and_wheel_lag_safe():
    """At a stop after departure, pending_at(t1) runs full-prefix re-projection (s_end == -1)
    using strictly causal inputs <= t1 and respecting WHEEL_LAG."""
    from model import infer

    rng = np.random.default_rng(32)
    T = 50
    f_acc = np.arange(0, 50.0, 0.25)
    f_tone = np.arange(0, 200.0, 2.0)
    wheel_table = [[round(-1.0 + 0.3 * z, 3) for z in range(len(comb.Z_EDGES) + 1)]
                   for _ in range(len(comb.V_EDGES) + 1)]
    p = {
        "dynamics": _dynamics(),
        "dwell": {"1": 2.0, "2": 6.0, "3": 20.0, "4": 8.0, "5": 5.0},
        "chime": {
            "open": {"in": [0.1, 0.3, 0.6], "out": [0.98, 0.015, 0.005]},
            "close": {"in": [0.1, 0.3, 0.6], "out": [0.98, 0.015, 0.005]},
        },
        "tone": None,
        "wheel": {"ratios": [0.5], "llr": [wheel_table]},
        "level": {
            "rumble": {
                "knots": [0.0, 1.5, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0],
                "mean": [0.0, -1.0, 1.0, 3.0, 5.0, 7.0, 8.5, 9.5, 10.0],
                "stopped_mean": [-3.0, -1.5, 0.0, -0.5],
                "sd": 2.5, "weight": 0.1, "ar_phi": 0.7, "ar_sd": 1.5, "ar_weight": 0.3,
            },
            "vib": None,
        },
    }
    acc_spec = rng.uniform(0.0, 18.0, (T, len(f_acc))).astype(np.float32)
    q_id = np.tile([0.0, 0.0, 0.0, 1.0], (T, 1)).astype(np.float32)
    acc = np.tile([0.0, 0.0, -1.0], (T, 1)).astype(np.float32)
    acc[10:24, 0] = -0.07  # departure along +x
    acc[28:36, 0] = 0.06   # braking into Stop 1
    sway = np.zeros((T, 3, 3), np.float32)
    sway[12:34, 1, 1] = 0.04 ** 2  # lateral sway along y
    f = {
        "open_chime": np.zeros(T, np.float32),
        "close_chime": np.zeros(T, np.float32),
        "tone_spec": np.zeros((T, len(f_tone)), np.float32),
        "tone_f": f_tone,
        "accel_spec": acc_spec,
        "accel_f": f_acc,
        "_steady_tone_spec": np.zeros((T, len(f_tone)), np.float32),
        "_steady_accel_spec": acc_spec.copy(),
        "rumble_db": (-50.0 + rng.normal(0.0, 2.0, T)).astype(np.float32),
        "vib_db": np.full(T, -30.0, np.float32),
        "gyro_rms": np.full(T, -2.0, np.float32),
        "acc_frame": acc.copy(),
        "frame_q": q_id.copy(),
        "acc_live": acc.copy(),
        "live_q": q_id.copy(),
        "live_ok": np.ones(T, bool),
        "sway_cov_live": sway.copy(),
        "sway_cov_frame": sway.copy(),
    }
    f["open_chime"][2:5] = 0.8
    f["close_chime"][6:9] = 0.8
    f["open_chime"][37:40] = 0.8

    use = ("chime", "wheel", "rumble", "accel")
    t1 = 40
    res = infer.infer(p, f, use=use)
    pend = res.pending_at(t1)
    assert pend is not None and pend.s_end == -1  # full-prefix re-projection triggered
    g_orig, _, _ = hmm.smooth_upto_cached(res.msgs, res.log_b, res.trans, t1, pending=pend)

    # 1. Mutating ALL future frames (> t1) must leave alpha_now[:t1+1] and pending_at(t1) bit-identical
    f_mut = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in f.items()}
    f_mut["acc_live"][t1 + 1:] = rng.normal(0.0, 1.0, (T - t1 - 1, 3)).astype(np.float32)
    f_mut["live_q"][t1 + 1:] = np.array([0.5, 0.5, 0.5, 0.5], np.float32)
    f_mut["sway_cov_live"][t1 + 1:] = 9.0
    f_mut["open_chime"][t1 + 1:] = 1.0
    f_mut["rumble_db"][t1 + 1:] = -10.0
    f_mut["gyro_rms"][t1 + 1:] = 0.5
    f_mut["_steady_accel_spec"][t1 + 1:] = 25.0
    res_mut = infer.infer(p, f_mut, use=use)
    pend_mut = res_mut.pending_at(t1)
    g_mut, _, _ = hmm.smooth_upto_cached(res_mut.msgs, res_mut.log_b, res_mut.trans, t1, pending=pend_mut)
    assert np.allclose(res.alpha_now[:t1 + 1], res_mut.alpha_now[:t1 + 1], atol=1e-12)
    assert np.allclose(pend.alpha, pend_mut.alpha, atol=1e-12)
    assert np.allclose(pend.u_frame, pend_mut.u_frame, atol=1e-12)
    assert np.allclose(g_orig, g_mut, atol=1e-12)

    # 2. Zeroing wheel_ll on the unsettled tail [t1 - WHEEL_LAG + 1 .. t1] must leave pending_at(t1) identical
    s_end = t1 - infer.WHEEL_LAG
    orig_wheel_ll = emissions.wheel_ll
    def _masked_wheel_ll(pm, fm, ph, _s_end=s_end, _orig=orig_wheel_ll):
        wl = _orig(pm, fm, ph).copy()
        wl[_s_end + 1:] = 0.0
        return wl
    emissions.wheel_ll = _masked_wheel_ll
    try:
        ref = infer.infer(p, f, use=use)
    finally:
        emissions.wheel_ll = orig_wheel_ll
    pend_ref = ref.pending_at(t1)
    g_ref, _, _ = hmm.smooth_upto_cached(ref.msgs, ref.log_b, ref.trans, t1, pending=pend_ref)
    assert np.allclose(pend.alpha, pend_ref.alpha, atol=1e-11)
    assert np.allclose(g_orig, g_ref, atol=1e-10)


def test_fit_level_per_ride_offset_is_shift_invariant():
    """fit_level(..., per_ride_offset=True) removes per-ride mic gain offsets, anchors
    standing (v = 0) at 0 dB, and is invariant to arbitrary per-ride constant shifts."""
    from labels.frames import FrameLabels
    from model import fit

    rng = np.random.default_rng(11)
    true_curve = np.array([0.0, 0.5, 2.0, 4.5, 7.0, 9.0, 10.0, 10.5, 10.5])
    xs, labels, masks = [], [], []
    for offset in (-46.0, -58.0, -39.0):
        v = np.r_[np.zeros(40), np.linspace(1.0, 35.0, 200), np.zeros(40)]
        T = len(v)
        mu = np.r_[true_curve[0], np.interp(v[v > 0], fit.LEVEL_V_KNOTS[1:], true_curve[1:])]
        mu_full = np.where(v == 0, true_curve[0], 0.0)
        mu_full[v > 0] = np.interp(v[v > 0], fit.LEVEL_V_KNOTS[1:], true_curve[1:])
        xs.append(offset + mu_full + rng.normal(0, 1.0, T))
        labels.append(FrameLabels(v=v, confident=np.ones(T, bool), mode=np.zeros(T, int),
                                  on_train=np.ones(T, int), phone=np.zeros(T, int),
                                  leg=np.full(T, ""), source=np.full(T, "")))
        masks.append(np.ones(T, bool))
    q0 = fit.fit_level(xs, labels, masks, per_ride_offset=True)
    assert q0["mean"][0] == 0.0
    assert np.allclose(q0["mean"], true_curve, atol=0.6)
    assert q0["sd"] < 1.5  # within-ride sd, not inflated by the 19 dB spread across rides
    # Arbitrary per-ride shifts leave the fitted parameters identical
    q1 = fit.fit_level([xs[0] + 17.3, xs[1] - 24.5, xs[2] + 3.1], labels, masks, per_ride_offset=True)
    assert q1 == q0


def test_estimate_rumble_offset_recovers_shift_and_ignores_outliers():
    rng = np.random.default_rng(12)
    q = {"knots": [0.0, 1.5, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0],
         "mean": [0.0, -1.5, 0.8, 3.3, 6.4, 8.7, 9.2, 10.3, 10.2],
         "sd": 2.6, "weight": 0.037}
    T = 200
    gamma = np.zeros((T, states.N))
    # 50 standing (OPEN) frames, 150 cruising at 30 m/s
    open_st = states.idx(3)  # OPEN
    cruise_st = states.moving(states.COASTING, int(round(30.0 / states.DV)) - 1)
    gamma[:50, open_st] = 1.0
    gamma[50:, cruise_st] = 1.0
    mu = gamma @ emissions.level_mu(q)
    true_off = -57.2
    x = true_off + mu + rng.normal(0, 1.0, T)
    # Corrupt 20% of frames with platform silence (-18 dB) and loud voices (+15 dB)
    x[10:30] -= 18.0
    x[100:120] += 15.0
    est0 = emissions.estimate_rumble_offset(q, x, gamma)
    assert abs(est0 - true_off) < 0.3
    est1 = emissions.estimate_rumble_offset(q, x - 12.5, gamma)
    assert np.isclose(est1 - est0, -12.5, atol=1e-10)
    # door_only=True ignores non-door frames (e.g. unanchored POST spans)
    gamma_post = np.zeros((T, states.N))
    gamma_post[:20, open_st] = 1.0
    gamma_post[20:, states.idx(5)] = 1.0  # POST
    x_post = np.r_[np.full(20, -55.0), np.full(T - 20, -45.0)]
    assert np.isclose(emissions.estimate_rumble_offset(q, x_post, gamma_post, door_only=True), -55.0, atol=1e-6)


def test_rumble_live_is_causal_shift_invariant_and_forgets_platform():
    q = {"knots": [0.0, 1.5, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0],
         "mean": [0.0, -1.5, 0.8, 3.3, 6.4, 8.7, 9.2, 10.3, 10.2],
         "sd": 2.6, "weight": 0.037}
    open_post = np.zeros(states.N); open_post[states.idx(3)] = 1.0
    cruise_post = np.zeros(states.N); cruise_post[states.moving(states.COASTING, int(round(30.0 / states.DV)) - 1)] = 1.0

    t0, t1 = emissions.RumbleLive(q), emissions.RumbleLive(q)
    shift = -14.3
    # Platform frames before boarding -> then forget(1.0) on first chime
    for x in [-66.0] * 10:
        t0.update(x, open_post)
        t1.update(x + shift, open_post)
    assert t0.delta is not None and abs(t0.delta - (-66.0)) < 1e-9
    t0.forget(1.0); t1.forget(1.0)
    assert t0.delta is None and t0.emit(-55.0) == 0.0

    # Boarding frames (with one loud voice burst during init): median ignores the burst
    boarding = [-56.0, -55.8, -35.0, -56.2, -55.9]
    for i, x in enumerate(boarding):
        assert t0.emit(x) == 0.0  # still uninitialised until INIT_N frames seen
        t0.update(x, open_post)
        t1.update(x + shift, open_post)
    assert t0.delta is not None and abs(t0.delta - (-55.9)) < 0.2
    # Exact shift invariance on emissions during cruise
    e0 = t0.emit(-45.7)
    e1 = t1.emit(-45.7 + shift)
    assert np.allclose(e0, e1, atol=1e-12)
    # Outlier cruise frame (+20 dB burst) barely moves delta
    prev_d = t0.delta
    t0.update(-25.0, cruise_post)
    assert abs(t0.delta - prev_d) < 0.1
    # PRE / POST frames (closed doors) are skipped so slow undetected departures cannot pull delta
    post_st = np.zeros(states.N); post_st[states.idx(5)] = 1.0  # POST
    prev_d = t0.delta
    t0.update(-40.0, post_st)
    assert t0.delta == prev_d


def test_rumble_live_escapes_loud_initial_burst_and_adapts():
    """A sustained loud burst during the first ~10 s (e.g. loud platform/boarding audio) must
    not trap RumbleLive in the wrong mode once quieter carriage frames arrive."""
    q = {"knots": [0.0, 1.5, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0],
         "mean": [0.0, -1.5, 0.8, 3.3, 6.4, 8.7, 9.2, 10.3, 10.2],
         "sd": 2.4, "weight": 0.05}
    open_post = np.zeros(states.N); open_post[states.idx(3)] = 1.0
    trk = emissions.RumbleLive(q)

    # 10 loud frames (+12 dB above true carriage offset -46 dB) lock onto -34 dB initially
    for _ in range(10):
        trk.update(-34.0, open_post)
    assert trk.delta is not None and abs(trk.delta - (-34.0)) < 0.3

    # 20 clean carriage frames at -46 dB must overtake the loud initial mode cleanly
    for _ in range(20):
        trk.update(-46.0, open_post)
    assert abs(trk.delta - (-46.0)) < 0.5


def test_fit_level_stopped_modes_and_ar1():
    """fit_level(..., per_ride_offset=True, stopped_modes=True, ar1=True) recovers distinct
    doors-open vs doors-closed standing means, AR(1) phi/sd, and steady-state calibrated ar_weight."""
    from labels.frames import CLOSE_CHIME, MOVING, OPEN, OPEN_CHIME, POST, PRE, FrameLabels
    from model import fit

    rng = np.random.default_rng(13)
    true_stopped = np.array([-4.75, -2.5, 0.0, -0.5])  # CLOSED (PRE+POST), OPEN_CHIME, OPEN, CLOSE_CHIME
    true_mv = np.array([-2.5, 0.0, 2.5, 5.5, 8.0, 8.5, 9.5, 9.5])
    phi_true = 0.75
    xs, labels, masks = [], [], []
    for offset in (-47.0, -57.5, -42.0):
        modes = np.r_[np.full(30, PRE), np.full(20, OPEN_CHIME), np.full(60, OPEN),
                      np.full(20, CLOSE_CHIME), np.full(30, POST), np.full(240, MOVING)]
        v = np.r_[np.zeros(160), np.linspace(1.0, 35.0, 240)]
        T = len(v)
        mu = np.where(v == 0, true_stopped[np.where(modes == POST, 0, np.clip(modes - 1, 0, 3))],
                      np.interp(v, fit.LEVEL_V_KNOTS[1:], true_mv))
        # Generate AR(1) background + small white noise
        e = np.zeros(T)
        for t in range(1, T):
            e[t] = phi_true * e[t - 1] + rng.normal(0, 1.0)
        xs.append(offset + mu + e + rng.normal(0, 0.3, T))
        labels.append(FrameLabels(v=v, confident=np.ones(T, bool), mode=modes,
                                  on_train=np.ones(T, int), phone=np.zeros(T, int),
                                  leg=np.full(T, ""), source=np.full(T, "")))
        masks.append(np.ones(T, bool))

    q0 = fit.fit_level(xs, labels, masks, per_ride_offset=True, stopped_modes=True, ar1=True)
    assert q0["mean"][0] == 0.0 and q0["stopped_mean"][2] == 0.0
    assert np.allclose(q0["stopped_mean"], true_stopped, atol=0.8)
    assert 0.55 < q0["ar_phi"] < 0.85
    assert q0["ar_sd"] < q0["sd"]
    assert 0.0 < q0["ar_weight"] <= 1.0
    # Shift invariance holds for all fields including stopped_mean and AR(1) params
    q1 = fit.fit_level([xs[0] + 9.2, xs[1] - 18.4, xs[2] + 4.0], labels, masks,
                       per_ride_offset=True, stopped_modes=True, ar1=True)
    assert q1 == q0

    # A sustained -120 dB mic dropout must not hijack _autocorr / ar_phi / weight
    xs_drop = [xx.copy() for xx in xs]
    xs_drop[0][200:220] = -160.0
    q_drop = fit.fit_level(xs_drop, labels, masks, per_ride_offset=True, stopped_modes=True, ar1=True)
    assert abs(q_drop["ar_phi"] - q0["ar_phi"]) < 0.05
    assert abs(q_drop["weight"] - q0["weight"]) < 0.05


def test_trans_ar1_matches_dense_forward_backward_smooth_upto_and_viterbi():
    """Fast _Trans with AR(1) rumble + accel factors matches dense matrix inference identically
    across all re-anchor bitmask combinations (quiet, open, close, both)."""
    from model import infer

    rng = np.random.default_rng(14)
    p = {"dynamics": _dynamics(), "dwell": {"1": 2.0, "2": 6.0, "3": 20.0, "4": 8.0, "5": 5.0}}
    base = infer._prep_transitions(p)
    T, N = 8, states.N
    heard = np.array([
        0, infer.REANCHOR_OPEN, 0, infer.REANCHOR_CLOSE,
        infer.REANCHOR_OPEN | infer.REANCHOR_CLOSE, 0, 0, 0,
    ], dtype=np.int8)
    factors = rng.uniform(0.2, 1.0, (T, len(base["dv_u"])))
    ar_dmu = rng.normal(0.0, 2.0, len(base["Aq_csc"].data))
    ar_y = np.array([0.5, -1.2, np.nan, 2.3, -0.4, 0.8, 1.1])
    ar_sd = np.full(T - 1, 1.6)
    trans = infer._Trans(base, heard, factors, ar=(ar_dmu, ar_y, ar_sd, 0.4))
    log_b = rng.normal(0.0, 0.5, (T, N))
    prior = emissions.prior()

    m_fast = hmm.messages(log_b, trans, prior)
    m_ref = hmm.messages(log_b, lambda t: trans(t).toarray(), prior)
    assert np.allclose(m_fast.gamma, m_ref.gamma, atol=1e-10)
    assert np.allclose(m_fast.alpha, m_ref.alpha, atol=1e-10)
    assert np.isclose(m_fast.loglik, m_ref.loglik, atol=1e-9)
    assert np.allclose(hmm.smooth_upto(m_fast, log_b, trans, 4),
                       hmm.smooth_upto(m_ref, log_b, lambda t: trans(t).toarray(), 4), atol=1e-10)
    v_fast = hmm.viterbi(log_b, trans, prior)
    v_ref = hmm.viterbi(log_b, lambda t: trans(t).toarray(), prior)
    assert np.array_equal(v_fast, v_ref)


def test_chunked_band_db_matches_direct():
    from scipy import signal
    from features.frames import band_db, per_second

    rng = np.random.default_rng(21)
    fs, band = 200, (10.0, 45.0)
    sos = signal.butter(4, band, btype="band", fs=fs, output="sos")
    for n, T in ((150 * fs, 150), (145 * fs + 73, 150)):
        x = rng.normal(size=n).astype(np.float32)
        ref = 10 * np.log10(per_second(signal.sosfilt(sos, x) ** 2, fs, T) + 1e-16)
        got = band_db(x, fs, band, T, chunk_s=40)
        assert np.allclose(got, ref, atol=1e-12)


def test_chunked_subtract_background_matches_reference():
    rng = np.random.default_rng(22)
    T, F = 600, 16
    spec = rng.uniform(0.0, 20.0, (T, F)).astype(np.float16)
    window, gap, pct = comb.BACKGROUND["tone_spec"]
    got = comb.subtract_background(spec, window, gap, pct)
    e = np.maximum(10 ** (spec.astype(np.float32) / 10) - 1, 0)
    hi = np.maximum(np.arange(T) - gap + 1, 0)
    lo = np.maximum(hi - window, 0)
    bg = np.zeros_like(e)
    for t in range(gap, T):
        bg[t] = np.percentile(e[lo[t]:hi[t]], 80.0, axis=0)
    ref = (10 * np.log10(1 + np.maximum(e - bg, 0))).astype(np.float16)
    assert np.allclose(got, ref, atol=2e-2, rtol=1e-3)


def test_streaming_comb_fit_matches_single_recording():
    rng = np.random.default_rng(23)
    f = np.arange(0, 600, 2.0)
    n1, n2, n3 = 180, 150, 40
    v1 = rng.uniform(1.0, 25.0, n1)
    v2 = rng.uniform(1.0, 25.0, n2)
    v3 = np.zeros(n3)
    specs = []
    for v in (v1, v2, v3):
        s = rng.uniform(0.0, 3.0, (len(v), len(f))).astype(np.float16)
        idx = np.clip(np.round(15.0 * v / 2.0).astype(int), 1, len(f) - 1)
        s[np.arange(len(v)), idx] = 18.0
        specs.append(s)
    masks = [np.ones(n1, bool), np.ones(n2, bool), np.zeros(n3, bool)]
    p_stream = comb.fit(specs, f, [v1, v2, v3], masks, (10.0, 22.0), 0.2)
    p_single = comb.fit([np.concatenate(specs[:2]).astype(np.float32)], f,
                        [np.concatenate([v1, v2])], [np.ones(n1 + n2, bool)], (10.0, 22.0), 0.2)
    assert p_stream is not None and p_single is not None
    assert p_stream["n_frames"] == p_single["n_frames"]
    assert np.allclose(p_stream["ratios"], p_single["ratios"], atol=1e-9)
    assert p_stream["llr"] == p_single["llr"]


def test_seen_door_ignores_false_chime_and_multistep_reanchor_forgets_rumble():
    """1. A weak 1-frame platform chime while moving does not unlock RumbleLive (`seen_door`).
    2. If an earlier door cycle did unlock `seen_door` and the filter later drifted to high speed,
    a multi-second boarding P_REANCHOR jump still resets the contaminated RumbleLive offset."""
    from model import infer

    T = 60
    f_tone = np.arange(0, 600.0, 2.0)
    f_acc = np.arange(0, 50.0, 0.25)
    # Strong tone comb pointing to 30 m/s during bogus platform cruise
    tone_table = [[round(-2.0 + 0.5 * z, 3) for z in range(len(comb.Z_EDGES) + 1)]
                  for _ in range(len(comb.V_EDGES) + 1)]
    p = {
        "dynamics": _dynamics(),
        "dwell": {"1": 2.0, "2": 6.0, "3": 20.0, "4": 8.0, "5": 5.0},
        "chime": {
            "open": {"in": [0.05, 0.25, 0.70], "out": [0.99, 0.008, 0.002]},
            "close": {"in": [0.05, 0.25, 0.70], "out": [0.99, 0.008, 0.002]},
        },
        "tone": {"ratios": [10.0], "llr": [tone_table]},
        "wheel": None,
        "level": {
            "rumble": {
                "knots": [0.0, 1.5, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0],
                "mean": [0.0, -1.0, 1.0, 3.0, 5.0, 7.0, 8.5, 9.5, 10.0],
                "stopped_mean": [-3.0, -1.5, 0.0, -0.5],
                "sd": 2.0, "weight": 0.1, "ar_phi": 0.7, "ar_sd": 1.5, "ar_weight": 0.3,
            },
            "vib": None,
        },
    }
    tone_spec = np.zeros((T, len(f_tone)), np.float32)
    # Plant a strong tone line at 300 Hz (= 10 * 30 m/s) during pre-boarding
    tone_spec[:, int(round(300.0 / 2.0))] = 20.0
    q_id = np.tile([0.0, 0.0, 0.0, 1.0], (T, 1)).astype(np.float32)
    acc = np.tile([0.0, 0.0, -1.0], (T, 1)).astype(np.float32)

    def _make_f(open_ch, rumble_db):
        return {
            "open_chime": open_ch.astype(np.float32),
            "close_chime": np.zeros(T, np.float32),
            "tone_spec": tone_spec,
            "tone_f": f_tone,
            "accel_spec": np.zeros((T, len(f_acc)), np.float32),
            "accel_f": f_acc,
            "_steady_tone_spec": tone_spec.copy(),
            "_steady_accel_spec": np.zeros((T, len(f_acc)), np.float32),
            "rumble_db": rumble_db.astype(np.float32),
            "vib_db": np.full(T, -30.0, np.float32),
            "gyro_rms": np.full(T, -2.0, np.float32),
            "acc_frame": acc,
            "frame_q": q_id,
            "acc_live": acc,
            "live_q": q_id,
            "live_ok": np.ones(T, bool),
        }

    # Case 1: single weak false chime at t=5 while cruising at 30 m/s must NOT unlock RumbleLive
    oc1 = np.zeros(T)
    oc1[5] = 0.25
    rmb1 = np.full(T, -52.0)
    for use in (("chime", "tone", "rumble", "accel"), ("chime", "tone", "rumble")):
        res1 = infer.infer(p, _make_f(oc1, rmb1), use=use)
        assert res1.v_filt[15] > 20.0
        assert np.all(np.isnan(res1.rumble_offset_live)), use

    # Case 2: mid-ride P_REANCHOR jump (after leaving the first door stop) must NOT wipe
    # RumbleLive back to NaN, and RumbleLive.update skips handled frames.
    T2 = 90
    tone_spec_2 = np.zeros((T2, len(f_tone)), np.float32)
    tone_spec_2[10:65, int(round(300.0 / 2.0))] = 20.0
    oc2 = np.zeros(T2, np.float32)
    oc2[2:7] = 0.9
    oc2[65:73] = 0.9
    cc2 = np.zeros(T2, np.float32)
    cc2[7:10] = 0.9
    rmb2 = np.full(T2, -47.0, np.float32)
    rmb2[10:65] = -37.5  # consistent with true offset -47 dB at 30 m/s (mu=9.5)
    rmb2[65:73] = -30.0  # loud handling burst at Stop 1
    q_id2 = np.tile([0.0, 0.0, 0.0, 1.0], (T2, 1)).astype(np.float32)
    acc2 = np.tile([0.0, 0.0, -1.0], (T2, 1)).astype(np.float32)
    gyro2 = np.full(T2, -2.0, np.float32)
    gyro2[65:73] = 0.0  # HANDLED during Stop 1
    f2 = {
        "open_chime": oc2,
        "close_chime": cc2,
        "tone_spec": tone_spec_2,
        "tone_f": f_tone,
        "accel_spec": np.zeros((T2, len(f_acc)), np.float32),
        "accel_f": f_acc,
        "_steady_tone_spec": tone_spec_2.copy(),
        "_steady_accel_spec": np.zeros((T2, len(f_acc)), np.float32),
        "rumble_db": rmb2,
        "vib_db": np.full(T2, -30.0, np.float32),
        "gyro_rms": gyro2,
        "acc_frame": acc2,
        "frame_q": q_id2,
        "acc_live": acc2,
        "live_q": q_id2,
        "live_ok": np.ones(T2, bool),
    }
    for use in (("chime", "tone", "rumble", "accel"), ("chime", "tone", "rumble")):
        res2 = infer.infer(p, f2, use=use)
        assert res2.v_filt[63] > 20.0
        assert res2.v_filt[70] < 0.5  # re-anchored onto Stop 1 chime
        # Offset was NOT wiped mid-ride and ignored the -30 dB HANDLED burst at Stop 1
        assert np.all(np.isfinite(res2.rumble_offset_live[64:75])), (use, res2.rumble_offset_live[64:75])
        assert abs(res2.rumble_offset_live[74] - (-47.0)) < 1.5, (use, res2.rumble_offset_live[64:75])

    # Case 3: terminus boarding with no open_chime — a strong close_chime alone re-anchors
    # from bogus high speed into CLOSE_CHIME and unlocks RumbleLive on both code paths.
    from labels.frames import CLOSE_CHIME
    f3 = _make_f(np.zeros(T), np.full(T, -52.0))
    ts3 = tone_spec.copy()
    ts3[25:, :] = 0.0
    f3["tone_spec"] = ts3
    f3["_steady_tone_spec"] = ts3.copy()
    f3["close_chime"] = np.zeros(T, np.float32)
    f3["close_chime"][25:33] = 0.9
    for use in (("chime", "tone", "rumble", "accel"), ("chime", "tone", "rumble")):
        res3 = infer.infer(p, f3, use=use)
        assert res3.v_filt[20] > 20.0
        assert res3.mode_p_filt[30, CLOSE_CHIME] > 0.9, (use, res3.mode_p_filt[30])
        assert res3.v_filt[30] < 0.5, (use, res3.v_filt[30])
        assert np.isfinite(res3.rumble_offset_live[35]), use


def test_precompute_ratio_spectra_matches_comb_fit():
    rng = np.random.default_rng(29)
    f = np.arange(0, 600, 2.0)
    specs, vs, masks = [], [], []
    for n in (160, 140, 180):
        v = rng.uniform(1.0, 28.0, n)
        s = rng.uniform(0.0, 3.0, (n, len(f))).astype(np.float16)
        idx = np.clip(np.round(18.0 * v / 2.0).astype(int), 1, len(f) - 1)
        s[np.arange(n), idx] = 17.0
        specs.append(s)
        vs.append(v)
        masks.append(np.ones(n, bool))
    pre = comb.precompute_ratio_spectra(specs, f, vs, masks, (10.0, 25.0), 0.2)
    for subset in ([0, 1], [1, 2], [0, 1, 2]):
        p_ref = comb.fit([specs[i] for i in subset], f, [vs[i] for i in subset], [masks[i] for i in subset],
                         (10.0, 25.0), 0.2)
        p_pre = comb.fit([specs[i] for i in subset], f, [vs[i] for i in subset], [masks[i] for i in subset],
                         (10.0, 25.0), 0.2, precomputed=[pre[i] for i in subset])
        assert p_pre == p_ref


def test_assign_folds_groups_overlapping_rides_and_stratifies(monkeypatch):
    from labels.frames import FrameLabels
    import pipeline

    # 8 synthetic rides; r1 and r2 overlap in wall-clock time (two phones on one trip)
    spans = {
        "r0": (1000.0, 600.0),
        "r1": (5000.0, 900.0),
        "r2": (5020.0, 880.0),
        "r3": (9000.0, 600.0),
        "r4": (13000.0, 600.0),
        "r5": (17000.0, 600.0),
        "r6": (21000.0, 600.0),
        "r7": (25000.0, 600.0),
    }
    phones = {"r0": 0, "r1": 0, "r2": 1, "r3": 1, "r4": 0, "r5": 1, "r6": 0, "r7": 1}

    class _FakeRec:
        def __init__(self, rid):
            self._t0, self.duration = spans[rid]
        def unix(self, t):
            return self._t0 + t

    monkeypatch.setattr(pipeline, "Recording", _FakeRec)
    ids = list(spans)
    labels = {
        r: FrameLabels(np.zeros(10), np.ones(10, bool), np.zeros(10, int), np.ones(10, int),
                       np.full(10, phones[r], int), np.full(10, ""), np.full(10, ""))
        for r in ids
    }
    folds = pipeline.assign_folds(ids, labels, 3)
    assert len(folds) == 3
    assert sorted(r for fl in folds for r in fl) == ids
    # Overlapping pair (r1, r2) must land in the same fold
    fold_of = {r: k for k, fl in enumerate(folds) for r in fl}
    assert fold_of["r1"] == fold_of["r2"]
    # LOO fallback
    assert pipeline.assign_folds(ids, labels, 0) == [[r] for r in ids]
    assert pipeline.assign_folds(ids, labels, 20) == [[r] for r in ids]


def test_sway_emission_uses_resting_and_held_curves_and_skips_handled():
    """sway_db emits separate resting/held speed-level likelihoods, zero when handled,
    and zero when sway_cov_live is absent."""
    from features import frames as feat_frames

    T = 6
    # Frames: 0,1 resting (still vs moving); 2,3 held (still vs moving); 4,5 handled
    phone = np.array([0, 0, 1, 1, 2, 2], dtype=int)
    db = np.array([-51.0, -18.0, -30.0, -16.0, -51.0, -16.0])
    tr = 10.0 ** (db / 10.0)
    cov = np.zeros((T, 3, 3), dtype=np.float32)
    cov[:, 0, 0] = cov[:, 1, 1] = cov[:, 2, 2] = tr / 3.0
    assert np.allclose(feat_frames.sway_db(cov), db, atol=1e-4)

    knots = [0.0, 1.5, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0]
    p = {
        "level": {
            "rumble": None,
            "vib": None,
            "sway": {"knots": knots, "mean": [-51.0, -31.0, -29.0, -24.0, -20.0, -18.0, -17.5, -17.5, -17.5],
                     "sd": 5.0, "weight": 0.12},
            "sway_held": {"knots": knots, "mean": [-30.0, -25.0, -24.0, -21.0, -18.0, -16.5, -16.0, -16.0, -16.0],
                          "sd": 5.0, "weight": 0.24},
        }
    }
    lb = emissions.log_emissions(p, {"sway_cov_live": cov}, phone, use=("sway",))
    # Resting still (-51 dB) prefers standing over fast moving; resting moving (-18 dB) prefers fast moving
    fast = states.V >= 20.0
    still = states.V == 0.0
    assert lb[0, still].mean() > lb[0, fast].mean() + 0.5
    assert lb[1, fast].mean() > lb[1, still].mean() + 0.5
    # Held still (-30 dB) prefers standing over fast moving; held moving (-16 dB) prefers fast moving
    assert lb[2, still].mean() > lb[2, fast].mean() + 0.5
    assert lb[3, fast].mean() > lb[3, still].mean() + 0.5
    # Handled frames get zero sway log-likelihood
    assert np.all(lb[4:] == 0.0)
    # Missing sway_cov_live emits zero
    assert np.all(emissions.log_emissions(p, {}, phone, use=("sway",)) == 0.0)


def test_fit_dynamics_includes_ebrake_regime():
    """fit_dynamics adds a 4th persistent EBRAKE regime covering -2.50..-1.00 m/s^2 with
    rare entry, high persistence, and zero launch probability, while learned regimes stay
    within +-DYN_MAX_STEP."""
    from labels.frames import FrameLabels
    from model import fit
    # Minimal synthetic speed profile with accel, cruise, and braking segments
    v = np.r_[np.zeros(5), np.linspace(0, 20, 30), np.full(30, 20.0), np.linspace(20, 0, 30), np.zeros(5)]
    lab = FrameLabels(
        v=v, confident=np.ones(len(v), bool), mode=np.where(v > 0, 0, 1),
        on_train=np.ones(len(v), int), phone=np.zeros(len(v), int),
        leg=np.full(len(v), ""), source=np.full(len(v), "accel"),
    )
    d = fit.fit_dynamics([lab])
    M, M_out = fit.DYN_MAX_STEP, fit.DYN_EBRAKE_MAX_STEP
    assert d["max_step"] == M_out
    ps = np.asarray(d["p_step"])
    pr = np.asarray(d["p_regime"])
    assert ps.shape == (states.N_R, states.N_V + 1, 2 * M_out + 1)
    assert pr.shape == (states.N_R, states.N_V + 1, states.N_R)
    assert np.allclose(ps.sum(axis=2), 1.0, atol=1e-5)
    assert np.allclose(pr.sum(axis=2), 1.0, atol=1e-5)
    # Learned regimes stay within +-M; EBRAKE concentrates in -2.50..-1.00 m/s^2
    assert np.all(ps[:fit.N_LEARNED_R, :, :M_out - M] == 0.0)
    assert np.all(ps[:, :, M_out + M + 1:] == 0.0)
    assert np.all(ps[states.EBRAKE, :, :M_out - 4] > 0.0)
    assert np.all(ps[states.EBRAKE, :, M_out - 3:] == 0.0)
    # Rare entry from normal regimes, persistent stay in EBRAKE, never launched from rest
    assert np.allclose(pr[:fit.N_LEARNED_R, :, states.EBRAKE], fit.DYN_EBRAKE_ENTER, atol=1e-7)
    assert np.allclose(pr[states.EBRAKE, :, states.EBRAKE], fit.DYN_EBRAKE_STAY, atol=1e-6)
    assert d["p_launch"][states.EBRAKE] == 0.0


def test_ebrake_regime_tracks_sustained_ebrake_and_rejects_single_nudge():
    """Online forward filter tracks a sustained -1.8..-2.0 m/s^2 emergency brake to
    standstill via states.EBRAKE, while ignoring a 1-second -2.0 m/s^2 bump during cruise."""
    from labels.frames import FrameLabels
    from model import fit, infer

    # Fit realistic dynamics on synthetic accel / cruise / normal-braking rides
    v_tr = np.r_[np.zeros(10), np.linspace(0, 26, 40), np.full(40, 26.0), np.linspace(26, 0, 50), np.zeros(10)]
    lab = FrameLabels(
        v=v_tr, confident=np.ones(len(v_tr), bool), mode=np.where(v_tr > 0, 0, 1),
        on_train=np.ones(len(v_tr), int), phone=np.zeros(len(v_tr), int),
        leg=np.full(len(v_tr), ""), source=np.full(len(v_tr), "accel"),
    )
    dyn = fit.fit_dynamics([lab] * 10)
    p = {
        "dynamics": dyn,
        "dwell": {"1": 300.0, "2": 6.0, "3": 1200.0, "4": 8.0, "5": 300.0},
        "chime": {
            "open": {"in": [0.05, 0.25, 0.70], "out": [0.99, 0.008, 0.002]},
            "close": {"in": [0.05, 0.25, 0.70], "out": [0.99, 0.008, 0.002]},
        },
        "tone": None, "wheel": None,
        "level": {"rumble": None, "vib": None},
    }
    # Build a synthetic ride: door stop [0..10], depart at +0.8 m/s^2 to 24 m/s [10..40],
    # cruise [40..70] with a 1-second -2.0 m/s^2 bump at t=55, then ebrake at -1.9 m/s^2 [70..83] to rest [83..100].
    T = 100
    a_true = np.zeros(T)
    a_true[10:40] = 0.8
    a_true[55] = -2.0  # 1-second bump during cruise (true speed stays 24 m/s)
    a_true[70:82] = -1.9
    a_true[82] = -1.2
    acc = np.tile([0.0, 0.0, -1.0], (T, 1)).astype(np.float32)
    # acc_mid[t] = (acc[t] + acc[t+1]) / 2 gives a_along = -(acc_mid - g) * G . u
    # Set acc[t] = g - (a_true[t] / G) * e_x so step averages match a_true smoothly.
    acc[:, 0] = -(a_true / 9.80665).astype(np.float32)
    sway = np.zeros((T, 3, 3), np.float32)
    sway[12:83, 1, 1] = 0.04 ** 2  # lateral sway along y -> travel axis along x
    oc = np.zeros(T, np.float32); oc[1:5] = 0.9
    cc = np.zeros(T, np.float32); cc[5:9] = 0.9
    f_tone = np.arange(0.0, 200.0, 2.0)
    f_acc = np.arange(0.0, 50.0, 0.25)
    q_id = np.tile([0.0, 0.0, 0.0, 1.0], (T, 1)).astype(np.float32)
    f = {
        "open_chime": oc, "close_chime": cc,
        "tone_spec": np.zeros((T, len(f_tone)), np.float32), "tone_f": f_tone,
        "accel_spec": np.zeros((T, len(f_acc)), np.float32), "accel_f": f_acc,
        "_steady_tone_spec": np.zeros((T, len(f_tone)), np.float32),
        "_steady_accel_spec": np.zeros((T, len(f_acc)), np.float32),
        "rumble_db": np.full(T, -45.0, np.float32),
        "vib_db": np.full(T, -30.0, np.float32),
        "gyro_rms": np.full(T, -2.0, np.float32),
        "acc_frame": acc, "frame_q": q_id, "acc_live": acc, "live_q": q_id,
        "live_ok": np.ones(T, bool),
        "sway_cov_live": sway, "sway_cov_frame": sway,
    }
    res = infer.infer(p, f, use=("chime", "accel"))
    p_eb = states.regime_probs(res.alpha)[:, states.EBRAKE]
    # 1-second bump at t=55 is rejected as an outlier (does not drop speed or lock into EBRAKE)
    assert res.v_filt[58] > 22.0
    assert p_eb[56] < 0.5
    # Sustained emergency brake [70..83] enters EBRAKE and tracks down to standstill
    assert p_eb[74:81].min() > 0.9
    assert res.v_filt[84] < 1.0


def test_wheel_and_tone_power_gates():
    """wheel_ll is smoothly gated by vib_db (resting) and sway_db (held), and tone_ll is
    gated by relative rumble_db once RumbleLive / rumble_offset is known."""
    from model import infer

    # 1. wheel_ll power gate across resting (vib_db) and held (sway_db)
    T = 6
    f_acc = np.arange(0.0, 50.0, 0.25)
    wheel_table = [[round(-2.0 + 0.5 * z, 3) for z in range(len(comb.Z_EDGES) + 1)]
                   for _ in range(len(comb.V_EDGES) + 1)]
    p_w = {"wheel": {"ratios": [0.5], "llr": [wheel_table]}}
    spec = np.zeros((T, len(f_acc)), np.float32)
    spec[:, int(round(10.0 / 0.25))] = 20.0  # strong line at 20 m/s
    phone = np.array([0, 0, 0, 1, 1, 1], dtype=int)
    vib = np.array([-65.0, -55.0, -45.0, -65.0, -65.0, -65.0], np.float32)
    sw_db = np.array([-15.0, -15.0, -15.0, -45.0, -33.0, -20.0])
    cov = np.zeros((T, 3, 3), np.float32)
    cov[:, 0, 0] = cov[:, 1, 1] = cov[:, 2, 2] = (10.0 ** (sw_db / 10.0)) / 3.0
    f_w = {"_steady_accel_spec": spec, "accel_f": f_acc, "vib_db": vib, "sway_cov_live": cov}
    wl = emissions.wheel_ll(p_w, f_w, phone)
    # Resting: -65 dB -> 0, -55 dB -> 0.5x full, -45 dB -> 1.0x full
    assert np.all(wl[0] == 0.0)
    assert wl[2].max() > 1.0
    assert np.allclose(wl[1], 0.5 * wl[2], atol=1e-6)
    # Held: -45 dB sway -> 0, -33 dB -> 0.5x full, -20 dB -> 1.0x full (same raw spectrum)
    assert np.all(wl[3] == 0.0)
    assert np.allclose(wl[4], 0.5 * wl[5], atol=1e-6)
    assert np.allclose(wl[5], wl[2], atol=1e-6)

    # 2. tone_rumble_gate helper
    assert emissions.tone_rumble_gate(-55.0, -50.0) == 0.0
    assert np.isclose(emissions.tone_rumble_gate(-48.5, -50.0), 0.5)
    assert emissions.tone_rumble_gate(-44.0, -50.0) == 1.0
    assert emissions.tone_rumble_gate(float("nan"), -50.0) == 1.0

    # 3. End-to-end infer: after locking RumbleLive on a door cycle at -50 dB, a quiet
    # closed-door stand (-55 dB, -5 dB rel. OPEN) suppresses a planted 30 m/s tone line.
    T2 = 60
    f_tone = np.arange(0.0, 600.0, 2.0)
    tone_table = [[round(-2.0 + 0.5 * z, 3) for z in range(len(comb.Z_EDGES) + 1)]
                  for _ in range(len(comb.V_EDGES) + 1)]
    p2 = {
        "dynamics": _dynamics(),
        "dwell": {"1": 1200.0, "2": 6.0, "3": 1200.0, "4": 8.0, "5": 1200.0},
        "chime": {
            "open": {"in": [0.05, 0.25, 0.70], "out": [0.99, 0.008, 0.002]},
            "close": {"in": [0.05, 0.25, 0.70], "out": [0.99, 0.008, 0.002]},
        },
        "tone": {"ratios": [10.0], "llr": [tone_table]},
        "wheel": None,
        "level": {
            "rumble": {
                "knots": [0.0, 1.5, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0],
                "mean": [0.0, -2.5, 0.0, 2.0, 4.5, 6.5, 7.5, 8.5, 8.5],
                "stopped_mean": [-5.0, -3.0, 0.0, -1.0],
                "sd": 2.5, "weight": 0.07, "ar_phi": 0.7, "ar_sd": 1.5, "ar_weight": 0.35,
            },
            "vib": None,
        },
    }
    open_ch = np.zeros(T2, np.float32)
    close_ch = np.zeros(T2, np.float32)
    open_ch[2:9] = 0.9
    close_ch[36:44] = 0.9
    rmb = np.full(T2, -55.0, np.float32)  # quiet closed-door stand (-5 dB rel. OPEN)
    rmb[9:36] = -50.0                     # doors open (0 dB rel. OPEN)
    # Plant a strong bogus 300 Hz (= 30 m/s) tone during the quiet stand [46..58]
    ts = np.zeros((T2, len(f_tone)), np.float32)
    ts[46:58, int(round(300.0 / 2.0))] = 20.0
    q_id = np.tile([0.0, 0.0, 0.0, 1.0], (T2, 1)).astype(np.float32)
    acc = np.tile([0.0, 0.0, -1.0], (T2, 1)).astype(np.float32)
    f2 = {
        "open_chime": open_ch, "close_chime": close_ch,
        "tone_spec": ts, "tone_f": f_tone,
        "accel_spec": np.zeros((T2, len(f_acc)), np.float32), "accel_f": f_acc,
        "_steady_tone_spec": ts.copy(), "_steady_accel_spec": np.zeros((T2, len(f_acc)), np.float32),
        "rumble_db": rmb, "vib_db": np.full(T2, -66.0, np.float32),
        "gyro_rms": np.full(T2, -2.0, np.float32),
        "acc_frame": acc, "frame_q": q_id, "acc_live": acc, "live_q": q_id,
        "live_ok": np.ones(T2, bool),
    }
    for use in (("chime", "tone", "rumble", "accel"), ("chime", "tone", "rumble")):
        res = infer.infer(p2, f2, use=use)
        assert res.v_filt[46:58].max() < 0.5, use
        assert res.v[46:58].max() < 0.5, use


def test_causal_reprojection_refreshes_prefix_rumble_offset():
    """When RumbleLive's causal offset shifts after a quiet boarding, pending_at(t1)
    refreshes earlier prefix rumble emissions using the offset known at t1."""
    from model import along, infer

    rng = np.random.default_rng(31)
    T = 140
    f_tone = np.arange(0.0, 600.0, 2.0)
    f_acc = np.arange(0.0, 50.0, 0.25)
    tone_table = [[round(-2.0 + 0.5 * z, 3) for z in range(len(comb.Z_EDGES) + 1)]
                  for _ in range(len(comb.V_EDGES) + 1)]
    p = {
        "dynamics": _dynamics(),
        "dwell": {"1": 2.0, "2": 6.0, "3": 20.0, "4": 8.0, "5": 5.0},
        "chime": {
            "open": {"in": [0.05, 0.25, 0.70], "out": [0.99, 0.008, 0.002]},
            "close": {"in": [0.05, 0.25, 0.70], "out": [0.99, 0.008, 0.002]},
        },
        "tone": {"ratios": [10.0], "llr": [tone_table]},
        "wheel": None,
        "level": {
            "rumble": {
                "knots": [0.0, 1.5, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0],
                "mean": [0.0, -2.5, 0.0, 2.0, 4.5, 6.5, 7.5, 8.5, 8.5],
                "stopped_mean": [-5.0, -3.0, 0.0, -1.0],
                "sd": 2.0, "weight": 0.12, "ar_phi": 0.7, "ar_sd": 1.5, "ar_weight": 0.35,
            },
            "vib": None,
        },
    }
    dv = np.r_[np.zeros(20), np.full(20, 0.8), np.zeros(50), np.full(20, -0.8), np.zeros(30)]
    v = np.cumsum(dv)
    u3 = np.array([1.0, 0.0, 0.0])
    acc = np.tile([0.0, 0.0, -1.0], (T, 1)) - (dv[:, None] / along.G) * u3[None, :]
    acc += rng.normal(0.0, 0.002, acc.shape)
    open_ch = np.zeros(T, np.float32)
    close_ch = np.zeros(T, np.float32)
    open_ch[2:6] = 0.9
    close_ch[14:18] = 0.9
    open_ch[112:118] = 0.9
    # Strong tone only during late cruise [60..90] so RumbleLive learns the true -45 dB offset
    # by stop 1 (t1=118), after an artificially quiet boarding (-55 dB) at stop 0.
    ts = np.zeros((T, len(f_tone)), np.float32)
    ts[60:90, int(round(10.0 * 16.0 / 2.0))] = 20.0
    rmb = np.full(T, -45.0, np.float32)
    rmb[:20] = -55.0               # artificially quiet boarding
    rmb[20:40] = -42.0             # departure: looks loud (+13 dB) vs -55, moderate (+3 dB) vs -45
    rmb[40:90] = -45.0 + 5.0       # cruise at 16 m/s (mu ~ 5 dB) -> pulls offset toward -45 dB
    rmb[90:110] = -42.0
    rmb[110:] = -45.0
    q_id = np.tile([0.0, 0.0, 0.0, 1.0], (T, 1)).astype(np.float32)
    f = {
        "open_chime": open_ch, "close_chime": close_ch,
        "tone_spec": ts, "tone_f": f_tone,
        "accel_spec": np.zeros((T, len(f_acc)), np.float32), "accel_f": f_acc,
        "_steady_tone_spec": ts.copy(), "_steady_accel_spec": np.zeros((T, len(f_acc)), np.float32),
        "rumble_db": rmb, "vib_db": np.full(T, -50.0, np.float32),
        "gyro_rms": np.full(T, -2.0, np.float32),
        "acc_frame": acc.astype(np.float32), "frame_q": q_id,
        "acc_live": acc.astype(np.float32), "live_q": q_id,
        "live_ok": np.ones(T, bool),
    }
    res = infer.infer(p, f, use=("chime", "tone", "rumble", "accel"))
    # Offset shifted upward between early departure and stop 1
    assert res.rumble_offset_live[118] > res.rumble_offset_live[25] + 4.0
    pend = res.pending_at(118)
    assert pend is not None and pend.s_end == -1
    # Refreshed frame-0 emission in pend.b uses the updated stop-1 offset (~-45 dB),
    # differing from the initial stale emission in res.msgs.b[0] (which had no offset yet).
    assert not np.allclose(pend.b[0], res.msgs.b[0], atol=1e-3)
    # Causal: mutating rumble_db after t1=118 leaves pend bit-identical
    f_mut = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in f.items()}
    f_mut["rumble_db"][119:] = -10.0
    pend_mut = infer.infer(p, f_mut, use=("chime", "tone", "rumble", "accel")).pending_at(118)
    assert np.allclose(pend.alpha, pend_mut.alpha, atol=1e-12)
    assert np.allclose(pend.b, pend_mut.b, atol=1e-12)
