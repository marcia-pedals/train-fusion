"""The gyro frame (features/frames.py), vibration covariances, and the along-track
acceleration calibrator (model/along.py), on made-up motion."""

import numpy as np

from common.dsp import integrate_gyro, quat_conj, quat_mul, quat_rotate
from features import frames, motion
from model import along, states

FS = frames.IMU_FS


def _tumbling_phone(T, rng, still_s=40):
    """A phone that lies still, then is turned about every axis: its gyro readings [n, 3]
    and its attitude [n, 4] (phone axes -> the axes it started in)."""
    n = T * FS
    t = np.arange(n) / FS
    rate = np.stack([a * np.sin(2 * np.pi * f * t + p) for a, f, p in
                     zip((1.5, 1.0, 2.0), (0.31, 0.17, 0.23), rng.uniform(0, 6, 3))], axis=1)
    rate[:still_s * FS] = 0.0
    return rate, integrate_gyro(rate, FS)


def test_gyro_frame_undoes_the_phones_turning():
    rng = np.random.default_rng(0)
    T = 120
    rate, q = _tumbling_phone(T, rng)
    force = np.array([0.03, -0.05, -1.0])  # gravity and a steady pull, in the axes the phone started in
    reading = quat_rotate(quat_conj(q), force)  # what the accelerometer shows as the phone turns
    bias = np.array([0.004, -0.002, 0.003])
    acc_frame, frame_q = frames.gyro_frame(reading, rate + bias - frames.whole_bias(rate + bias), T)
    # in the phone's own axes the reading goes everywhere; in the gyro frame it stays put
    assert np.abs(reading[-FS:].mean(axis=0) - force).max() > 0.1
    assert np.abs(acc_frame - force).max() < 2e-3
    assert np.abs(quat_rotate(frame_q, reading[FS // 2::FS]) - force).max() < 2e-3


def test_sway_cov_extracts_lateral_axis_causally():
    """Lateral 1 Hz acceleration sway produces an anisotropic 3x3 covariance aligned with
    the lateral axis, rejects DC gravity, and is strictly causal."""
    T = 20
    n = T * FS
    t = np.arange(n) / FS
    # Train travels along x: lateral sway along y at 1.0 Hz
    a_fr = np.column_stack([
        np.zeros(n),
        0.02 * np.sin(2 * np.pi * 1.0 * t),  # 0.02 g (~0.2 m/s^2) lateral sway
        np.full(n, -1.0),  # DC gravity on z
    ])
    sway = frames.sway_cov(a_fr, T)
    assert sway.shape == (T, 3, 3)
    # Steady state (after ~3 s filter settling): sway power dominates on y
    assert sway[5:, 1, 1].mean() > 50 * sway[5:, 0, 0].mean()
    assert sway[5:, 1, 1].mean() > 50 * sway[5:, 2, 2].mean()
    # Strict causality: truncating future seconds leaves earlier covariances unchanged
    sway_short = frames.sway_cov(a_fr[:10 * FS], 10)
    assert np.array_equal(sway_short, sway[:10])


def test_horizontal_is_the_pull_across_gravity_whatever_the_frame():
    T = 900
    pull = np.zeros((T, 3))
    pull[100:130, 0] = 0.08  # g, along x
    pull[400:440, 0] = -0.06
    # the same readings in two frames, one tilted and turned against the other
    tilt = np.tile([[np.sin(0.4) * 0.6, np.sin(0.4) * 0.8, 0.0, np.cos(0.4)]], (T, 1))
    acc = pull + [0.0, 0.0, -1.0]
    h0 = motion.horizontal({"acc_frame": acc})["h"]
    h1 = motion.horizontal({"acc_frame": quat_rotate(tilt, acc)})["h"]
    size = np.linalg.norm(h0, axis=1)
    assert abs(size[100:130].mean() - 0.08 * motion.G) < 0.05  # BASE_S takes a little of it for gravity
    assert size[600:].max() < 0.05
    assert np.allclose(size, np.linalg.norm(h1, axis=1), atol=1e-6)


def test_zero_steps_where_the_phone_was_turned_over():
    rng = np.random.default_rng(4)
    T = 600
    y = np.where(np.arange(T) < 300, 0.0, 0.3) + 0.05 * rng.standard_normal(T)
    r = np.full(T, 0.05**2)
    stiff = along.smooth_walk(y, r, np.full(T, along.ZERO_WALK**2))
    q = np.full(T, along.ZERO_WALK**2)
    q[299] = 0.3**2  # turned over in that second
    stepped = along.smooth_walk(y, r, q)
    assert abs(stiff[290] - 0.0) > 0.05  # a stiff walk smears the step
    assert abs(stepped[290]) < 0.02 and abs(stepped[310] - 0.3) < 0.02


def test_turned_is_the_net_change_of_attitude():
    rate = np.zeros((3 * FS, 3))
    rate[FS // 2:FS + FS // 2, 2] = 0.5  # half a radian about z between the middles of seconds 0 and 1
    q = integrate_gyro(rate, FS)[FS // 2::FS]
    assert np.allclose(along.turned(q), [0.5, 0.0, 0.0], atol=1e-3)


def test_still_bias_is_the_gyros_reading_while_the_phone_has_been_still():
    rng = np.random.default_rng(6)
    T, start = 60, 20
    rate, _ = _tumbling_phone(T, rng, still_s=0)
    rate[start * FS:] = 0.0  # carried about, then put down
    true = np.array([0.004, -0.002, 0.003])
    bias, n_still = frames.still_bias(rate + true + rng.normal(0, 0.002, rate.shape))
    assert not bias[:(start + 1) * FS].any() and not n_still[:start + 1].any()  # nothing to go by yet
    assert np.abs(bias[(start + 5) * FS:] - true).max() < 5e-4
    assert n_still[-1] == T - start


def test_live_gyro_rate_rejects_os_bias_plateau_and_handling_lag():
    """A discrete OS calibration step (0.7 mrad/s plateau) is ignored, while raw gyro
    still tracks a sharp handling knock where OS rot lags."""
    T = 200
    n = T * FS
    true_bias = np.array([0.0012, -0.0005, -0.0003])
    true_rate = np.zeros((n, 3))
    t_knock = np.arange(2 * FS) / FS
    true_rate[30 * FS:32 * FS, 0] = 2.0 * np.sin(np.pi * t_knock)
    g = true_rate + true_bias

    rot = np.vstack([true_rate[:1], true_rate[:-1]]) * 0.95
    rot[50 * FS:170 * FS, 1] -= 0.0007

    out = frames.live_gyro_rate(g, rot)
    assert np.allclose(out[:2 * FS], rot[:2 * FS])
    assert np.abs(out[30 * FS:32 * FS] - true_rate[30 * FS:32 * FS]).max() < 1e-6
    assert np.abs(out[50 * FS:170 * FS] - true_rate[50 * FS:170 * FS]).max() < 1e-6


def test_live_gyro_rate_tracks_slow_thermal_drift():
    """Slow monotonic thermal drift (~1 mrad/s over 30 min) is tracked cleanly."""
    T = 1800
    n = T * FS
    t = np.arange(n) / FS
    drift = np.stack([0.001 * (t / T), -0.0006 * (t / T), np.zeros(n)], axis=1)
    true_bias = np.array([-0.003, 0.0005, -0.005]) + drift
    g = true_bias.copy()
    rot = np.zeros((n, 3))
    out = frames.live_gyro_rate(g, rot)
    assert np.abs(out[10 * FS:]).max() < 5e-5


def test_live_gyro_rate_skips_post_motion_transient_and_is_causal():
    """Requires two consecutive quiet seconds (skipping a 1 s post-handling filter tail)
    and is strictly prefix-invariant down to individual samples."""
    T = 40
    n = T * FS
    true_bias = np.array([-0.003, 0.0002, -0.0048])
    true_rate = np.zeros((n, 3))
    true_rate[:15 * FS, 0] = 1.0
    g = true_rate + true_bias
    rot = true_rate.copy()
    rot[15 * FS:16 * FS, 1] -= 0.0008

    full = frames.live_gyro_rate(g, rot)
    assert np.abs(full[17 * FS:]).max() < 1e-9
    for k in (150, 1550, 1650, 1750, 2500):
        assert np.array_equal(frames.live_gyro_rate(g[:k], rot[:k]), full[:k])


def test_gyro_ac_rms_invariant_to_dc_bias_and_steady_yaw():
    rng = np.random.default_rng(11)
    T = 12
    n = T * frames.IMU_FS
    jitter = rng.normal(0.0, 0.005, (n, 3))
    base = frames.gyro_ac_rms(jitter, T)
    bias = np.array([0.03, -0.025, 0.031])
    curve = np.array([0.0, 0.0, 0.04])
    assert np.allclose(frames.gyro_ac_rms(jitter + bias, T), base, atol=1e-6)
    assert np.allclose(frames.gyro_ac_rms(jitter + bias + curve, T), base, atol=1e-6)
    t = np.arange(n) / frames.IMU_FS
    amp = 0.2
    osc = np.c_[amp * np.sin(2 * np.pi * 3.0 * t), np.zeros(n), np.zeros(n)]
    expected = np.log10(amp / np.sqrt(2.0))
    assert np.allclose(frames.gyro_ac_rms(osc + bias, T)[1:], expected, atol=1e-4)
    rock = np.c_[0.05 * np.sin(2 * np.pi * 30.0 * t), np.zeros(n), np.zeros(n)]
    assert (frames.gyro_ac_rms(rock + bias, T) < -2.8).all()
    short = frames.gyro_ac_rms(jitter[:n - 37], T)
    assert short.shape == (T,) and np.all(np.isfinite(short))


def test_live_gyro_rate_ignores_single_frame_startup_spike():
    """A single noisy first quiet second (> LIVE_BIAS_JUMP off) must not lock out the bias
    tracker when subsequent quiet seconds settle on the true bias."""
    T = 40
    n = T * FS
    true_bias = np.array([-0.003, 0.0005, -0.005])
    g = np.tile(true_bias, (n, 1))
    rot = np.zeros((n, 3))
    rot[1 * FS:2 * FS, 1] -= 0.0006
    out = frames.live_gyro_rate(g, rot)
    assert np.abs(out[(frames.LIVE_BIAS_INIT + 2) * FS:]).max() < 1e-9


def test_live_gyro_rate_reanchors_after_stale_startup_and_rejects_midride_plateau():
    """If OS rot starts with a stale bias (> LIVE_BIAS_JUMP off) and later recalibrates to
    the true bias, self-verified resting seconds re-anchor the tracked bias; a subsequent
    long false OS bias plateau (e.g. +10 mrad/s for 60 s) is still rejected."""
    T = 160
    n = T * FS
    true_bias = np.array([0.0006, 0.0019, 0.0023])
    g = np.tile(true_bias, (n, 1))
    rot = np.zeros((n, 3))
    rot[:30 * FS, 0] = -0.0020
    rot[80 * FS:140 * FS, 1] = -0.0100

    out = frames.live_gyro_rate(g, rot)
    assert np.abs(out[(30 + frames.LIVE_BIAS_INIT + 2) * FS:80 * FS]).max() < 1e-9
    assert np.abs(out[80 * FS:]).max() < 1e-9


def _two_leg_ride(rng, tilt=(0.02, -0.03), heading=2.3):
    """Two-leg ride: stand (doors open/close), accelerate, cruise, brake, twice over.
    Returns `(dv [T], v [T], acc [T + 1, 3], open_ch, close_ch, u3_true)`."""
    leg = np.r_[np.zeros(25), np.full(25, 0.8), np.zeros(45), np.full(33, -0.6), np.zeros(12)]
    dv = np.r_[leg, leg, np.zeros(10)]
    T = len(dv)
    v = np.zeros(T)
    for t in range(T - 1):
        v[t + 1] = max(v[t] + dv[t], 0.0)
    u3 = np.array([np.cos(heading), np.sin(heading), 0.0])  # forward heading in gyro frame
    # Accelerating forward produces -u3 specific force in the horizontal plane
    h = -dv[:, None] * u3[:2] + rng.normal(0, 0.01, (T, 2))
    g_true = np.array([tilt[0], tilt[1], -1.0])
    acc = np.c_[h / along.G, np.zeros(T)] + g_true
    open_ch = np.zeros(T)
    close_ch = np.zeros(T)
    for base in (0, len(leg), 2 * len(leg)):
        if base + 15 < T:
            open_ch[base + 2:base + 5] = 0.8
            close_ch[base + 14:base + 17] = 0.8
    return dv, v, np.r_[acc, acc[-1:]], open_ch, close_ch, u3


def _sway_cov_for_heading(u3, moving):
    """Build synthetic 3x3 lateral sway covariance."""
    c3 = np.array([-u3[1], u3[0], 0.0])
    sway_on = 0.04 ** 2 * np.outer(c3, c3) + 0.005 ** 2 * np.outer(u3, u3)
    return np.where(moving[:, None, None], sway_on, 0.0)


def test_live_locks_from_calm_stop0_departure_and_reads_braking():
    """A calm chime Stop 0 pins gravity (removing tilt), the departure burst locks the
    heading and sign on Leg 1, and braking reads to within one grid step."""
    rng = np.random.default_rng(7)
    dv, v, acc, open_ch, close_ch, u3_true = _two_leg_ride(rng)
    T = len(dv)
    C3_a = _sway_cov_for_heading(u3_true, v > 3.0)
    oc2, cc2 = along.chime_flags(open_ch, close_ch)
    grid = np.round(np.arange(-1.5, 1.51, 0.1), 2)
    live = along.Live(grid, acc[0], (0.05, 1.0))
    factors = np.zeros((T, len(grid)))
    for t in range(T):
        factors[t], _ = live.step(
            t, (acc[t] + acc[t + 1]) * 0.5, acc[t], C3_a[t],
            0.006, 0.0, 0, 0, None, bool(oc2[t]), bool(cc2[t]),
            t >= 2, float(v[t]), float(v[t] > 0.5),
        )
    assert live.locked
    assert float(live.u_frame @ u3_true) > 0.99
    # Gravity tilt is pinned accurately
    assert np.abs(live.g_hat[:2] - np.array([0.02, -0.03])).max() < 2e-3
    # Braking on Leg 1 and Leg 2 reads to within one grid step
    for sl in (slice(100, 125), slice(240, 265)):
        assert np.abs(grid[factors[sl].argmax(axis=1)] - dv[sl]).max() <= 0.1 + 1e-9


def test_live_finds_axis_from_vibration_and_sign_from_stop1_braking():
    """Even with handled boarding (no calm Stop 0, so no departure burst), sway
    vibrations lock the unsigned axis on Leg 1 and Stop 1 braking settles the forward sign."""
    rng = np.random.default_rng(8)
    dv, v, acc, open_ch, close_ch, u3_true = _two_leg_ride(rng, tilt=(0.0, 0.0), heading=1.2)
    T = len(dv)
    C3_a = _sway_cov_for_heading(u3_true, v > 3.0)
    oc2, cc2 = along.chime_flags(open_ch, close_ch)
    grid = np.round(np.arange(-1.5, 1.51, 0.1), 2)
    live = along.Live(grid, acc[0], (0.05, 1.0))
    factors = np.zeros((T, len(grid)))
    for t in range(T):
        # Handled during Stop 0 + Leg 1 departure, then resting for Leg 1 cruise + Stop 1 + Leg 2
        handled = t < 55
        pstate = 2 if handled else 0
        pstate_prev = 2 if (t > 0 and t - 1 < 55) else pstate
        turning = 0.8 if handled else 0.006
        factors[t], _ = live.step(
            t, (acc[t] + acc[t + 1]) * 0.5, acc[t], C3_a[t],
            turning, 0.0, pstate, pstate_prev, None, bool(oc2[t]), bool(cc2[t]),
            t >= 2, float(v[t]), float(v[t] > 0.5),
        )
        if t == 90:
            # Mid-Leg-1: unsigned vibration axis is locked onto +/- u3_true, sign not yet known
            assert live.u_nem is not None
            assert abs(float(live.u_nem_frame @ u3_true)) > 0.99
            assert not live.locked
    # After Stop 1 braking, signed heading is locked onto +u3_true and Leg 2 reads cleanly
    assert live.locked
    assert float(live.u_frame @ u3_true) > 0.99
    assert np.abs(grid[factors[240:265].argmax(axis=1)] - dv[240:265]).max() <= 0.1 + 1e-9


def test_live_rotates_heading_through_resting_curve():
    """With a resting phone (`dq` giving the track's yaw rate), a train pulls away, runs
    through a 57-deg curve at steady speed, and brakes: the heading turns with the track,
    sideways acceleration does not read as braking, and post-curve braking reads at full size."""
    rng = np.random.default_rng(9)
    grid = np.round(np.arange(-1.5, 1.51, 0.1), 2)
    dv = np.r_[np.zeros(20), np.full(30, 0.8), np.zeros(60), np.full(30, -0.6)]
    T = len(dv)
    w = np.r_[np.zeros(55), np.full(50, 0.02), np.zeros(35)]  # 57 degrees total turn
    th = 2.3 + np.cumsum(w)
    v = np.cumsum(dv)
    u = np.c_[np.cos(th), np.sin(th)]
    across = np.c_[-np.sin(th), np.cos(th)]
    h = -dv[:, None] * u - (0.85 * v * w)[:, None] * across + rng.normal(0, 0.01, (T, 2))
    acc = np.c_[h / along.G, -np.ones(T)]
    acc = np.r_[acc, acc[-1:]]
    open_ch = np.zeros(T); close_ch = np.zeros(T)
    open_ch[2:5] = 0.8; close_ch[14:17] = 0.8
    oc2, cc2 = along.chime_flags(open_ch, close_ch)
    z3 = np.zeros((3, 3))

    live = along.Live(grid, acc[0], (0.05, 1.0))
    read = np.zeros(T)
    for t in range(T):
        dq = np.array([0.0, 0.0, np.sin(w[t] / 2), np.cos(w[t] / 2)])
        fac, _ = live.step(
            t, (acc[t] + acc[t + 1]) * 0.5, acc[t], z3, 0.006, 0.0, 0, 0,
            dq if t > 0 else None, bool(oc2[t]), bool(cc2[t]),
            t >= 2, float(v[t]), float(v[t] > 0.5),
        )
        read[t] = grid[fac.argmax()]
        if t == 109:
            assert live.locked
            assert float(live.u_frame[:2] @ u[t]) > 0.99
    # Curve stays near dv = 0 (no fake braking) and post-curve braking reads at full size
    assert np.abs(read[60:105]).max() <= 0.1 + 1e-9
    assert np.abs(read[112:135] - dv[112:135]).max() <= 0.1 + 1e-9


def test_live_all_dv_false_matches_full_grid():
    rng = np.random.default_rng(10)
    grid = np.r_[np.arange(-10.0, -2.5, 0.5), np.round(np.arange(-2.5, 1.51, 0.25), 2)]
    real = (grid >= -along.MAX_BRAKE_DV) & (grid <= along.MAX_DV)
    ring = (grid >= -along.RING_MAX_BRAKE_DV) & (grid <= along.MAX_DV)
    acc = np.c_[rng.normal(0, 0.25, (41, 2)), -np.ones(41)]
    z3 = np.zeros((3, 3))
    a = along.Live(grid, acc[0], (0.05, 1.0))
    b = along.Live(grid, acc[0], (0.05, 1.0))
    for t in range(40):
        # Lock both partway through to cover both ring and 1-D single factor branches
        if t == 20:
            a.g_pinned = b.g_pinned = True
            a.early_vec = np.array([2.0, 0.0])
            b.early_vec = np.array([2.0, 0.0])
        fa, _ = a.step(t, (acc[t] + acc[t + 1]) * 0.5, acc[t], z3, 0.2, 0.05, 1, 1,
                       None, False, False, True, 15.0, 1.0, all_dv=True)
        fb, _ = b.step(t, (acc[t] + acc[t + 1]) * 0.5, acc[t], z3, 0.2, 0.05, 1, 1,
                       None, False, False, True, 15.0, 1.0, all_dv=False)
        m = real if a.locked else ring
        assert np.allclose(fa[m] / fa[m].max(), fb[m] / fb[m].max(), atol=1e-12)
        assert np.allclose(a.g_hat, b.g_hat, atol=1e-12) and a.P == b.P


def test_live_preserves_heading_during_long_stand():
    """Once locked, a 3-minute station stop with doors open keeps the heading locked."""
    rng = np.random.default_rng(13)
    dv, v, acc, open_ch, close_ch, u3_true = _two_leg_ride(rng)
    C3_a = _sway_cov_for_heading(u3_true, v > 3.0)
    oc2, cc2 = along.chime_flags(open_ch, close_ch)
    grid = np.round(np.arange(-1.5, 1.51, 0.1), 2)
    live = along.Live(grid, acc[0], (0.05, 1.0))
    for t in range(55):
        live.step(t, (acc[t] + acc[t + 1]) * 0.5, acc[t], C3_a[t],
                  0.006, 0.0, 0, 0, None, bool(oc2[t]), bool(cc2[t]),
                  t >= 2, float(v[t]), float(v[t] > 0.5))
    assert live.locked
    u_before = live.u_frame.copy()
    z3 = np.zeros((3, 3))
    for k in range(180):
        live.step(55 + k, acc[0], acc[0], z3, 0.006, 0.0, 0, 0, None,
                  k < 3, False, True, 0.0, 0.0)
    assert live.locked
    assert float(live.u_frame @ u_before) > 0.99


def test_live_update_cruise_requires_confirmed_spectral_peak():
    """update_cruise() pulls drifted gravity back along u only when emissions show a clear
    spectral peak near current speed (b_max >= 3 * b_med and |v_peak - v_t| <= 3 m/s)."""
    grid = np.round(np.arange(-1.5, 1.51, 0.1), 2)
    live = along.Live(grid, np.array([0.0, 0.0, -1.0]), (0.05, 1.0))
    live.seen_first_stop = True
    live.g_pinned = True
    live.P = 0.25 ** 2
    live.early_vec = np.array([3.0, 0.0])
    z3 = np.zeros((3, 3))
    # Plant a 0.35 m/s^2 along-track gravity error so acc reads a_along = +0.35 while train cruises (dv = 0)
    live.step(0, np.array([0.0, 0.0, -1.0]), np.array([0.0, 0.0, -1.0]), z3,
              0.006, 0.0, 0, 0, None, False, False, True, 20.0, 1.0)
    u3 = live.u_frame.copy()
    acc_drift = np.array([0.0, 0.0, -1.0]) - (0.35 / along.G) * u3
    live.step(1, acc_drift, acc_drift, z3, 0.006, 0.0, 0, 0, None,
              False, False, True, 20.0, 1.0)
    assert abs(live._last_a - 0.35) < 0.02

    fast_mask = states.V >= along.FAST_V
    k_20 = states.moving(states.COASTING, int(round(20.0 / states.DV)) - 1)
    al = np.zeros(states.N); al[k_20] = 1.0

    # 1. Flat emission (no spectral peak) -> must NOT move g_hat
    g_before = live.g_hat.copy()
    b_flat = np.ones(states.N)
    live.update_cruise(al, al, b_flat, 0.006, fast_mask, states.V, states.N_STOPPED)
    assert np.array_equal(live.g_hat, g_before)

    # 2. Spectral peak far from v_t (at 30 m/s) -> must NOT move g_hat
    b_far = np.ones(states.N)
    b_far[states.moving(states.COASTING, int(round(30.0 / states.DV)) - 1)] = 10.0
    live.update_cruise(al, al, b_far, 0.006, fast_mask, states.V, states.N_STOPPED)
    assert np.array_equal(live.g_hat, g_before)

    # 3. Confirmed peak near v_t (at 20 m/s, 10x median) -> moves g_hat toward acc_drift
    b_ok = np.ones(states.N)
    b_ok[k_20] = 10.0
    live.update_cruise(al, al, b_ok, 0.006, fast_mask, states.V, states.N_STOPPED)
    err_before = abs(float(((acc_drift - g_before) * along.G) @ u3))
    err_after = abs(float(((acc_drift - live.g_hat) * along.G) @ u3))
    assert err_after < err_before - 0.1


def test_fill_heading_3d_and_smooth_along_recover_drift_and_sign():
    """fill_heading_3d back-rotates pre-lock headings through resting curves, and
    smooth_along flips an inverted unsigned axis and removes slow gravity drift."""
    rng = np.random.default_rng(14)
    T = 180
    dv = np.zeros(T)
    dv[20:45] = 0.7
    dv[110:140] = -0.583333
    v = np.zeros(T)
    for t in range(T - 1):
        v[t + 1] = max(v[t] + dv[t], 0.0)
    # 20 s resting curve mid-leg
    w = np.zeros(T - 1)
    w[65:85] = 0.025
    th = np.r_[0.5, 0.5 + np.cumsum(w)]
    u_true = np.column_stack([np.cos(th), np.sin(th), np.zeros(T)])
    fq = np.column_stack([np.zeros(T), np.zeros(T), np.sin(th / 2), np.cos(th / 2)])
    dq = quat_mul(fq[1:], quat_conj(fq[:-1]))

    # Provide only a single LATE heading with the WRONG sign (simulating unsigned Leg-1 axis)
    u3_in = np.full((T, 3), np.nan)
    u3_in[100:] = -u_true[100:]
    u3_filled = along.fill_heading_3d(u3_in, np.zeros(T, int), dq)
    assert np.all(np.isfinite(u3_filled))
    # Back-filled pre-curve heading matches -u_true[0]
    assert float(u3_filled[0] @ -u_true[0]) > 0.999

    # Add slow gravity drift across the leg; anchor stops at [0..15] and [148..179]
    drift = np.column_stack([0.0004 * np.arange(T), -0.0003 * np.arange(T), np.zeros(T)])
    acc = np.column_stack([np.zeros(T), np.zeros(T), -np.ones(T)]) + drift - (dv[:, None] / along.G) * u_true
    acc += rng.normal(0.0, 0.002, acc.shape)
    is_stop = (np.arange(T) < 15) | (np.arange(T) >= 148)
    turning = np.full(T, 0.006)
    turn = along.turned(fq)

    a_sm, sd_sm, u3_signed, _ = along.smooth_along(
        acc, turning, turning, turn, is_stop, u3_filled,
        v, np.full(T, 0.5), (v > 3.0).astype(float),
        sign_threshold=0.0,
    )
    # Inverted axis was flipped to +u_true and smoothed accel tracks true dv closely
    assert (u3_signed * u_true).sum(axis=1).min() > 0.999
    assert np.abs(a_sm[:-1] - dv[:-1]).mean() < 0.04
    assert np.all(sd_sm >= along.ACCEL_SD)


def test_live_dep_burst_does_not_freeze_sway_updates():
    """If the departure-burst window exits early (e.g. leg_turn_sum or P crosses its gate
    while 1 <= dep_burst_s <= 8), dep_burst_s must still advance past 8 so nematic sway
    updates resume and track a curve on the rest of the leg."""
    grid = np.round(np.arange(-1.5, 1.51, 0.1), 2)
    g0 = np.array([0.0, 0.0, -1.0])
    live = along.Live(grid, g0, (0.05, 1.0))
    z3 = np.zeros((3, 3))

    # Pin gravity at a calm chime stop and seed an initial heading along +x
    for t in range(5):
        live.step(t, g0, g0, z3, 0.05, 0.0, 1, 1, None,
                  t >= 1, False, True, 0.0, 0.0)
    live.u_nem = np.array([1.0, 0.0])
    live.nem = np.array([10.0, 0.0])
    live.nem_w = 10.0
    live.s_score = 3.0

    # Start a departure burst (2 consecutive accel frames -> dep_burst_s = 1), then turn > 0.4 rad
    # on frame 8 so the departure-burst gate turns False while dep_burst_s is still < 8.
    acc_dep = g0 - np.array([0.6 / along.G, 0.0, 0.0])
    for t in range(5, 10):
        turn = 0.45 if t == 8 else 0.02
        live.step(t, acc_dep, acc_dep, z3, 0.05, turn, 1, 1, None,
                  False, False, True, 2.0, 0.8)
    assert live.dep_burst_s > 0

    # Cruise along a new 60-deg curved heading with lateral sway for 40 s (held phone)
    u_new = np.array([np.cos(np.radians(60.0)), np.sin(np.radians(60.0)), 0.0])
    C3_a = _sway_cov_for_heading(u_new, np.ones(40, bool))
    for k in range(40):
        live.step(10 + k, g0, g0, C3_a[k], 0.08, 0.02, 1, 1, None,
                  False, False, True, 25.0, 1.0)
    assert live.dep_burst_s > 8
    # Heading must have rotated toward the new 60-deg track direction rather than freezing at 0 deg
    assert abs(float(live.u_nem_frame @ u_new)) > 0.90


def test_yaw_rate_uses_bias_corrected_frame_and_preserves_short_curve_stretch():
    """A short resting stretch sitting entirely on a steady curve must preserve its turn rate
    (not have it subtracted away as a per-stretch median) and respect live_ok causally."""
    T = 50
    w_true = 0.02  # rad/s left turn about +z (up)
    rate = np.zeros((T * FS, 3))
    rate[:, 2] = w_true
    q = integrate_gyro(rate, FS)[FS // 2::FS]
    acc = np.tile([0.0, 0.0, -1.0], (T, 1))
    live_ok = np.arange(T) >= 10
    p_rest = np.ones(T)
    p_rest[:5] = 0.0
    p_rest[45:] = 0.0
    f = {
        "frame_q": q, "acc_frame": acc,
        "live_q": q, "acc_live": acc, "live_ok": live_ok,
        "gyro_mean": np.tile([0.0, 0.0, w_true], (T, 1)),
        "acc_mean": acc,
    }
    y_off = motion.yaw_rate(f, p_rest, causal=False)
    y_live = motion.yaw_rate(f, p_rest, causal=True)
    # Offline: valid on [5 + EDGE_S .. 45 - EDGE_S) with exact +0.02 rad/s turn
    assert np.isnan(y_off[:5 + motion.EDGE_S]).all()
    assert np.isnan(y_off[45 - motion.EDGE_S:]).all()
    assert np.allclose(y_off[5 + motion.EDGE_S:45 - motion.EDGE_S], w_true, atol=1e-4)
    # Causal: also masks out live_ok=False frames [0..9] + EDGE_S
    assert np.isnan(y_live[:10 + motion.EDGE_S]).all()
    assert np.allclose(y_live[10 + motion.EDGE_S:45 - motion.EDGE_S], w_true, atol=1e-4)


def _iso_cov(db_vals: np.ndarray) -> np.ndarray:
    """Isotropic [T, 3, 3] sway covariance with trace = 10^(db/10)."""
    tr = 10.0 ** (np.asarray(db_vals, dtype=float) / 10.0)
    c = np.zeros((len(tr), 3, 3), dtype=np.float32)
    c[:, 0, 0] = c[:, 1, 1] = c[:, 2, 2] = tr / 3.0
    return c


def test_still_hold_mask_gates_and_smooth_along_removes_hold_drift():
    """still_hold_mask accepts only long calm stopped stands corroborated by low high-pass
    sway (trimming both edges) and rejects moving, high-sway, short, or handled spans;
    passing it to smooth_along removes gravity drift across a long mid-leg hold."""
    T = 120
    is_stop = np.zeros(T, bool)
    is_stop[:10] = True
    p_stopped = np.zeros(T)
    v = np.full(T, 15.0)
    v_sd = np.full(T, 0.2)
    phone = np.zeros(T, int)
    turning = np.full(T, 0.01)
    sway_db = np.full(T, -18.0)

    # [20..50): valid 30 s resting stopped hold -> trimmed to [25..45)
    p_stopped[20:50] = 0.99
    v[20:50] = 0.0
    sway_db[20:50] = -48.0
    # [55..65): too short (10 s < HOLD_ANCHOR_MIN_S) -> rejected
    p_stopped[55:65] = 0.99
    v[55:65] = 0.0
    sway_db[55:65] = -48.0
    # [70..90): high sway (-20 dB, moving carbody) despite p_stopped & v=0 -> rejected
    p_stopped[70:90] = 0.99
    v[70:90] = 0.0
    sway_db[70:90] = -20.0
    # [95..115): low p_stopped despite low sway & v=0 -> rejected
    v[95:115] = 0.0
    sway_db[95:115] = -48.0

    mask = along.still_hold_mask(is_stop, p_stopped, v, v_sd, _iso_cov(sway_db), phone, turning)
    expected = np.zeros(T, bool)
    expected[25:45] = True
    assert np.array_equal(mask, expected)

    # Handled phone (phone=2) is also rejected even if quiet
    phone_h = phone.copy()
    phone_h[20:50] = 2
    assert not along.still_hold_mask(is_stop, p_stopped, v, v_sd, _iso_cov(sway_db), phone_h, turning).any()

    # smooth_along with still_hold removes a large mid-leg gravity drift during the hold
    N = 400
    is_stop_2 = (np.arange(N) < 10) | (np.arange(N) >= 390)
    u3 = np.tile([1.0, 0.0, 0.0], (N, 1))
    # Step/bump of +0.04 g (~+0.39 m/s^2) centered on a 200 s mid-leg hold [100..300)
    drift_x = 0.04 * np.exp(-0.5 * ((np.arange(N) - 200.0) / 60.0) ** 2)
    acc = np.column_stack([drift_x, np.zeros(N), -np.ones(N)])
    turn_2 = np.full(N, 0.005)
    v_2 = np.where((np.arange(N) >= 100) & (np.arange(N) < 300), 0.0, 0.0)
    hold_2 = (np.arange(N) >= 105) & (np.arange(N) < 295)

    a_no, _, _, _ = along.smooth_along(acc, turn_2, turn_2, np.zeros(N), is_stop_2, u3,
                                       v_2, np.full(N, 0.2), np.zeros(N))
    a_yes, _, _, _ = along.smooth_along(acc, turn_2, turn_2, np.zeros(N), is_stop_2, u3,
                                        v_2, np.full(N, 0.2), np.zeros(N), still_hold=hold_2)
    assert np.abs(a_no[120:280]).mean() > 0.15
    assert np.abs(a_yes[120:280]).mean() < 0.02


def test_live_scores_emergency_braking_asymmetric_range():
    """Live.real_idx admits emergency braking down to -MAX_BRAKE_DV while keeping positive
    steps capped at +MAX_DV, so a -2.0 m/s^2 brake peaks at dv = -2.0 instead of flat-lining."""
    grid = np.round(np.arange(-3.0, 2.51, 0.25), 2)
    g0 = np.array([0.0, 0.0, -1.0])
    live = along.Live(grid, g0, (0.05, 1.0))
    assert grid[live.real_idx].min() == -along.MAX_BRAKE_DV
    assert grid[live.real_idx].max() == along.MAX_DV

    # Lock heading along e1 and apply a -2.0 m/s^2 emergency brake
    live.seen_first_stop = True
    live.g_pinned = True
    live.P = 0.03 ** 2
    live.u_nem = np.array([1.0, 0.0])
    live.s_score = 3.0
    e1 = np.array([live._e1x, live._e1y, live._e1z])
    acc_ebrake = g0 - (-2.0 / along.G) * e1
    fac, _ = live.step(10, acc_ebrake, acc_ebrake, np.zeros((3, 3)), 0.01, 0.0, 0, 0,
                       None, False, False, True, 20.0, 1.0, all_dv=False)
    assert grid[int(np.argmax(fac))] == -2.0
    assert fac[grid == -2.0][0] > 100.0 * fac[grid == 0.0][0]


def test_unlocked_ring_caps_braking():
    """Before lock, the 2-D ring caps braking at -RING_MAX_BRAKE_DV so a large
    uncalibrated tilt never peaks in the EBRAKE range."""
    grid = np.round(np.arange(-3.0, 2.51, 0.25), 2)
    g0 = np.array([0.0, 0.0, -1.0])
    live = along.Live(grid, g0, (0.05, 1.0))
    assert grid[live.ring_idx].min() == -along.RING_MAX_BRAKE_DV
    assert grid[live.ring_idx].max() == along.MAX_DV

    # Unlocked phone with 2.2 m/s^2 uncalibrated tilt: ebrake steps stay at outlier floor
    acc_tilt = g0 + np.array([2.2 / along.G, 0.0, 0.0])
    fac_ring, _ = live.step(10, acc_tilt, acc_tilt, np.zeros((3, 3)), 0.01, 0.0, 1, 1,
                            None, False, False, True, 20.0, 1.0, all_dv=False)
    assert not live.locked
    assert fac_ring[grid == -1.5][0] == fac_ring[grid == -2.0][0] == fac_ring[grid == -2.5][0]


def test_smooth_along_linear_drift_with_phone_flip_and_posterior_sd():
    """A mid-leg phone flip with no actual gravity jump must not dump linear gyro drift
    into a fake step in g_sm, while real turn-induced steps are still absorbed by b_res
    and sd_sm widens with b_res's posterior uncertainty."""
    N = 320
    t = np.arange(N, dtype=float)
    is_stop = (t < 10) | (t >= 310)
    u3 = np.tile([1.0, 0.0, 0.0], (N, 1))
    turning = np.full(N, 0.02)
    turn = np.zeros(N)
    turn[60] = 2.0  # 115-degree phone flip early in the leg
    v = np.where(is_stop, 0.0, 10.0)
    v_sd = np.full(N, 0.5)
    p_mov = np.where(is_stop, 0.0, 1.0)

    # Case 1: purely linear 0.5 m/s^2 gravity drift across the leg, NO actual step at t=60
    drift_x = (0.5 / along.G) * (t / (N - 1))
    acc_lin = np.column_stack([drift_x, np.zeros(N), -np.ones(N)])
    a_lin, sd_lin, _, _ = along.smooth_along(acc_lin, turning, turning, turn, is_stop, u3, v, v_sd, p_mov)
    assert np.abs(a_lin[65:200]).mean() < 0.02
    assert sd_lin[61] > sd_lin[5] + 0.005

    # When speed is uncertain (no fast_ok mid-leg anchors), p_res widens sd_sm substantially across the turn
    _, sd_unc, _, _ = along.smooth_along(acc_lin, turning, turning, turn, is_stop, u3, v, np.full(N, 5.0), p_mov)
    assert sd_unc[61] > sd_unc[5] + 0.02

    # Case 2: real +0.3 m/s^2 step at the phone flip is still removed by b_res
    step_x = np.where(t >= 60, 0.3 / along.G, 0.0)
    acc_step = np.column_stack([step_x, np.zeros(N), -np.ones(N)])
    a_step, _, _, _ = along.smooth_along(acc_step, turning, turning, turn, is_stop, u3, v, v_sd, p_mov)
    assert np.abs(a_step[100:250]).mean() < 0.04
