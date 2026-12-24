"""The gyro frame (features/frames.py) and the along-track acceleration read in it
(features/motion.py horizontal(), model/along.py), on made-up motion."""

import numpy as np

from common.dsp import integrate_gyro, quat_conj, quat_rotate
from features import frames, motion
from model import along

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


def test_horizontal_is_the_pull_across_gravity_whatever_the_frame():
    rng = np.random.default_rng(1)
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


def _ride(T, rng):
    """Speed changes of a few made-up legs: pull away, cruise, brake, stand."""
    dv = np.zeros(T)
    for t0 in range(60, T - 200, 240):
        dv[t0:t0 + 25] = 0.9
        dv[t0 + 100:t0 + 130] = -0.75
    return dv + 0.02 * rng.standard_normal(T)


def test_estimate_finds_the_direction_and_a_drifting_zero():
    rng = np.random.default_rng(2)
    T = 1500
    dv = _ride(T, rng)
    u = np.array([np.cos(2.0), np.sin(2.0)])
    zero = np.stack([0.2 + 0.1 * np.sin(np.arange(T) / 300), -0.1 + 0.0001 * np.arange(T)], axis=1)
    h = -np.outer(dv, u) + zero + 0.03 * rng.standard_normal((T, 2))
    turning, turn = np.full(T, 0.01), np.zeros(T)
    believed = dv + 0.1 * rng.standard_normal(T)  # the model's first pass: about right
    al = along.estimate(h, turning, turn, believed)
    al = along.estimate(h, turning, turn, believed, al.zero)
    assert al.used[:-1].all() and not al.used[-1]
    assert np.abs(al.gain - 1).max() < 0.1
    assert (al.u @ u).min() > 0.99
    assert np.abs(al.zero - zero).max() < 0.05
    assert np.abs(al.a - dv).std() < 0.06


def test_estimate_ignores_jumps_of_the_belief():
    """Before the first door chime the belief follows platform noise and jumps by tens of
    m/s; those seconds must not flatten the direction's fit for the minutes around them."""
    rng = np.random.default_rng(3)
    T = 900
    dv = _ride(T, rng)
    h = -np.outer(dv, [1.0, 0.0]) + 0.03 * rng.standard_normal((T, 2))
    believed = dv.copy()
    believed[[10, 20, 30, 40]] = [30.0, -25.0, 28.0, -33.0]
    al = along.estimate(h, np.full(T, 0.01), np.zeros(T), believed)
    assert np.abs(al.gain - 1).max() < 0.1 and al.used[:-1].all()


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
    # Phone sits quiet, then gets a sharp handling knock at t=30..32, then sits quiet during a 120 s OS bias step.
    true_rate = np.zeros((n, 3))
    t_knock = np.arange(2 * FS) / FS
    true_rate[30 * FS:32 * FS, 0] = 2.0 * np.sin(np.pi * t_knock)
    g = true_rate + true_bias

    # OS rot lags raw gyro by 1 sample (10 ms) and loses amplitude on the knock, then suffers a +0.7 mrad/s plateau.
    rot = np.vstack([true_rate[:1], true_rate[:-1]]) * 0.95
    rot[50 * FS:170 * FS, 1] -= 0.0007  # implies OS bias jumped +0.7 mrad/s

    out = frames.live_gyro_rate(g, rot)
    # Before the second quiet second completes (t < 2), falls back to rot
    assert np.allclose(out[:2 * FS], rot[:2 * FS])
    # During the knock, raw gyro is integrated without OS lag/attenuation
    assert np.abs(out[30 * FS:32 * FS] - true_rate[30 * FS:32 * FS]).max() < 1e-6
    # During the 120 s OS bias plateau, the tracked bias ignores the 0.7 mrad/s step
    assert np.abs(out[50 * FS:170 * FS] - true_rate[50 * FS:170 * FS]).max() < 1e-6


def test_live_gyro_rate_tracks_slow_thermal_drift():
    """Slow monotonic thermal drift (~1 mrad/s over 30 min) is tracked cleanly."""
    T = 1800
    n = T * FS
    t = np.arange(n) / FS
    drift = np.stack([0.001 * (t / T), -0.0006 * (t / T), np.zeros(n)], axis=1)
    true_bias = np.array([-0.003, 0.0005, -0.005]) + drift
    g = true_bias.copy()
    rot = np.zeros((n, 3))  # OS accurately removes the drifting bias when quiet
    out = frames.live_gyro_rate(g, rot)
    # After initialisation, residual rate error stays tiny (< 5e-5 rad/s) across the entire drift
    assert np.abs(out[10 * FS:]).max() < 5e-5


def test_live_gyro_rate_skips_post_motion_transient_and_is_causal():
    """Requires two consecutive quiet seconds (skipping a 1 s post-handling filter tail)
    and is strictly prefix-invariant down to individual samples."""
    T = 40
    n = T * FS
    true_bias = np.array([-0.003, 0.0002, -0.0048])
    true_rate = np.zeros((n, 3))
    true_rate[:15 * FS, 0] = 1.0  # moving for first 15 s
    g = true_rate + true_bias
    rot = true_rate.copy()
    # Second 15 (the very first quiet second right after motion) has a 0.8 mrad/s OS filter tail
    rot[15 * FS:16 * FS, 1] -= 0.0008

    full = frames.live_gyro_rate(g, rot)
    # Initialises on second 16 (second consecutive quiet second), so t >= 17 uses the clean bias
    assert np.abs(full[17 * FS:]).max() < 1e-9
    # Strict sample-level causality: truncating future samples never changes earlier outputs
    for k in (150, 1550, 1650, 1750, 2500):
        assert np.array_equal(frames.live_gyro_rate(g[:k], rot[:k]), full[:k])


def _stops_and_starts(rng, tilt=(0.02, -0.03), heading=2.3):
    """A train that stands, pulls away, cruises and brakes to a stand, twice over: its
    speed change per second [T] and what a phone lying in it reads (g, [T + 1, 3]) in a
    frame whose vertical is off by `tilt` (rad), the train heading along `heading`."""
    leg = np.r_[np.zeros(30), np.full(30, 0.8), np.zeros(40), np.full(40, -0.6)]
    dv = np.r_[leg, leg, np.zeros(10)]
    n = np.array([np.cos(heading), np.sin(heading)])  # the reading's direction for a train speeding up
    h = dv[:, None] * n + rng.normal(0, 0.01, (len(dv), 2))
    acc = np.c_[h / along.G + tilt, -np.ones(len(dv))]
    return dv, np.r_[acc, acc[-1:]], n


def _track(dv, acc, known, grid=np.round(np.arange(-1.5, 1.51, 0.1), 2)):
    """Run along.Live over a ride. known[t]: what else is known of step t: "dv" (the speed
    change), "doors" (the train stands, doors open), "wait" (it stands, doors shut) or
    None. Returns the tracker, the grid, and each step's factor [T, D]."""
    live = along.Live(grid, acc[0], (0.05, 1.0))
    out = np.zeros((len(dv), len(grid)))
    v = 0.0
    for t in range(len(dv)):
        w = np.zeros(len(grid))
        if known[t] == "dv":
            w[np.argmin(np.abs(grid - dv[t]))] = 1.0
        out[t] = live.step(acc[t], 0.006, 0.0, v, w,
                           float(known[t] == "doors"), float(known[t] in ("wait", None)))
        v += dv[t]
    return live, grid, out


def test_live_finds_the_direction_and_the_zero_as_the_ride_goes():
    rng = np.random.default_rng(7)
    dv, acc, n = _stops_and_starts(rng)
    # the doors are open for the first 20 s of each stand; the speed changes are known from 10 s into each pull-away
    t = np.arange(len(dv)) % 140
    known = np.where(t < 20, "doors", np.where(t < 40, "wait", "dv")).astype(object)
    known[(t >= 100)] = None  # ... and nothing is known through the braking
    live, grid, factor = _track(dv, acc, known)
    # (to 11 degrees: through a cruise in a hand the direction is turned by what reads
    # across it, and what is left of the tilt reads across it too)
    assert live.u[0] @ -n > 0.98
    # the second braking, of which nothing else was known, is read to within a grid step
    second = np.arange(240, 280)
    assert np.abs(grid[factor[second].argmax(axis=1)] - dv[second]).max() <= 0.1 + 1e-9
    # and the vertical has been turned to where gravity is: nothing left of the tilt
    assert np.abs(live.up[:2] / -live.up[2] - (0.02, -0.03)).max() < 2e-3


def test_live_does_not_take_a_departure_for_tilt():
    """A train pulls away from a stand with its doors shut and nothing else to say so: the
    zero stays where the open doors put it, and the reading says how hard it pulls."""
    rng = np.random.default_rng(8)
    dv, acc, n = _stops_and_starts(rng)
    known = np.array(["doors"] * 20 + ["wait"] * 40 + [None] * (len(dv) - 60), dtype=object)
    live, grid, factor = _track(dv, acc, known)
    pull = np.arange(32, 58)
    assert np.abs(np.abs(grid[factor[pull].argmax(axis=1)]) - 0.8).max() <= 0.1 + 1e-9  # which way isn't known yet
    assert np.abs(live.up[:2] / -live.up[2] - (0.02, -0.03)).max() < 2e-3


def test_live_turns_the_direction_with_a_curve():
    """With a resting phone (`dq` giving the track's yaw rate), a train pulls away, runs
    through a curve at a steady speed, and brakes: the direction turns with the track and
    sideways acceleration is removed, so the braking is read at full size."""
    rng = np.random.default_rng(9)
    grid = np.round(np.arange(-1.5, 1.51, 0.1), 2)
    dv = np.r_[np.zeros(20), np.full(30, 0.8), np.zeros(60), np.full(30, -0.6)]
    w = np.r_[np.zeros(55), np.full(50, 0.02), np.zeros(35)]  # the track's turning, rad/s: 57 degrees in all
    th = 2.3 + np.cumsum(w)
    v = np.cumsum(dv)
    n, across = np.c_[np.cos(th), np.sin(th)], np.c_[-np.sin(th), np.cos(th)]
    h = dv[:, None] * n + (v * w)[:, None] * across + rng.normal(0, 0.01, (len(dv), 2))
    acc = np.c_[h / along.G, -np.ones(len(dv))]
    live = along.Live(grid, acc[0], (0.05, 1.0))
    read = np.zeros(len(dv))
    for t in range(len(dv)):
        known = np.zeros(len(grid))
        if t < 50:
            known[np.argmin(np.abs(grid - dv[t]))] = 1.0
        # Rotation by +w[t] around +z matches th = 2.3 + cumsum(w) in the (x, y) plane
        dq = np.array([0.0, 0.0, np.sin(w[t] / 2), np.cos(w[t] / 2)])
        read[t] = grid[live.step(acc[t], 0.006, 0.0, v[t], known, float(t < 10), float(t >= 50), dq=dq).argmax()]
        if t == 109:  # turned with the track before any braking shows it
            assert (-live.u[0] @ np.array([live.e1, np.cross(live.up, live.e1)]))[:2] @ n[t] > 0.99
    assert np.abs(read[110:] - dv[110:]).max() <= 0.1 + 1e-9


def test_live_all_dv_false_matches_full_grid():
    rng = np.random.default_rng(10)
    grid = np.r_[np.arange(-10.0, -1.5, 0.5), np.round(np.arange(-1.5, 1.51, 0.25), 2)]
    real = np.abs(grid) <= along.MAX_DV
    acc = np.c_[rng.normal(0, 0.25, (40, 2)), -np.ones(40)]  # includes large shoves > MAX_DV
    a = along.Live(grid, acc[0], (0.05, 1.0))
    b = along.Live(grid, acc[0], (0.05, 1.0))
    for t in range(len(acc)):
        w = np.zeros(len(grid))
        w[real] = rng.random(real.sum())
        w /= 2 * w.sum()
        fa = a.step(acc[t], 0.2, 0.05, 15.0, w, 0.1, 0.4, all_dv=True)
        fb = b.step(acc[t], 0.2, 0.05, 15.0, w, 0.1, 0.4, all_dv=False)
        assert np.allclose(fa[real] / fa[real].max(), fb[real] / fb[real].max(), atol=1e-12)
        assert np.allclose(a.p, b.p, atol=1e-12) and np.allclose(a.P, b.P, atol=1e-12) and np.allclose(a.up, b.up, atol=1e-12)


def test_gyro_ac_rms_invariant_to_dc_bias_and_steady_yaw():
    rng = np.random.default_rng(11)
    T = 12
    n = T * frames.IMU_FS
    jitter = rng.normal(0.0, 0.005, (n, 3))
    base = frames.gyro_ac_rms(jitter, T)
    # Adding a large static hardware gyro bias (50 mrad/s) or a steady curve yaw (40 mrad/s
    # on z) must leave the AC RMS identical, including on frame 0 (no DC startup transient).
    bias = np.array([0.03, -0.025, 0.031])
    curve = np.array([0.0, 0.0, 0.04])
    assert np.allclose(frames.gyro_ac_rms(jitter + bias, T), base, atol=1e-6)
    assert np.allclose(frames.gyro_ac_rms(jitter + bias + curve, T), base, atol=1e-6)
    # Known in-band within-second AC oscillation: A sin(2 pi * 3 t) passes at unity gain
    # after the ~50 ms causal startup transient (RMS = A / sqrt(2)).
    t = np.arange(n) / frames.IMU_FS
    amp = 0.2
    osc = np.c_[amp * np.sin(2 * np.pi * 3.0 * t), np.zeros(n), np.zeros(n)]
    expected = np.log10(amp / np.sqrt(2.0))
    assert np.allclose(frames.gyro_ac_rms(osc + bias, T)[1:], expected, atol=1e-4)
    # High-frequency surface rocking resonance (30 Hz, 0.05 rad/s -> -1.45 unfiltered, above
    # RESTING_MAX = -1.7) is strongly attenuated well below RESTING_MAX.
    rock = np.c_[0.05 * np.sin(2 * np.pi * 30.0 * t), np.zeros(n), np.zeros(n)]
    assert (frames.gyro_ac_rms(rock + bias, T) < -2.8).all()
    # Short input pads the tail cleanly to T frames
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
    # First qualifying quiet second (t=1) has a +0.6 mrad/s spike (> LIVE_BIAS_JUMP = 0.4 mrad/s)
    rot[1 * FS:2 * FS, 1] -= 0.0006
    out = frames.live_gyro_rate(g, rot)
    # After LIVE_BIAS_INIT quiet seconds complete, the median ignores the t=1 spike
    assert np.abs(out[(frames.LIVE_BIAS_INIT + 2) * FS:]).max() < 1e-9


def test_live_handles_curve_before_direction_is_known():
    """With a resting phone (`dq`), a curve at steady speed when u is completely unknown
    must neither read as along-track acceleration nor leave u unknown: centripetal force
    identifies the forward direction (axis and sign)."""
    rng = np.random.default_rng(12)
    grid = np.round(np.arange(-1.5, 1.51, 0.1), 2)
    T = 40
    v = 16.0
    w = 0.03  # rad/s left turn -> 0.48 m/s^2 lateral
    th = 1.1 + np.arange(T) * w
    across = np.c_[-np.sin(th), np.cos(th)]
    h = (along.CROSS_GAIN * v * w) * across + rng.normal(0, 0.01, (T, 2))
    acc = np.c_[h / along.G, -np.ones(T)]
    live = along.Live(grid, acc[0], (0.05, 1.0))
    dq = np.array([0.0, 0.0, np.sin(w / 2), np.cos(w / 2)])
    # Zero speed change known from other sensors, zero initial direction knowledge
    w_dv = np.zeros(len(grid))
    w_dv[np.argmin(np.abs(grid - 0.0))] = 1.0
    # Pin zero first on 10 standing seconds, then enter the curve
    for _ in range(10):
        live.step(np.array([0.0, 0.0, -1.0]), 0.005, 0.0, 0.0, np.zeros(len(grid)), 1.0, 0.0)
    reads = []
    for t in range(T):
        f = live.step(acc[t], 0.005, 0.0, v, w_dv, 0.0, 0.0, dq=dq)
        reads.append(grid[f.argmax()])
    # Never reads the 0.48 m/s^2 curve as large along-track acceleration
    assert max(abs(x) for x in reads[5:]) <= 0.1 + 1e-9
    # Curve breaks both axis and 180-deg sign ambiguity
    u_vec, known = live.u
    n_true = np.array([np.cos(th[-1] + w), np.sin(th[-1] + w)])
    assert known
    assert (-u_vec @ np.array([live.e1, np.cross(live.up, live.e1)]))[:2] @ n_true > 0.95


def test_live_preserves_heading_during_long_stand():
    """Once u is known, a 3-minute station stop with doors open must not decay r below KNOWN."""
    rng = np.random.default_rng(13)
    dv, acc, _ = _stops_and_starts(rng)
    grid = np.round(np.arange(-1.5, 1.51, 0.1), 2)
    live = along.Live(grid, acc[0], (0.05, 1.0))
    v = 0.0
    for t in range(60):  # 30s doors open, then 30s departure
        w = np.zeros(len(grid))
        if t >= 30:
            w[np.argmin(np.abs(grid - dv[t]))] = 1.0
        live.step(acc[t], 0.006, 0.0, v, w, float(t < 20), float(20 <= t < 30))
        v += dv[t]
    assert live.u[1]  # known after departure
    for _ in range(180):  # 3-minute stand at a station with doors open
        live.step(acc[0], 0.006, 0.0, 0.0, np.zeros(len(grid)), 1.0, 0.0)
    assert live.u[1]  # still known after 3-minute stand


def test_estimate_tracks_resting_curve_without_fake_braking():
    """Hindsight along.estimate() with resting_turn() rotates u through a sharp 45-deg
    approach curve (0.07 rad/s) and removes lateral centripetal acceleration from rest,
    avoiding the fake braking that a 300 s window in the gyro frame otherwise produces."""
    rng = np.random.default_rng(14)
    T = 400
    v = np.zeros(T)
    dv = np.zeros(T)
    dv[20:45] = 0.6  # accelerate to 15 m/s
    dv[280:305] = -0.6  # brake to stop
    for t in range(T - 1):
        v[t + 1] = max(v[t] + dv[t], 0.0)
    # 11 s curve at 0.07 rad/s (~44 deg total turn) while cruising at 15 m/s
    w = np.zeros(T)
    w[140:151] = 0.07
    th = np.r_[0.0, np.cumsum(w[:-1])]
    # Quaternion rotating phone axes about +z (matches e1=[1,0,0], e2=[0,1,0])
    frame_q = np.column_stack([np.zeros(T), np.zeros(T), np.sin(th / 2), np.cos(th / 2)])
    e1 = np.tile([1.0, 0.0, 0.0], (T, 1))
    e2 = np.tile([0.0, 1.0, 0.0], (T, 1))
    tu = along.resting_turn(frame_q, e1, e2, np.ones(T, bool))
    assert np.allclose(tu[140:151], 0.07, atol=1e-6)

    u_true = np.column_stack([np.cos(th), np.sin(th)])
    c_vec = (along.CROSS_GAIN * v * w)[:, None] * np.column_stack([u_true[:, 1], -u_true[:, 0]])
    h = -dv[:, None] * u_true + c_vec + 0.01 * rng.standard_normal((T, 2))
    turning, turn = np.full(T, 0.005), np.abs(w)

    al = along.estimate(h, turning, turn, dv, turn_u=tu, v=v)
    al = along.estimate(h, turning, turn, dv, al.zero, turn_u=tu, v=v)
    # Without fake braking during the curve, along-track accel stays near 0
    assert np.abs(al.a[140:151]).max() < 0.05
    # Heading rotated cleanly with the 44-deg curve
    assert (al.u[200] @ u_true[200]) > 0.995


def test_live_gyro_rate_reanchors_after_stale_startup_and_rejects_midride_plateau():
    """If OS rot starts with a stale bias (> LIVE_BIAS_JUMP off) and later recalibrates to
    the true bias, self-verified resting seconds re-anchor the tracked bias; a subsequent
    long false OS bias plateau (e.g. +10 mrad/s for 60 s) is still rejected."""
    T = 160
    n = T * FS
    true_bias = np.array([0.0006, 0.0019, 0.0023])
    g = np.tile(true_bias, (n, 1))
    rot = np.zeros((n, 3))
    # First 30 s: OS bias is stale by +2 mrad/s (rot reads -2 mrad/s while resting)
    rot[:30 * FS, 0] = -0.0020
    # 30..80 s: OS recalibrates to true bias (rot == 0 while resting -> self-verified)
    # 80..140 s: OS suffers a 60 s false +10 mrad/s plateau while resting
    rot[80 * FS:140 * FS, 1] = -0.0100

    out = frames.live_gyro_rate(g, rot)
    # Re-anchors within LIVE_BIAS_INIT + 1 quiet seconds after t = 30
    assert np.abs(out[(30 + frames.LIVE_BIAS_INIT + 2) * FS:80 * FS]).max() < 1e-9
    # Still rejects the 60 s +10 mrad/s false plateau completely
    assert np.abs(out[80 * FS:]).max() < 1e-9


def test_live_recovers_zero_at_open_door_stop_without_reacting_to_handling():
    """After large vertical drift freezes `up` via the outlier gate, standing with doors
    open while resting/held recovers `up` (even from >90 deg), whereas walking/handling
    (high `turning`) or a 2 s bump does not."""
    grid = np.round(np.arange(-1.5, 1.51, 0.1), 2)
    z = np.zeros(len(grid))
    live = along.Live(grid, np.array([0.0, 0.0, -1.0]), (0.05, 1.0))
    # Pin tight covariance at [0, 0, -1]
    for _ in range(10):
        live.step(np.array([0.0, 0.0, -1.0]), 0.005, 0.0, 0.0, z, 1.0, 0.0)
    tilted = np.array([0.2, 0.0, -np.sqrt(1 - 0.2**2)])  # ~1.96 m/s^2 horizontal leak

    # While being handled (turning > ZERO_RECOVER_MAX_TURNING), open doors must NOT recover `up`
    for _ in range(10):
        live.step(tilted, 0.8, 0.0, 0.0, z, 1.0, 0.0)
    assert abs(live.up[0]) < 0.05

    # A brief 2 s bump while resting must NOT trigger recovery
    for _ in range(along.ZERO_RECOVER_S - 1):
        live.step(tilted, 0.005, 0.0, 0.0, z, 1.0, 0.0)
    assert abs(live.up[0]) < 0.05
    live.step(np.array([0.0, 0.0, -1.0]), 0.005, 0.0, 0.0, z, 1.0, 0.0)

    # Sustained resting open-door stop recovers `up` onto `tilted`
    for _ in range(along.ZERO_RECOVER_S + 3):
        live.step(tilted, 0.005, 0.0, 0.0, z, 1.0, 0.0)
    assert np.linalg.norm(live.y) < 0.05
    assert np.allclose(live.up, tilted, atol=1e-2)

    # Even an inverted (>90 deg) gravity vector recovers cleanly
    inverted = np.array([0.0, 0.1, 0.995])
    inverted /= np.linalg.norm(inverted)
    for _ in range(along.ZERO_RECOVER_S + 3):
        live.step(inverted, 0.005, 0.0, 0.0, z, 1.0, 0.0)
    assert np.linalg.norm(live.y) < 0.05
    assert np.allclose(live.up, inverted, atol=1e-2)
