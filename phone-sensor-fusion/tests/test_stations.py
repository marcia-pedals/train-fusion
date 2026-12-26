"""The station layer on a made-up ride: real stops plus one stand that wasn't a stop at a station."""

import numpy as np

from features import motion, phone_state
from labels.frames import MOVING, OPEN, OPEN_CHIME
from maps import track as trackmod
from model import along, hmm, patterns, states, stations
from model.infer import Result
from model.patterns import StopPattern


def _ride(stops, false_at):
    """A train stopping at the stations `stops` (indices, in order) at 15 m/s with 30 s
    dwells, the door-open chime heard at each, and a stand of STAND_MIN_S that wasn't a stop (a signal) `false_at` of the way
    through each leg given in the dict {leg: fraction}. The first layer is taken to be exact."""
    tr = trackmod.load()
    dwell = [OPEN_CHIME] * 5 + [OPEN] * 25
    v, mode = [], []
    for i, (a, b) in enumerate(zip(stops, stops[1:])):
        v += [0.0] * len(dwell)
        mode += dwell
        n = int(round(tr.leg_m(a, b) / 15.0))
        lv, leg = [15.0] * n, [MOVING] * n
        if i in false_at:
            k = int(n * false_at[i])
            lv[k:k] = [0.0] * stations.STAND_MIN_S
            leg[k:k] = [OPEN] * stations.STAND_MIN_S
        v += lv
        mode += leg
    v += [0.0] * len(dwell)
    mode += dwell
    v, mode = np.array(v), np.array(mode)
    T = len(v)
    res = Result(v=v, v_sd=np.zeros(T), v_filt=v, mode_p=np.eye(6)[mode], path_mode=mode,
                 path_v=v, path_regime=np.where(mode == MOVING, 1, -1), phone=np.full(T, phone_state.HANDLED), loglik=0.0)
    f = {"open_chime": (mode == OPEN_CHIME).astype(float), "close_chime": np.zeros(T)}
    return tr, res, f


def test_a_false_stop_is_found_and_does_not_lose_the_way():
    stops = [3, 4, 5, 6, 7, 8]
    tr, res, f = _ride(stops, {2: 0.4})
    loc = stations.localise(res, f, use=())
    assert len(loc.t_stop) == len(stops) + 1
    false = 3  # the stand part-way through the third leg
    real = [j for j in range(len(loc.t_stop)) if j != false]
    assert loc.p_real[false] < 0.2
    assert all(loc.p_real[j] > 0.8 for j in real)
    best = [np.unravel_index(np.argmax(loc.smooth[j]), loc.smooth[j].shape) for j in real]
    assert [a for a, _ in best] == stops
    assert all(d == 0 for _, d in best)  # southbound: station index increasing
    # the belief from the past alone, at the stop after the false one
    a, _ = np.unravel_index(np.argmax(loc.filt[false + 1]), loc.filt[false + 1].shape)
    assert a == stops[3]


def test_trusting_every_stop_is_the_old_layer():
    tr, res, f = _ride([3, 4, 5, 6], {})
    loc = stations.localise(res, f, use=(), p_false=0.0)
    # (to rounding: the distance's outlier tails leave every station pair a little weight)
    assert np.allclose(loc.p_real, 1.0, rtol=0, atol=1e-12)
    assert [np.argmax(loc.smooth[j].sum(1)) for j in range(4)] == [3, 4, 5, 6]


def test_most_likely_path_calls_the_false_stop_false():
    stops = [3, 4, 5, 6, 7, 8]
    tr, res, f = _ride(stops, {2: 0.4})
    loc = stations.localise(res, f, use=())
    assert list(loc.path) == stops[:3] + [-1] + stops[3:]
    assert loc.path_dir == 0


def test_path_p_of_a_single_stop_is_its_most_likely_station():
    # every stop taken for real, one stop, nothing measured: the path is one station and
    # direction, so its probability is the smoothed belief's largest, 1 / (2 x stations)
    tr = trackmod.load()
    meas = {"yaw": None, "yaw_sd": None, "heading": None}
    loc = stations._localise(tr, meas, (), np.array([5]), np.zeros(21), np.zeros(20), p_false=0.0)
    assert np.isclose(loc.path_p, loc.smooth[0].max())
    assert np.isclose(loc.path_p, 1 / (2 * len(tr.stations)))


def test_path_p_is_no_more_than_any_one_of_its_calls():
    stops = [3, 4, 5, 6, 7, 8]
    tr, res, f = _ride(stops, {2: 0.4})
    loc = stations.localise(res, f, use=())
    calls = [loc.p_real[j] * loc.smooth[j, a, loc.path_dir] if a >= 0 else 1 - loc.p_real[j]
             for j, a in enumerate(loc.path)]
    assert 0 < loc.path_p <= min(calls) + 1e-9


def _z_rot(deg: np.ndarray) -> np.ndarray:
    """[T, 4] quaternion (x, y, z, w) for rotation by `deg` about +z."""
    half = np.radians(deg) / 2
    return np.column_stack([np.zeros_like(half), np.zeros_like(half), np.sin(half), np.cos(half)])


def _imu_ride(stop_indices, false_at: dict | None = None):
    """A synthetic ride with realistic acceleration/braking ramps and synthetic IMU
    (acc_live, acc_frame, live_q, frame_q, att_q, gyro_rms, mag_accuracy)."""
    false_at = false_at or {}
    tr = trackmod.load()
    dwell = [OPEN_CHIME] * 5 + [OPEN] * 25
    v, mode, hdgs = [], [], []
    for i, (a, b) in enumerate(zip(stop_indices, stop_indices[1:])):
        dep_h = float(tr.heading_standing(1)[a])
        arr_h = float(tr.heading_standing(1)[b])
        v += [0.0] * len(dwell)
        mode += dwell
        hdgs += [dep_h] * len(dwell)
        d_target = float(tr.leg_m(a, b))
        ramp = np.linspace(0.5, 20.0, 25)
        cruise_m = max(d_target - 2 * float(ramp.sum()), 20.0)
        n_cruise = int(round(cruise_m / 20.0))
        leg_v = np.r_[ramp, np.full(n_cruise, 20.0), ramp[::-1]]
        v_grid = np.r_[0.0, states.V_MOVING]
        snapped = v_grid[np.argmin(np.abs(v_grid[None, :] - leg_v[:, None]), axis=1)].tolist()
        leg_mode = [MOVING] * len(snapped)
        ang = np.degrees(np.unwrap(np.radians([dep_h, arr_h])))
        leg_hdg = np.r_[np.full(len(ramp), ang[0]),
                        np.linspace(ang[0], ang[1], n_cruise),
                        np.full(len(ramp), ang[1])].tolist()
        if i in false_at:
            k = int(len(snapped) * false_at[i])
            snapped[k:k] = [0.0] * stations.STAND_MIN_S
            leg_mode[k:k] = [OPEN] * stations.STAND_MIN_S
            leg_hdg[k:k] = [leg_hdg[k]] * stations.STAND_MIN_S
        v += snapped
        mode += leg_mode
        hdgs += leg_hdg
    end_h = float(tr.heading_standing(1)[stop_indices[-1]])
    v += [0.0] * len(dwell)
    mode += dwell
    hdgs += [end_h] * len(dwell)

    v = np.array(v, float)
    mode = np.array(mode, int)
    hdgs = np.array(hdgs, float) % 360
    T = len(v)

    st_idx = np.zeros(T, int)
    for t in range(T):
        if mode[t] == OPEN_CHIME:
            st_idx[t] = states.idx(OPEN_CHIME)
        elif mode[t] != MOVING:
            st_idx[t] = states.idx(OPEN)
        else:
            vi = int(np.argmin(np.abs(states.V_MOVING - v[t])))
            st_idx[t] = states.moving(states.COASTING, vi)
    log_b = np.full((T, states.N), -60.0)
    log_b[np.arange(T), st_idx] = 0.0
    A = np.full((states.N, states.N), 1.0 / states.N)
    prior = np.full(states.N, 1.0 / states.N)
    msgs = hmm.messages(log_b, lambda _t: A, prior)
    v_exact = msgs.gamma @ states.V

    # Synthesize iOS-convention accelerometer in identity gyro/world frame (x = mag north, y = west, z = up)
    dv = np.r_[np.diff(v_exact), 0.0]
    a_frame = np.zeros(T)
    a_frame[0] = dv[0]
    for t in range(1, T):
        a_frame[t] = 0.5 * (2.0 * dv[t - 1] - a_frame[t - 1]) + 0.5 * dv[t]
    theta_mag = np.radians(hdgs - trackmod.DECLINATION_DEG)
    G = 9.80665
    acc = np.column_stack([-a_frame * np.cos(theta_mag) / G,
                           a_frame * np.sin(theta_mag) / G,
                           np.full(T, -1.0)])
    ident_q = _z_rot(np.zeros(T))
    f = {
        "open_chime": (mode == OPEN_CHIME).astype(float),
        "close_chime": np.zeros(T),
        "acc_live": acc,
        "acc_frame": acc.copy(),
        "live_q": ident_q,
        "frame_q": ident_q.copy(),
        "att_q": ident_q.copy(),
        "gyro_rms": np.full(T, -2.0),  # 0.01 rad/s (still phone)
        "mag_accuracy": np.full(T, 2, np.int8),
    }
    u_frame = np.column_stack([np.cos(theta_mag), -np.sin(theta_mag), np.zeros(T)])
    hz = motion.horizontal({"acc_frame": acc})
    u_hz = np.column_stack([(u_frame * hz["e1"]).sum(axis=1), (u_frame * hz["e2"]).sum(axis=1)])
    al = along.Along(a=dv, sd=np.full(T, 0.05), used=np.ones(T, bool), u=u_hz, zero=np.zeros((T, 2)), gain=np.ones(T))
    lv = along.LiveTrace(factor=np.ones((T, 1)), u=u_hz, known=np.ones(T, bool), y=np.zeros((T, 2)), u_frame=u_frame)
    res = Result(
        v=v_exact, v_sd=np.zeros(T), v_filt=msgs.alpha @ states.V,
        mode_p=states.mode_probs(msgs.gamma), path_mode=mode, path_v=v_exact,
        path_regime=np.where(mode == MOVING, 1, -1), phone=np.full(T, phone_state.HANDLED), loglik=msgs.loglik,
        gamma=msgs.gamma, alpha=msgs.alpha, along=al, live=lv,
        msgs=msgs, log_b=log_b, trans=lambda _t: A,
    )
    return tr, res, f


def test_mag_accuracy_gate_drops_low_accuracy_heading():
    tr, res, f = _imu_ride([3, 4, 5])
    T = len(res.v)
    # Give a backwards (180-deg rotated) compass on a southbound ride, flagged mag_accuracy=0
    f["att_q"] = _z_rot(np.full(T, 180.0))
    f["mag_accuracy"] = np.zeros(T, np.int8)
    loc_no = stations.localise(res, f, use=())
    loc_yes = stations.localise(res, f, use=("heading",))
    assert np.allclose(loc_yes.filt, loc_no.filt)


def test_gyro_drift_gate_drops_heading_after_drift_only():
    tr, res, f = _imu_ride([3, 4, 5, 6, 7])
    T = len(res.v)
    t_stop = stations.stops(res, f, causal=False)
    t0 = int(t_stop[0])
    # First: rotating phone + att_q together by 180 deg (a hand turn or curve) produces zero drift
    turn = np.linspace(0.0, 180.0, T)
    f["frame_q"] = _z_rot(turn)
    f["att_q"] = _z_rot(turn)
    h = stations._heading_meas(res, f, t_stop, causal=False)
    assert h is not None and np.isfinite(h[t0:-1]).any()
    valid_base = np.isfinite(h)
    # Second: slow linear gyro bias over a long ride stays under 60 deg per 5-min window
    if T > 600:
        slow_gyro = np.linspace(0.0, 90.0, T)
        f["att_q"] = _z_rot(turn + slow_gyro)
        h_slow = stations._heading_meas(res, f, t_stop, causal=False)
        assert h_slow is not None and (np.isfinite(h_slow) == valid_base).all()
    # Third: att_q drifts by 90 deg abruptly halfway through -> dropped from then on
    mid = T // 2
    drift = np.where(np.arange(T) >= mid, 90.0, 0.0)
    f["att_q"] = _z_rot(turn + drift)
    h2 = stations._heading_meas(res, f, t_stop, causal=False)
    assert h2 is not None
    assert (np.isfinite(h2[:mid]) == valid_base[:mid]).all()
    assert np.isnan(h2[mid:]).all()


def test_heading_never_changes_p_real_on_a_false_stop():
    stops = [3, 4, 5, 6, 7, 8]
    tr, res, f = _imu_ride(stops, {2: 0.4})
    loc_no = stations.localise(res, f, use=())
    loc_yes = stations.localise(res, f, use=("heading",))
    assert np.allclose(loc_yes.p_real, loc_no.p_real)
    assert np.allclose(loc_yes.p_real_filt, loc_no.p_real_filt)


def test_persistent_backwards_compass_is_overridden_by_distances():
    stops = [3, 4, 5, 6, 7, 8]
    tr, res, f = _imu_ride(stops)
    T = len(res.v)
    # Steady 180-deg backwards heading with high mag_accuracy and zero drift (only Layer 3 can catch it)
    f["att_q"] = _z_rot(np.full(T, 180.0))
    loc = stations.localise(res, f, use=("heading",))
    assert list(loc.path) == stops
    assert loc.path_dir == 0  # southbound, despite backwards compass
    assert loc.path_p > 0.8


def test_causal_layer1_heading_recovers_arrival_on_curved_first_leg():
    # Station 0 -> Station 1 curves by ~47 deg southbound
    tr, res, f = _imu_ride([0, 1])
    loc = stations.localise(res, f, use=("heading",), causal=True)
    assert len(loc.t_stop) == 2
    t1 = int(loc.t_stop[1])
    h1 = stations._heading_meas(res, f, loc.t_stop, causal=True, upto=t1 + 1)
    assert h1 is not None and len(h1) == t1 + 1
    arr_deg = stations._circ_mean_deg(h1[t1 - 30:t1 + 1])
    true_arr = float(tr.heading_standing(1)[1])
    assert arr_deg is not None and abs((arr_deg - true_arr + 180) % 360 - 180) < 10.0
    # Southbound (dir 0) strongly beats northbound (dir 1) at Stop 1
    assert loc.filt[1, :, 0].sum() > 0.85


def test_causal_localise_is_strictly_invariant_to_future_frames():
    tr, res, f = _imu_ride([3, 4, 5])
    loc1 = stations.localise(res, f, use=("heading",), causal=True)
    assert len(loc1.t_stop) == 3
    cut = int(loc1.t_stop[1]) + 1
    f_future = {k: v.copy() for k, v in f.items()}
    # Violently corrupt IMU and compass after Stop 1
    f_future["acc_live"][cut:] = 5.0
    f_future["att_q"][cut:] = _z_rot(np.linspace(0.0, 720.0, len(res.v) - cut))
    f_future["mag_accuracy"][cut:] = 0
    loc2 = stations.localise(res, f_future, use=("heading",), causal=True)
    assert np.allclose(loc1.filt[:2], loc2.filt[:2], rtol=0, atol=1e-12)
    assert np.allclose(loc1.now_filt[:2], loc2.now_filt[:2], rtol=0, atol=1e-12)
    assert np.allclose(loc1.p_real_filt[:2], loc2.p_real_filt[:2], rtol=0, atol=1e-12)


def _sample_patterns():
    """Typical weekday southbound + northbound Local & Express patterns plus 10% unknown."""
    n = len(trackmod.load().stations)
    # Weekday local skips Broadway (6), Stanford (16), College Park (23)
    local_sb = tuple(i for i in range(n) if i not in (6, 16, 23))
    # Express serves SF, 22nd, SSF, Millbrae, Hillsdale, RWC, PA, MV, Sunnyvale, SJ Diridon
    express_sb = (0, 1, 3, 5, 10, 13, 15, 19, 20, 24)
    return (
        StopPattern(local_sb, 0, 0.30, patterns.P_SKIP_KNOWN, "local SB"),
        StopPattern(local_sb[::-1], 1, 0.30, patterns.P_SKIP_KNOWN, "local NB"),
        StopPattern(express_sb, 0, 0.15, patterns.P_SKIP_KNOWN, "express SB"),
        StopPattern(express_sb[::-1], 1, 0.15, patterns.P_SKIP_KNOWN, "express NB"),
        StopPattern(tuple(range(n)), 0, 0.05, patterns.P_SKIP_UNKNOWN, "unknown SB", is_unknown=True),
        StopPattern(tuple(range(n - 1, -1, -1)), 1, 0.05, patterns.P_SKIP_UNKNOWN, "unknown NB", is_unknown=True),
    )


def test_pattern_stop0_preserves_prior_across_different_lengths():
    tr = trackmod.load()
    pats = _sample_patterns()
    meas = {"yaw": None, "yaw_sd": None, "heading": None}
    loc = stations._localise(tr, meas, (), np.array([5]), np.zeros(21), np.zeros(20),
                             p_false=stations.P_FALSE, patterns=pats)
    priors = np.array([p.prior for p in pats])
    assert np.allclose(loc.pattern_p, priors, rtol=0, atol=1e-12)
    assert np.allclose(loc.pattern_p_filt[0], priors, rtol=0, atol=1e-12)


def test_express_pattern_beats_local_and_unknown_on_express_ride():
    pats = _sample_patterns()
    stops = [0, 1, 3, 5, 10, 13]
    tr, res, f = _ride(stops, {})
    loc = stations.localise(res, f, use=(), patterns=pats)
    assert list(loc.path) == stops
    assert loc.path_dir == 0
    assert loc.pattern_p[2] > 0.95  # express SB dominates despite half the prior of local SB
    assert loc.path_p > 0.95


def test_local_pattern_beats_express_and_unknown_on_local_ride():
    pats = _sample_patterns()
    stops = [7, 8, 9, 10, 11, 12]
    tr, res, f = _ride(stops, {})
    loc = stations.localise(res, f, use=(), patterns=pats)
    assert list(loc.path) == stops
    assert loc.path_dir == 0
    # Normalized skip rows make local (p_skip=0.05) beat unknown (p_skip=0.30) decisively
    assert loc.pattern_p[0] > 0.90
    assert loc.pattern_p[0] > loc.pattern_p[4] * 10


def test_express_pattern_rejects_false_stop_at_skipped_station():
    """A signal hold right at Belmont (station 11, served by Local but skipped by Express)
    during an Express ride should be recognized as a false stop."""
    pats = _sample_patterns()
    tr = trackmod.load()
    # Hillsdale (10) -> RWC (13), with a false stand right at Belmont's fraction along the leg
    frac = float(tr.leg_m(10, 11) / tr.leg_m(10, 13))
    stops = [0, 1, 3, 5, 10, 13, 15]
    _, res, f = _ride(stops, {4: frac})
    loc = stations.localise(res, f, use=(), patterns=pats)
    assert list(loc.path) == [0, 1, 3, 5, 10, -1, 13, 15]
    assert loc.p_real[5] < 0.2
    assert loc.pattern_p[2] > 0.9


def test_unknown_fallback_recovers_unscheduled_stop_pattern():
    """A ride stopping at Stanford (16), which no known pattern serves, falls back to unknown."""
    pats = _sample_patterns()
    stops = [13, 14, 15, 16, 17, 18]
    _, res, f = _ride(stops, {})
    loc = stations.localise(res, f, use=(), patterns=pats)
    assert list(loc.path) == stops
    assert loc.path_dir == 0
    assert loc.pattern_p[4] > 0.9  # unknown SB takes over
    assert loc.path_p > 0.8


def test_path_p_sums_agreeing_patterns_instead_of_splitting():
    """Regular Local and College-Park Local agree identically north of Santa Clara;
    path_p must sum both patterns' weights rather than capping at ~0.5."""
    n = len(trackmod.load().stations)
    reg_local = tuple(i for i in range(n) if i not in (6, 16, 23))
    cp_local = tuple(i for i in range(n) if i not in (6, 16))
    pats = (
        StopPattern(reg_local, 0, 0.45, patterns.P_SKIP_KNOWN, "local SB"),
        StopPattern(cp_local, 0, 0.45, patterns.P_SKIP_KNOWN, "college-park local SB"),
        StopPattern(tuple(range(n)), 0, 0.05, patterns.P_SKIP_UNKNOWN, "unknown SB", is_unknown=True),
        StopPattern(tuple(range(n - 1, -1, -1)), 1, 0.05, patterns.P_SKIP_UNKNOWN, "unknown NB", is_unknown=True),
    )
    stops = [7, 8, 9, 10, 11, 12]
    _, res, f = _ride(stops, {})
    loc = stations.localise(res, f, use=(), patterns=pats)
    assert list(loc.path) == stops
    # Posterior stays split ~50/50 between the two locals, yet path_p stays near 1.0
    assert 0.35 < loc.pattern_p[0] < 0.65
    assert 0.35 < loc.pattern_p[1] < 0.65
    assert loc.path_p > 0.90
    calls = [loc.p_real[j] * loc.smooth[j, a, loc.path_dir] if a >= 0 else 1 - loc.p_real[j]
             for j, a in enumerate(loc.path)]
    assert loc.path_p <= min(calls) + 1e-9


def test_yaw_votes_across_directed_patterns():
    """Shared full-line yaw normalization must let yaw distinguish SB vs NB on the same leg."""
    tr = trackmod.load()
    # Station 0 -> 1 (SF -> 22nd) has a strong curve (~47 deg); same distance in SB vs NB has opposite yaw sign
    _, res, f = _ride([0, 1], {})
    T = len(res.v)
    t_stop = stations.stops(res, f, causal=False)
    t0, t1 = int(t_stop[0]), int(t_stop[1])
    stand = stations.standing(res, False)
    dist = np.r_[0, np.cumsum(np.where(stand, 0.0, res.v) * stations.DT)]
    d = float(dist[t1] - dist[t0])
    pos = (dist[t0:t1] - dist[t0]) * float(tr.leg_m(0, 1)) / d
    yaw = np.full(T, np.nan)
    yaw[t0:t1] = res.v[t0:t1] * tr.curvature_on_leg([0], [1], pos)[0]
    meas = {"yaw": yaw, "yaw_sd": np.full(T, stations.YAW_SD), "heading": None}
    pats = (
        StopPattern((0, 1), 0, 0.5, patterns.P_SKIP_KNOWN, "SB"),
        StopPattern((1, 0), 1, 0.5, patterns.P_SKIP_KNOWN, "NB"),
    )
    loc_no = stations._localise(tr, meas, (), t_stop, dist, res.v, stations.P_FALSE, patterns=pats)
    loc = stations._localise(tr, meas, ("yaw",), t_stop, dist, res.v, stations.P_FALSE, patterns=pats)
    assert loc_no.pattern_p[0] < 0.6
    assert loc.pattern_p[0] > 0.95
    assert loc.smooth[1, 1, 0] > 0.95


def test_heading_disambiguates_directed_patterns_and_stays_bounded():
    pats = _sample_patterns()
    # 0 -> 1 (SF -> 22nd): heading settles southbound over northbound immediately
    _, res, f = _imu_ride([0, 1])
    loc = stations.localise(res, f, use=("heading",), causal=True, patterns=pats)
    sb_mass = sum(loc.pattern_p_filt[1, m] for m, p in enumerate(pats) if p.direction == 0)
    assert sb_mass > 0.85
    assert loc.filt[1, :, 0].sum() > 0.85

    # Persistent 180-deg backwards compass on a multi-stop ride is still overridden by distances
    stops = [7, 8, 9, 10, 11, 12]
    _, res2, f2 = _imu_ride(stops)
    f2["att_q"] = _z_rot(np.full(len(res2.v), 180.0))
    loc_no = stations.localise(res2, f2, use=(), patterns=pats)
    loc_yes = stations.localise(res2, f2, use=("heading",), patterns=pats)
    assert np.allclose(loc_yes.p_real, loc_no.p_real)
    assert list(loc_yes.path) == stops
    assert loc_yes.path_dir == 0


def test_causal_localise_with_patterns_is_invariant_to_future_frames():
    pats = _sample_patterns()
    _, res, f = _imu_ride([7, 8, 9])
    loc1 = stations.localise(res, f, use=("heading",), causal=True, patterns=pats)
    cut = int(loc1.t_stop[1]) + 1
    f_future = {k: v.copy() for k, v in f.items()}
    f_future["acc_live"][cut:] = 5.0
    f_future["att_q"][cut:] = _z_rot(np.linspace(0.0, 720.0, len(res.v) - cut))
    f_future["mag_accuracy"][cut:] = 0
    loc2 = stations.localise(res, f_future, use=("heading",), causal=True, patterns=pats)
    assert np.allclose(loc1.filt[:2], loc2.filt[:2], rtol=0, atol=1e-12)
    assert np.allclose(loc1.now_filt[:2], loc2.now_filt[:2], rtol=0, atol=1e-12)
    assert np.allclose(loc1.p_real_filt[:2], loc2.p_real_filt[:2], rtol=0, atol=1e-12)
    assert np.allclose(loc1.pattern_p_filt[:2], loc2.pattern_p_filt[:2], rtol=0, atol=1e-12)


def test_open_tail_bound_eliminates_post_terminus_hypothesis():
    tr = trackmod.load()
    n = len(tr.stations)
    meas = {"yaw": None, "yaw_sd": None, "heading": None}
    # First leg matches the penultimate southbound leg (a -> b, with b one stop before the
    # southern terminus), followed by a leg far longer than the remaining track past b.
    a, b = n - 3, n - 2
    d1 = float(tr.leg_m(a, b))
    d2 = float(tr.leg_m(b, n - 1)) + 4000.0
    t_stop = np.array([10, 100, 300])
    dist = np.zeros(310)
    dist[100:300] = d1
    dist[300:] = d1 + d2
    v = np.zeros(309)

    for pats in (None, _sample_patterns()):
        loc = stations._localise(tr, meas, (), t_stop, dist, v, p_false=stations.P_FALSE, full=True, patterns=pats)
        loc_last = stations._localise(tr, meas, (), t_stop, dist, v, p_false=stations.P_FALSE, full=False, patterns=pats)
        # At stop 1, (b, south) is plausible; after d2 past b, calling stop 2 false cannot keep it alive.
        assert loc.now_filt[1, b, 0] > 0.2
        assert loc.now_filt[2, b, 0] < 0.01
        assert loc.now_filt[2, n - 1, 0] < 0.01
        # full=False (causal fast path) matches full=True exactly at the last stop.
        assert np.allclose(loc_last.filt[0], loc.filt[-1], rtol=0, atol=1e-12)
        assert np.allclose(loc_last.now_filt[0], loc.now_filt[-1], rtol=0, atol=1e-12)
        assert np.allclose(loc_last.p_real_filt[0], loc.p_real_filt[-1], rtol=0, atol=1e-12)
        assert np.allclose(loc_last.pattern_p_filt[0], loc.pattern_p_filt[-1], rtol=0, atol=1e-12)


def test_open_head_bound_rejects_pre_terminus_travel_and_allows_small_jitter():
    tr = trackmod.load()
    meas = {"yaw": None, "yaw_sd": None, "heading": None}
    t_stop = np.array([10, 100])
    v = np.zeros(109)

    # Small platform/odometry jitter (< TERMINUS_TOL_M) before stop 1: terminus (0, south) stays unpenalized
    dist_small = np.zeros(110)
    dist_small[100:] = 100.0
    loc_small = stations._localise(tr, meas, (), t_stop, dist_small, v, p_false=stations.P_FALSE, full=True)
    # Large travel (5 km) before stop 1: arriving southbound at northern terminus 0 is impossible
    dist_big = np.zeros(110)
    dist_big[100:] = 5000.0
    loc_big = stations._localise(tr, meas, (), t_stop, dist_big, v, p_false=stations.P_FALSE, full=True)
    assert loc_small.filt[1, 0, 0] > 0.01
    assert loc_big.filt[1, 0, 0] < 1e-6


def test_yaw_disambiguates_moderate_error_curvy_leg_and_preserves_p_real():
    """A curvy leg with a +3.5% distance error (outside the 0.3% Gaussian core, inside the
    Laplace tail) must still be scored by yaw so its curvature signature beats straighter
    station pairs that match the measured distance more closely, without shifting p_real."""
    tr = trackmod.load()
    # Tamien (25) -> San Jose Diridon (24) northbound: strong S-curve, ~2814 m
    i_tam, i_sjd = tr.stations.index("Tamien"), tr.stations.index("San Jose Diridon")
    _, res, f = _ride([i_tam, i_sjd], {})
    T = len(res.v)
    t_stop = stations.stops(res, f, causal=False)
    t0, t1 = int(t_stop[0]), int(t_stop[1])
    stand = stations.standing(res, False)
    # Stretch odometry by +3.5% (so distance falls outside LEG_SD=0.003 core)
    v_stretched = res.v * 1.035
    dist = np.r_[0, np.cumsum(np.where(stand, 0.0, v_stretched) * stations.DT)]
    d = float(dist[t1] - dist[t0])
    pos = (dist[t0:t1] - dist[t0]) * float(tr.leg_m(i_tam, i_sjd)) / d
    yaw = np.full(T, np.nan)
    yaw[t0:t1] = res.v[t0:t1] * tr.curvature_on_leg([i_tam], [i_sjd], pos)[0]
    meas = {"yaw": yaw, "yaw_sd": np.full(T, stations.YAW_SD), "heading": None}
    loc_no = stations._localise(tr, meas, (), t_stop, dist, v_stretched, stations.P_FALSE)
    loc_yaw = stations._localise(tr, meas, ("yaw",), t_stop, dist, v_stretched, stations.P_FALSE)
    assert loc_yaw.smooth[1, i_sjd, 1] > 0.80
    assert loc_yaw.smooth[1, i_sjd, 1] > loc_no.smooth[1, i_sjd, 1] + 0.5
    assert np.allclose(loc_yaw.p_real, loc_no.p_real, rtol=0, atol=1e-9)


def test_yaw_marginalizes_car_position_longitudinal_shift():
    """A curvy leg shifted longitudinally by -95 m (e.g. sitting near the end of a 7-car
    consist) must still score far higher than a straighter lookalike leg."""
    tr = trackmod.load()
    i_sjd = tr.stations.index("San Jose Diridon")
    i_scl = tr.stations.index("Santa Clara")
    i_mlb = tr.stations.index("Millbrae")
    i_brg = tr.stations.index("Burlingame")
    _, res, f = _ride([i_sjd, i_scl], {})
    T = len(res.v)
    t_stop = stations.stops(res, f, causal=False)
    t0, t1 = int(t_stop[0]), int(t_stop[1])
    stand = stations.standing(res, False)
    dist = np.r_[0, np.cumsum(np.where(stand, 0.0, res.v) * stations.DT)]
    d = float(dist[t1] - dist[t0])
    pos = (dist[t0:t1] - dist[t0]) * float(tr.leg_m(i_sjd, i_scl)) / d
    yaw = np.full(T, np.nan)
    yaw[t0:t1] = res.v[t0:t1] * tr.curvature_on_leg([i_sjd], [i_scl], pos - 95.0)[0]
    meas = {"yaw": yaw, "yaw_sd": np.full(T, stations.YAW_SD), "heading": None}
    ll = stations._leg_yaw_ll(tr, dist, res.v, meas, t0, t1,
                              np.array([i_sjd, i_mlb]), np.array([i_scl, i_brg]), d)
    assert ll[0] > ll[1] + 20.0


def test_profile_curvature_at_matches_np_interp():
    """Uniform-grid curvature_at must agree with np.interp (arrays, scalars, clamping, NaNs)
    and fall back cleanly for non-uniform grids."""
    tr = trackmod.load()
    prof = tr.profile(trackmod.SOUTH)
    xs = np.array([-50.0, 0.0, 3.7, 10.0, 1234.5, prof.s[-1], prof.s[-1] + 100.0])
    assert np.allclose(prof.curvature_at(xs), np.interp(xs, prof.s, prof.curvature), rtol=0, atol=1e-15)
    assert abs(prof.curvature_at(1234.5) - float(np.interp(1234.5, prof.s, prof.curvature))) < 1e-15
    with_nan = np.array([5.0, np.nan, 15.0])
    got = prof.curvature_at(with_nan)
    assert np.isnan(got[1]) and np.allclose(got[[0, 2]], np.interp([5.0, 15.0], prof.s, prof.curvature), rtol=0, atol=1e-15)
    nonuniform = trackmod.Profile(
        "test", "sb", s=np.array([0.0, 10.0, 25.0]), curvature=np.array([0.0, 1.0, 4.0]),
        heading=np.zeros(3), elev_s=np.array([0.0, 25.0]), elev=np.zeros(2),
    )
    assert nonuniform._uniform_s is None
    assert np.allclose(nonuniform.curvature_at([5.0, 17.5]), [0.5, 2.5])
