"""Unit tests for the 1 Hz Rao-Blackwellized particle-filter localiser (model/pf.py)."""

import math
import numpy as np

from common.dsp import quat_mul
from features import comb
from labels.frames import CLOSE_CHIME, FrameLabels, MOVING, OPEN, OPEN_CHIME, PRE, UNKNOWN
from labels.load import Stop
from maps import track as trackmod
from model import along, emissions, evaluate, infer, patterns, pf, states


def _synthetic_params() -> dict:
    """Minimal valid Layer 1 parameter dict for fast synthetic PF tests."""
    M = 10  # matches 4-regime EBRAKE dynamics width
    p_step = np.zeros((states.N_R, states.N_V + 1, 2 * M + 1), dtype=float)
    # Center around small steps for normal regimes, negative steps for EBRAKE
    for r in range(states.N_R):
        for iv in range(states.N_V + 1):
            w = np.exp(-0.5 * ((np.arange(-M, M + 1) - (0.0 if r < 3 else -6.0)) / 2.5) ** 2)
            p_step[r, iv] = w / w.sum()
    p_reg2 = np.full((states.N_R, states.N_R), 0.02)
    np.fill_diagonal(p_reg2, 1.0 - 0.02 * (states.N_R - 1))
    p_reg2[:, states.EBRAKE] = 1e-6
    p_reg2[states.EBRAKE, :] = 0.05
    p_reg2[states.EBRAKE, states.EBRAKE] = 0.85
    p_reg2 /= p_reg2.sum(axis=1, keepdims=True)
    p_regime = np.broadcast_to(p_reg2[:, None, :], (states.N_R, states.N_V + 1, states.N_R))
    p_launch = [0.7, 0.25, 0.05, 0.0]
    tone_table = [[round(-2.0 + 0.5 * z, 3) for z in range(len(comb.Z_EDGES) + 1)]
                  for _ in range(len(comb.V_EDGES) + 1)]
    wheel_table = [[round(-1.5 + 0.4 * z, 3) for z in range(len(comb.Z_EDGES) + 1)]
                   for _ in range(len(comb.V_EDGES) + 1)]
    return {
        "dynamics": {
            "max_step": M,
            "p_step": p_step.tolist(),
            "p_regime": p_regime.tolist(),
            "p_launch": p_launch,
        },
        "dwell": {"1": 20.0, "2": 6.0, "3": 20.0, "4": 8.0, "5": 5.0},
        "chime": {
            "open": {"in": [0.05, 0.25, 0.70], "out": [0.99, 0.008, 0.002]},
            "close": {"in": [0.05, 0.25, 0.70], "out": [0.99, 0.008, 0.002]},
        },
        "tone": {"ratios": [10.0], "llr": [tone_table]},
        "wheel": {"ratios": [0.5], "llr": [wheel_table]},
        "level": {
            "rumble": {
                "knots": [0.0, 1.5, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0],
                "mean": [0.0, -2.5, 0.0, 2.0, 4.5, 6.5, 7.5, 8.5, 8.5],
                "stopped_mean": [-5.0, -3.0, 0.0, -1.0],
                "sd": 2.0, "weight": 0.08, "ar_phi": 0.7, "ar_sd": 1.5, "ar_weight": 0.3,
            },
            "vib": None,
        },
    }


def _synthetic_track_ride(
    st_indices: list[int],
    *,
    mid_hold_leg: int | None = None,
    compass_offset_deg: float = 0.0,
    seed: int = 7,
):
    """Build synthetic sensor frames (`f`), `Stop` labels, and `FrameLabels` for a resting
    phone riding sequentially through `st_indices` on the real track map."""
    tr = trackmod.load()
    direction = trackmod.SOUTH if st_indices[-1] > st_indices[0] else trackmod.NORTH
    prof = tr.profile(direction)
    stands = tr.stand(direction)

    # Construct per-second speed, mode, position, and chimes across legs
    v_parts, mode_parts, oc_parts, cc_parts = [], [], [], []
    stop_spans = []
    t_cur = 0

    def _add_stop(dur_open: int = 12, dur_close: int = 6):
        nonlocal t_cur
        # 2 s arrive + 5 s open chime + dur_open open + 5 s close chime + dur_close closed
        n = 2 + 5 + dur_open + 5 + dur_close
        oc = np.zeros(n, np.float32); oc[2:7] = 0.9
        cc = np.zeros(n, np.float32); cc[7 + dur_open:12 + dur_open] = 0.9
        md = np.full(n, PRE, int)
        md[2:7] = OPEN_CHIME
        md[7:7 + dur_open] = OPEN
        md[7 + dur_open:12 + dur_open] = CLOSE_CHIME
        v_parts.append(np.zeros(n))
        mode_parts.append(md)
        oc_parts.append(oc)
        cc_parts.append(cc)
        stop_spans.append((t_cur, t_cur + 2, t_cur + 7, t_cur + 7 + dur_open, t_cur + 12 + dur_open, t_cur + n))
        t_cur += n

    def _trapezoid(dist_m: float, v_max: float = 28.0, a: float = 0.8) -> np.ndarray:
        t_ramp = int(round(v_max / a))
        d_ramp = a * t_ramp * t_ramp
        if d_ramp >= dist_m:
            t_ramp = max(5, int(round(math.sqrt(dist_m / a))))
            v_up = np.linspace(0.0, a * t_ramp, t_ramp, endpoint=False)
            v_dn = np.linspace(a * t_ramp, 0.0, t_ramp, endpoint=False)
            v = np.r_[v_up, v_dn]
        else:
            t_flat = max(1, int(round((dist_m - d_ramp) / v_max)))
            v = np.r_[np.linspace(0.0, v_max, t_ramp, endpoint=False),
                      np.full(t_flat, v_max),
                      np.linspace(v_max, 0.0, t_ramp, endpoint=False)]
        return v * (dist_m / max(float(v.sum()), 1.0))

    _add_stop()
    for leg_i, (sa, sb) in enumerate(zip(st_indices[:-1], st_indices[1:])):
        leg_dist = float(abs(stands[sb] - stands[sa]))
        if mid_hold_leg is not None and leg_i == mid_hold_leg:
            v1 = _trapezoid(0.55 * leg_dist, v_max=22.0)
            v_hold = np.zeros(35)
            v2 = _trapezoid(0.45 * leg_dist, v_max=22.0)
            v_leg = np.r_[v1, v_hold, v2]
            m_leg = np.r_[np.full(len(v1), MOVING), np.full(len(v_hold), PRE), np.full(len(v2), MOVING)]
        else:
            v_leg = _trapezoid(leg_dist)
            m_leg = np.full(len(v_leg), MOVING)
        v_parts.append(v_leg)
        mode_parts.append(m_leg)
        oc_parts.append(np.zeros(len(v_leg), np.float32))
        cc_parts.append(np.zeros(len(v_leg), np.float32))
        t_cur += len(v_leg)
        _add_stop()

    v = np.concatenate(v_parts)
    mode = np.concatenate(mode_parts)
    open_ch = np.concatenate(oc_parts)
    close_ch = np.concatenate(cc_parts)
    T = len(v)

    s_true = stands[st_indices[0]] + direction * np.cumsum(v)
    curv = direction * prof.curvature_at(s_true)
    yaw_true = v * curv
    theta = np.cumsum(np.r_[0.0, yaw_true[:-1]])
    dv = np.r_[np.diff(v), 0.0]

    # Gyro-frame quaternion rotating phone (x=forward, y=left, z=up) into gyro frame
    # Note: phone forward in gyro frame is u = (cos(theta), sin(theta), 0)
    rng = np.random.default_rng(seed)
    q = np.zeros((T, 4), dtype=np.float64)
    q[:, 2] = np.sin(0.5 * theta)
    q[:, 3] = np.cos(0.5 * theta)
    u = np.c_[np.cos(theta), np.sin(theta), np.zeros(T)]
    across = np.c_[-np.sin(theta), np.cos(theta), np.zeros(T)]
    h = -dv[:, None] * u - (v * yaw_true)[:, None] * across
    acc = h / along.G + np.array([0.0, 0.0, -1.0])[None, :] + rng.normal(0.0, 0.001, (T, 3))

    # Compass attitude: world (x=mag north, y=west, z=up)
    hdg_true = prof.heading_at(s_true, direction)
    hdg_meas = (hdg_true + compass_offset_deg) % 360.0
    world_yaw = np.radians(-(hdg_meas - trackmod.DECLINATION_DEG))
    att_q = np.zeros((T, 4), dtype=np.float64)
    att_q[:, 2] = np.sin(0.5 * world_yaw)
    att_q[:, 3] = np.cos(0.5 * world_yaw)

    # Spectra & levels consistent with speed v
    f_tone = np.arange(0.0, 600.0, 2.0)
    f_acc = np.arange(0.0, 50.0, 0.25)
    tone_spec = np.zeros((T, len(f_tone)), np.float32)
    accel_spec = np.zeros((T, len(f_acc)), np.float32)
    mv_idx = np.flatnonzero(v >= 2.0)
    t_bins = np.clip(np.round(10.0 * v[mv_idx] / 2.0).astype(int), 1, len(f_tone) - 1)
    w_bins = np.clip(np.round(0.5 * v[mv_idx] / 0.25).astype(int), 1, len(f_acc) - 1)
    tone_spec[mv_idx, t_bins] = 18.0
    accel_spec[mv_idx, w_bins] = 16.0

    # Lateral sway covariance (anisotropic along across-track axis while moving)
    C3 = np.zeros((T, 3, 3), dtype=np.float32)
    for t in range(T):
        if v[t] > 3.0:
            c = across[t]
            C3[t] = (0.04 * np.outer(c, c) + 0.002 * np.eye(3)).astype(np.float32)
        else:
            C3[t] = (1e-6 * np.eye(3)).astype(np.float32)

    rumble_db = np.where(v > 0.5, -45.0 + np.interp(v, [0, 1.5, 5, 10, 15, 20, 25, 30, 35],
                                                    [0, -2.5, 0, 2, 4.5, 6.5, 7.5, 8.5, 8.5]),
                         np.where(mode == PRE, -50.0, -45.0)).astype(np.float32)
    vib_db = np.where(v > 1.0, -40.0, -65.0).astype(np.float32)

    f = {
        "open_chime": open_ch, "close_chime": close_ch,
        "tone_spec": tone_spec, "tone_f": f_tone,
        "accel_spec": accel_spec, "accel_f": f_acc,
        "_steady_tone_spec": tone_spec.copy(), "_steady_accel_spec": accel_spec.copy(),
        "rumble_db": rumble_db, "vib_db": vib_db,
        "gyro_rms": np.full(T, -2.3, np.float32),
        "acc_frame": acc.astype(np.float32), "frame_q": q.astype(np.float32),
        "acc_live": acc.astype(np.float32), "live_q": q.astype(np.float32),
        "live_ok": np.ones(T, bool),
        "sway_cov_live": C3, "sway_cov_frame": C3.copy(),
        "att_q": att_q.astype(np.float32),
        "mag_accuracy": np.full(T, 2, np.int8),
    }
    stops = [
        Stop(tr.stations[st_i], float(a), float(o0), float(o1), float(c0), float(c1), float(dep))
        for st_i, (a, o0, o1, c0, c1, dep) in zip(st_indices, stop_spans)
    ]
    lab = FrameLabels(
        v=v, confident=np.ones(T, bool), mode=mode, on_train=np.ones(T, int),
        phone=np.zeros(T, int), leg=np.full(T, ""), source=np.full(T, "accel"),
    )
    return f, stops, lab


def test_pf_strict_causality_and_wheel_lag_safety():
    """Mutating all future frames (> t1) and zeroing wheel_ll on the unsettled tail
    [t1 - WHEEL_LAG + 1 .. t1] must leave infer(..., localise=True) outputs <= t1 bit-identical."""
    tr = trackmod.load()
    p = _synthetic_params()
    f, stops, _ = _synthetic_track_ride([4, 5, 6], seed=11)
    pats = patterns.unknown_only(len(tr.stations), p_skip=0.05)
    t1 = int(stops[1].t_open) + 8  # right after stop-1 door snap + 1-leg causal rewind

    res0 = infer.infer(p, f, localise=True, patterns=pats, pf_seed=0)
    assert res0.loc_online is not None

    # 1. Mutate ALL features strictly after t1
    rng = np.random.default_rng(99)
    f_mut = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in f.items()}
    f_mut["acc_live"][t1 + 1:] = rng.normal(0.0, 1.0, f_mut["acc_live"][t1 + 1:].shape).astype(np.float32)
    f_mut["live_q"][t1 + 1:] = np.array([0.5, 0.5, 0.5, 0.5], np.float32)
    f_mut["sway_cov_live"][t1 + 1:] = 9.0
    f_mut["open_chime"][t1 + 1:] = 1.0
    f_mut["close_chime"][t1 + 1:] = 1.0
    f_mut["rumble_db"][t1 + 1:] = -10.0
    f_mut["gyro_rms"][t1 + 1:] = 0.5
    f_mut["_steady_tone_spec"][t1 + 1:] = 25.0
    f_mut["_steady_accel_spec"][t1 + 1:] = 25.0
    f_mut["att_q"][t1 + 1:] = np.array([0.0, 0.0, 1.0, 0.0], np.float32)
    f_mut["mag_accuracy"][t1 + 1:] = -1

    res_mut = infer.infer(p, f_mut, localise=True, patterns=pats, pf_seed=0)
    assert np.allclose(res0.alpha_now[:t1 + 1], res_mut.alpha_now[:t1 + 1], atol=1e-12)
    assert np.allclose(res0.loc_online.now_p[:t1 + 1], res_mut.loc_online.now_p[:t1 + 1], atol=1e-12)
    assert np.allclose(res0.loc_online.pattern_p[:t1 + 1], res_mut.loc_online.pattern_p[:t1 + 1], atol=1e-12)
    assert np.allclose(res0.loc_online.s_mean[:t1 + 1], res_mut.loc_online.s_mean[:t1 + 1], atol=1e-12, equal_nan=True)

    # 2. Zero wheel_ll on unsettled tail [t1 - WHEEL_LAG + 1 .. t1]
    s_end = t1 - infer.WHEEL_LAG
    orig_wheel = emissions.wheel_ll

    def _masked_wheel(pm, fm, ph):
        wl = orig_wheel(pm, fm, ph).copy()
        wl[s_end + 1:] = 0.0
        return wl

    emissions.wheel_ll = _masked_wheel
    try:
        res_w = infer.infer(p, f, localise=True, patterns=pats, pf_seed=0)
    finally:
        emissions.wheel_ll = orig_wheel

    assert np.allclose(res0.alpha_now[:t1 + 1], res_w.alpha_now[:t1 + 1], atol=1e-12)
    assert np.allclose(res0.loc_online.now_p[:t1 + 1], res_w.loc_online.now_p[:t1 + 1], atol=1e-12)


def test_pf_online_and_hindsight_localise_ride_with_signal_hold():
    """On a synthetic 3-leg ride with a 35-second closed-door signal hold mid-Leg 2:
    - Online PF locks onto the true station/direction with zero lost/wrong time and does
      not falsely snap on the signal hold.
    - Hindsight PF recovers all 4 real stops, marks the signal hold as false (-1), and
      reports high P(path) and valid s_smooth."""
    tr = trackmod.load()
    p = _synthetic_params()
    st_seq = [10, 11, 12, 13]
    f, stops, lab = _synthetic_track_ride(st_seq, mid_hold_leg=1, seed=13)
    pats = patterns.unknown_only(len(tr.stations), p_skip=0.05)

    res = infer.infer(p, f, localise=True, patterns=pats, pf_seed=0)
    legs = evaluate.legs(res, lab, stops, {"ride": "syn", "variant": "all"})
    trace = {}
    row = evaluate.ride(res, f, lab, stops, legs, {"ride": "syn", "variant": "all"}, trace, patterns=pats)

    assert row["loc_filt_time_to_fix_s"] is not None
    assert row["loc_filt_lost_s"] == 0.0
    assert row["loc_filt_confident_wrong_s"] == 0.0
    assert row["loc_hindsight_stops_missing"] == 0
    assert row["loc_hindsight_stops_spurious"] == 0
    assert row["loc_hindsight_path_p"] > 0.95

    hr = pf.localise_hindsight(res, f, pats, seed=0)
    assert hr.loc.path_dir == 0
    assert np.isfinite(hr.s_smooth).all()
    assert abs(hr.delta_smooth) < 25.0  # synthetic phone sits at train center (delta = 0)


def test_pf_backwards_compass_does_not_prevent_lock():
    """A static 180-degree reversed compass must not permanently prevent online or hindsight
    PF from locking onto the true direction and stations once distances and yaw speak."""
    tr = trackmod.load()
    p = _synthetic_params()
    st_seq = [8, 9, 10, 11]
    f, stops, lab = _synthetic_track_ride(st_seq, compass_offset_deg=180.0, seed=17)
    pats = patterns.unknown_only(len(tr.stations), p_skip=0.05)

    res = infer.infer(p, f, localise=True, patterns=pats, pf_seed=0)
    legs = evaluate.legs(res, lab, stops, {"ride": "syn_rev", "variant": "all"})
    row = evaluate.ride(res, f, lab, stops, legs, {"ride": "syn_rev", "variant": "all"}, patterns=pats)

    assert row["loc_filt_time_to_fix_s"] is not None
    assert row["loc_hindsight_stops_missing"] == 0
    assert row["loc_hindsight_stops_spurious"] == 0
    assert row["loc_hindsight_path_p"] > 0.9


def test_evaluate_p_true_supports_1hz_online_localisation():
    """evaluate._p_true scores 1 Hz OnlineLocalisation directly (supporting mid-leg fixes)."""
    tr = trackmod.load()
    n_st = len(tr.stations)
    names = tr.stations[3:5]  # southbound (dir 0)
    T = 400
    stops = [
        Stop(names[0], 50.0, 52.0, 54.0, 75.0, 77.0, 80.0),
        Stop(names[1], 300.0, 302.0, 304.0, 325.0, 327.0, 330.0),
    ]
    mode = np.full(T, UNKNOWN)
    mode[80:300] = MOVING
    lab = FrameLabels(v=np.full(T, np.nan), confident=np.zeros(T, bool), mode=mode,
                      on_train=np.ones(T, int), phone=np.zeros(T, int),
                      leg=np.full(T, ""), source=np.full(T, ""))

    now_p = np.zeros((T, n_st, 2))
    # Uncertain from t=52..149, mid-leg fix on true station 3 (south) at t=150..299,
    # then wrong confident call on station 10 at t=200..209, then station 4 at t=300..399
    now_p[52:150, 3, 0] = 0.4
    now_p[52:150, 8, 0] = 0.6
    now_p[150:200, 3, 0] = 0.95
    now_p[200:210, 10, 0] = 0.96
    now_p[210:300, 3, 0] = 0.95
    now_p[300:, 4, 0] = 0.99

    loc = pf.OnlineLocalisation(
        now_p=now_p, pattern_p=np.ones((T, 1)),
        t_stop=np.array([52, 302]), leg_m=np.array([3000.0]),
        s_mean=np.full(T, np.nan), s_sd=np.full(T, np.nan),
        delta_mean=np.full(T, np.nan), delta_sd=np.full(T, np.nan),
        patterns=patterns.unknown_only(n_st), t_start=52,
    )
    wrong = np.zeros(T, bool)
    p = evaluate._p_true(loc, stops, lab, T, wrong=wrong)
    assert np.all(p[:52] == 0.0)
    assert p[150] == 0.95
    assert wrong[200:210].all()
    assert not wrong[150:200].any() and not wrong[210:330].any()
    assert p[310] == 0.99
