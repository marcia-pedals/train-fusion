"""Stop rows: with door chimes, with only some of them, and without any (this car's doors shut);
manual wheel taps; non-station holds; local gyro-frame wheel-time detection; and the train's
mode they give per frame (labels/frames.py: stop_modes)."""

from types import SimpleNamespace

import numpy as np

from common.dsp import integrate_gyro, quat_rotate
from labels.load import Hold, Stop, match_manual_wheel_taps
from labels.stop_times_accel import detect_wheel_times, refine_hold_bounds

nan = np.nan


def test_a_stop_without_door_chimes_stands_from_wheels_stop_to_wheels_start():
    st = Stop("X", 10.0, nan, nan, nan, nan, 90.0)
    assert not st.doors
    assert (st.t_still, st.t_leave) == (10.0, 90.0)


def test_a_stop_with_chimes_falls_back_on_them_where_wheel_times_are_blank():
    st = Stop("X", nan, 12.0, 18.0, 40.0, 48.0, nan)
    assert st.doors
    assert (st.t_still, st.t_leave) == (12.0, 48.0)


def test_boarding_through_open_doors_still_has_doors():
    st = Stop("X", nan, nan, nan, 40.0, 48.0, 60.0)  # only the door-close chime heard
    assert st.doors


def test_a_ride_ending_on_the_train_runs_on_after_its_last_departure():
    from labels.frames import CLOSE_CHIME, MOVING, OPEN, POST, PRE, UNKNOWN, stop_modes

    stops = [Stop("A", 10.0, 12.0, 18.0, 40.0, 48.0, 55.0),
             Stop("B", 100.0, 102.0, 108.0, 130.0, 138.0, 145.0)]  # the recording ends at 160 s
    mode = stop_modes(stops, 160)
    assert mode[5] == UNKNOWN  # before the first stop: not labelled
    assert (mode[10], mode[20], mode[45], mode[50], mode[60]) == (PRE, OPEN, CLOSE_CHIME, POST, MOVING)
    assert (mode[140], mode[150], mode[159]) == (POST, MOVING, MOVING)


def test_a_ride_ending_at_its_last_stop_leaves_the_rest_to_the_doors():
    from labels.frames import MOVING, OPEN, stop_modes

    stops = [Stop("A", 10.0, 12.0, 18.0, 40.0, 48.0, 55.0),
             Stop("B", 100.0, 102.0, 108.0, nan, nan, nan)]  # walks away before the doors close
    mode = stop_modes(stops, 160)
    assert (mode[60], mode[150], mode[159]) == (MOVING, OPEN, OPEN)


def test_non_station_hold_overrides_moving_as_pre():
    from labels.frames import MOVING, PRE, stop_modes

    stops = [Stop("A", 10.0, 12.0, 18.0, 40.0, 48.0, 55.0),
             Stop("B", 150.0, 152.0, 158.0, 180.0, 188.0, 195.0)]
    holds = [Hold(80.0, 110.0, "A > B", "signal hold")]
    mode = stop_modes(stops, 210, holds)
    assert mode[70] == MOVING
    assert (mode[80], mode[95], mode[109]) == (PRE, PRE, PRE)
    assert mode[115] == MOVING


def test_non_station_hold_bounds_moving_when_next_arrival_unlabelled():
    from labels.frames import MOVING, PRE, UNKNOWN, stop_modes

    stops = [Stop("A", 10.0, 12.0, 18.0, 40.0, 48.0, 55.0),
             Stop("B", nan, 200.0, 206.0, 220.0, 228.0, nan)]
    holds = [
        Hold(80.0, 110.0, "A > B", "first hold"),
        Hold(140.0, 160.0, "A > B", "second hold"),
    ]
    mode = stop_modes(stops, 240, holds)
    assert (mode[55], mode[79]) == (MOVING, MOVING)
    assert (mode[80], mode[109]) == (PRE, PRE)
    assert (mode[110], mode[139]) == (MOVING, MOVING)
    assert (mode[140], mode[159]) == (PRE, PRE)
    # after the last hold, arrival at B is unlabelled -> UNKNOWN until B's open chime
    assert (mode[160], mode[199]) == (UNKNOWN, UNKNOWN)


def test_match_manual_wheel_taps():
    stops = [
        Stop("A", nan, 100.0, 106.0, 130.0, 138.0, nan),
        Stop("B", nan, 300.0, 306.0, 325.0, 333.0, nan),
    ]
    # arrival before A, departure after A, stray tap mid-leg, arrival before B
    arr, dep, unmatched = match_manual_wheel_taps([97.8, 144.2, 215.0, 298.1], stops)
    assert arr[0] == 97.8 and dep[0] == 144.2
    assert arr[1] == 298.1 and np.isnan(dep[1])
    assert unmatched == [215.0]


def _synthetic_stop_rec(t_arr: float, t_dep: float, dur: float = 120.0, turn_rate: float = 0.05):
    """Synthetic recording with a smoothly rotating phone (simulating a held phone):
    braking -0.6 m/s^2 until t_arr, standing, then traction +0.6 m/s^2 from t_dep."""
    fs = 100.0
    t = np.arange(0.0, dur, 1.0 / fs)
    # Slow continuous yaw/tilt in device frame
    rot = np.column_stack([
        turn_rate * np.sin(0.2 * t),
        turn_rate * np.cos(0.15 * t),
        0.5 * turn_rate * np.sin(0.1 * t),
    ])
    q_world = integrate_gyro(rot, fs)  # phone -> world
    # World-frame specific force: gravity +z, longitudinal accel along +x
    a_long = np.zeros_like(t)
    a_long[(t >= t_arr - 12.0) & (t < t_arr)] = -0.6
    a_long[(t >= t_dep) & (t < t_dep + 12.0)] = +0.6
    f_world = np.column_stack([a_long / 9.80665, np.zeros_like(t), np.ones_like(t)])
    # Rotate world -> phone using conjugate quaternion
    q_inv = q_world.copy()
    q_inv[:, :3] *= -1.0
    a_phone = quat_rotate(q_inv, f_world)
    return SimpleNamespace(
        accel=(t, a_phone),
        gyro=(t, rot),
        device_motion={"t": t, "rot": rot},
        has=lambda name: name == "device_motion",
    )


def test_local_gyro_wheel_times_recover_held_stop_and_reject_high_turn():
    rec_calm = _synthetic_stop_rec(t_arr=40.0, t_dep=75.0, turn_rate=0.05)
    wt = detect_wheel_times(rec_calm, t_open=42.5, t_close=62.0, t_close_end=70.0)
    assert abs(wt.t_arrive - 40.0) < 0.35
    assert abs(wt.t_depart - 75.0) < 0.35

    rec_wild = _synthetic_stop_rec(t_arr=40.0, t_dep=75.0, turn_rate=0.8)
    wt_wild = detect_wheel_times(rec_wild, t_open=42.5, t_close=62.0, t_close_end=70.0)
    assert np.isnan(wt_wild.t_arrive) and np.isnan(wt_wild.t_depart)


def test_local_gyro_wheel_times_do_not_inject_bias_on_slowly_tilting_held_phone():
    """A calmly held phone tilting slowly during dwell (gm ~ 0.02 rad/s, std ~ 0.01 rad/s)
    must keep OS-calibrated device_motion rot intact instead of subtracting dwell mean."""
    fs = 100.0
    t = np.arange(0.0, 140.0, 1.0 / fs)
    # Slow pitch tilt during dwell (0.005 rad/s mean + 0.015 rad/s hand tremor)
    rot = np.column_stack([
        0.005 * ((t >= 55.0) & (t <= 72.0)) + 0.015 * np.sin(2.0 * np.pi * 0.7 * t),
        0.012 * np.cos(2.0 * np.pi * 0.5 * t),
        0.010 * np.sin(2.0 * np.pi * 0.3 * t),
    ])
    q_world = integrate_gyro(rot, fs)
    a_long = np.zeros_like(t)
    a_long[(t >= 28.0) & (t < 40.0)] = -0.6
    a_long[(t >= 80.0) & (t < 95.0)] = +0.5
    f_world = np.column_stack([a_long / 9.80665, np.zeros_like(t), np.ones_like(t)])
    q_inv = q_world.copy()
    q_inv[:, :3] *= -1.0
    a_phone = quat_rotate(q_inv, f_world)
    rec = SimpleNamespace(
        accel=(t, a_phone),
        gyro=(t, rot),
        device_motion={"t": t, "rot": rot},
        has=lambda name: name == "device_motion",
    )
    wt = detect_wheel_times(rec, t_open=42.5, t_close=62.0, t_close_end=70.0)
    assert abs(wt.t_arrive - 40.0) < 0.35
    assert abs(wt.t_depart - 80.0) < 0.35


def test_refine_hold_bounds_recovers_calm_edges():
    rec = _synthetic_stop_rec(t_arr=40.0, t_dep=75.0, turn_rate=0.03)
    ns, ts_turn, ne, te_turn = refine_hold_bounds(rec, 38.0, 77.0)
    assert abs(ns - 40.0) < 0.35 and ts_turn < 0.35
    assert abs(ne - 75.0) < 0.35 and te_turn < 0.35


def test_accel_leg_splits_at_mid_leg_hold_without_grade_drift_clipping():
    """A mid-leg hold on a grade dip must zero velocity on the hold without clipping
    adjacent braking/acceleration to 0 or injecting a parabolic arch."""
    from labels.build_speed import accel_leg

    fs = 100.0
    t = np.arange(0.0, 200.0, 1.0 / fs)
    # Dep at 20 s, short 3 s hold at 90..93 s, arr at 180 s
    # Sub-leg 1 (20..90): +0.5 for 20 s -> 10 m/s, coast 30 s, -0.5 for 20 s -> 0 m/s
    # Hold (90..93): 0 m/s
    # Sub-leg 2 (93..180): +0.5 for 20 s -> 10 m/s, coast 47 s, -0.5 for 20 s -> 0 m/s
    a_true = np.zeros_like(t)
    a_true[(t >= 20.0) & (t < 40.0)] = +0.5
    a_true[(t >= 70.0) & (t < 90.0)] = -0.5
    a_true[(t >= 93.0) & (t < 113.0)] = +0.5
    a_true[(t >= 160.0) & (t < 180.0)] = -0.5
    # Local -0.10 m/s^2 downhill grade around the hold (65..115 s) while platforms are level
    grade = np.where((t >= 65.0) & (t <= 115.0), -0.10, 0.0)
    a_phone = np.column_stack([(a_true + grade) / 9.80665, np.zeros_like(t), np.ones_like(t)])
    rec = SimpleNamespace(accel=(t, a_phone))

    tt, v = accel_leg(rec, (0.0, 200.0), 20.0, 180.0, holds=[Hold(90.0, 93.0, "A > B")])
    assert v.min() > -0.15
    # Exact 0 inside hold
    in_hold = (tt > 90.0) & (tt < 93.0)
    assert np.all(v[in_hold] == 0.0)
    # Active braking right before hold (87 s: ~1.5 m/s) and acceleration right after (96 s: ~1.5 m/s)
    assert 1.0 < float(np.interp(87.0, tt, v)) < 2.2
    assert 1.0 < float(np.interp(96.0, tt, v)) < 2.2


def test_review_speed_classifies_and_applies_fixes_preserving_dwell_hold_and_good_accel(tmp_path):
    import csv
    from labels.frames import FrameLabels, MOVING
    from labels.review_speed import apply_fixes, classify_leg, review_legs_from_series
    from maps import track

    tr = track.load()
    # Pick 3 consecutive stations from the track map for realistic map distances
    s0, s1, s2 = tr.stations[0], tr.stations[1], tr.stations[2]
    d1 = float(tr.leg_m(0, 1))
    d2 = float(tr.leg_m(1, 2))
    # Build synthetic 2-leg ride:
    #   Leg 1 (s0 -> s1): accel leg, clean match -> OK (must stay accel)
    #   Leg 2 (s1 -> s2): tone leg with low confidence and mid-leg hold -> FILL (must become smooth, hold untouched)
    n1, n2 = 120, 200
    T = 20 + n1 + 20 + n2 + 20
    v_lab = np.zeros(T)
    conf = np.ones(T, bool)
    src = np.full(T, "dwell", dtype=object)
    leg = np.full(T, "", dtype=object)

    l1_sl = slice(20, 20 + n1)
    v_lab[l1_sl] = d1 / n1
    src[l1_sl] = "accel"
    leg[l1_sl] = f"{s0} > {s1}"

    l2_sl = slice(40 + n1, 40 + n1 + n2)
    v_lab[l2_sl] = d2 / (n2 - 20)
    src[l2_sl] = "tone"
    conf[l2_sl] = False
    conf[40 + n1 + 40:40 + n1 + 80] = True
    leg[l2_sl] = f"{s1} > {s2}"
    # Mid-leg hold inside leg 2
    h_sl = slice(40 + n1 + 100, 40 + n1 + 120)
    v_lab[h_sl] = 0.0
    src[h_sl] = "hold"
    conf[h_sl] = True

    lab = FrameLabels(
        v=v_lab, confident=conf, mode=np.where(src == "dwell", 3, MOVING),
        on_train=np.ones(T, int), phone=np.zeros(T, int), leg=leg, source=src,
    )
    stops = [
        Stop(s0, 5.0, 6.0, 10.0, 15.0, 19.0, 20.0),
        Stop(s1, float(20 + n1), float(21 + n1), float(25 + n1), float(35 + n1), float(39 + n1), float(40 + n1)),
        Stop(s2, float(40 + n1 + n2), float(41 + n1 + n2), float(45 + n1 + n2), nan, nan, nan),
    ]
    # Smoothed speed matches both legs within 1%
    v_sm = v_lab.copy() * 1.008
    v_sm[h_sl] = 0.0
    v_sd = np.full(T, 0.25)
    p_mov = np.where(v_sm > 0.1, 0.99, 0.01)

    legs = review_legs_from_series(stops, lab, v_sm, v_sd, p_mov)
    assert [lr.status for lr in legs] == ["OK", "FILL"]
    assert abs(legs[1].v_smooth_scaled.sum() - d2) < 1e-6

    # Broken accel leg -> FIX; huge smooth error on tone leg -> CHECK
    assert classify_leg("accel", 1.0, 0.005, 0.2, 2.0, 5.5, 40) == "FIX"
    assert classify_leg("tone", 0.3, -0.25, 0.4, 1.0, 3.0, 10) == "CHECK"

    # Write speed.csv and apply fixes
    sp_path = tmp_path / "speed.csv"
    with sp_path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["t", "v_mps", "source", "confident", "leg"])
        for i in range(T):
            w.writerow([f"{i + 0.5:.1f}", f"{v_lab[i]:.2f}", src[i], int(conf[i]), leg[i]])

    applied = apply_fixes(sp_path, legs)
    assert applied == [2]
    rows = list(csv.DictReader(sp_path.open()))
    # Leg 1 stayed accel; dwell stayed dwell; hold stayed hold; leg 2 moving rows became smooth & confident=1
    assert all(rows[i]["source"] == "accel" for i in range(20, 20 + n1))
    assert all(rows[i]["source"] == "dwell" for i in range(0, 20))
    assert all(rows[i]["source"] == "hold" and rows[i]["v_mps"] == "0.00" for i in range(h_sl.start, h_sl.stop))
    l2_moving = [i for i in range(l2_sl.start, l2_sl.stop) if not (h_sl.start <= i < h_sl.stop)]
    assert all(rows[i]["source"] == "smooth" and rows[i]["confident"] == "1" for i in l2_moving)
    assert abs(sum(float(rows[i]["v_mps"]) for i in l2_moving) - d2) < 1.0
