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
