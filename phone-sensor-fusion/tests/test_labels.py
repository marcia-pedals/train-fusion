"""Stop rows: with door chimes, with only some of them, and without any (this car's doors shut);
and the train's mode they give per frame (labels/frames.py: stop_modes)."""

import numpy as np

from labels.load import Stop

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
