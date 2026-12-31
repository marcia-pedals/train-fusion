"""The tone tracer's window and what it doesn't count as the motor (labels/trace_tone.py)."""

import numpy as np

from labels.load import Hold, Stop
from labels.trace_tone import DF, leg_segments, leg_window, steady_lines

nan = np.nan


def test_a_line_at_one_frequency_is_steady_and_a_sweeping_ridge_is_not():
    rng = np.random.default_rng(0)
    B, T = int(1000 / DF), 4000
    fund = rng.uniform(0, 4, (B, T))  # below LINE_DB: noise
    line = int(490 / DF)
    fund[line, rng.random(T) < 0.15] = 12.0  # lit in 15 % of frames, at one bin
    for t in range(T):  # a ridge sweeping 300..950 Hz and back, once per 400 frames
        fund[int((300 + 650 * abs((t % 400) / 200 - 1)) / DF), t] = 12.0
    on = steady_lines(fund, np.ones(T, bool))
    assert on[line]
    assert not on[int(470 / DF)] and not on[int(510 / DF)]
    assert on.sum() < 20 / DF  # only the line, a few Hz wide


def test_the_motor_holding_line_speed_is_not_taken_for_a_steady_line():
    B, T = int(1010 / DF), 4000
    fund = np.zeros((B, T))
    fund[int(940 / DF), : T // 2] = 12.0  # cruising at one frequency for half the ride
    assert not steady_lines(fund, np.ones(T, bool)).any()


def test_the_leg_runs_from_wheels_start_to_wheels_stop_where_labelled():
    p = Stop("A", nan, 0.0, 6.0, 20.0, 28.0, 40.0)  # stood 12 s after the closing chime
    q = Stop("B", 150.0, 152.0, 158.0, 170.0, 178.0, nan)
    assert leg_window(p, q) == (40.0, 150.0)


def test_without_wheel_times_the_leg_runs_from_chime_to_chime():
    p = Stop("A", nan, 0.0, 6.0, 20.0, 28.0, nan)
    q = Stop("B", nan, 152.0, 158.0, 170.0, 178.0, nan)
    assert leg_window(p, q) == (28.0, 152.0)


def test_leg_segments_splits_at_mid_leg_holds():
    holds = [Hold(5.0, 10.0), Hold(60.0, 75.0), Hold(120.0, 125.0), Hold(200.0, 220.0)]
    assert leg_segments(20.0, 160.0, holds) == [(20.0, 60.0), (75.0, 120.0), (125.0, 160.0)]
    assert leg_segments(20.0, 160.0, []) == [(20.0, 160.0)]
