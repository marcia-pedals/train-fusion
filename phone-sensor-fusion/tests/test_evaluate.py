"""Scoring the hindsight localiser's path against labelled stops."""

import numpy as np

from labels.load import Stop
from maps import track as trackmod
from model import evaluate

nan = np.nan


def _stops(names):
    """Labelled stops at those stations, 200 s apart, each standing 100 s to 130 s."""
    return [Stop(name, 100.0 + 200 * i, nan, nan, nan, nan, 130.0 + 200 * i) for i, name in enumerate(names)]


def test_a_stop_at_the_right_time_but_the_wrong_station_is_missing_and_spurious():
    tr = trackmod.load()
    names = tr.stations[3:6]  # southbound: station index increasing
    stops = _stops(names)
    t = np.array([110, 310, 510])
    right = np.array([3, 4, 5])
    T = 800
    assert evaluate._stop_scores(t, right, 0, stops, T) == {"loc_hindsight_stops_missing": 0, "loc_hindsight_stops_spurious": 0}
    wrong = np.array([3, 7, 5])
    assert evaluate._stop_scores(t, wrong, 0, stops, T) == {"loc_hindsight_stops_missing": 1, "loc_hindsight_stops_spurious": 1}
    # the right stations the wrong way round: nothing found
    assert evaluate._stop_scores(t, right, 1, stops, T) == {"loc_hindsight_stops_missing": 3, "loc_hindsight_stops_spurious": 3}
    # an extra stop between two labelled ones, and one labelled stop with no stop at all
    assert evaluate._stop_scores(np.array([110, 200, 510]), np.array([3, 4, 5]), 0, stops, T) == \
        {"loc_hindsight_stops_missing": 1, "loc_hindsight_stops_spurious": 1}
