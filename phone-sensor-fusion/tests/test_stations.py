"""The station layer on a made-up ride: real stops plus one stand that wasn't a stop at a station."""

import numpy as np

from labels.frames import MOVING, OPEN, OPEN_CHIME
from maps import track as trackmod
from model import stations
from model.infer import Result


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
        n = int(round(abs(tr.station_s[b] - tr.station_s[a]) / 15.0))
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
                 path_v=v, path_regime=np.where(mode == MOVING, 1, -1), phone=np.zeros((T, 3)), loglik=0.0)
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
    meas = {"yaw": None, "heading": None, "baro": None}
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
