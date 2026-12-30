"""Scoring the hindsight localiser's path and causal localiser against labelled stops."""

import numpy as np

from labels.frames import FrameLabels, MOVING, OPEN, PRE, UNKNOWN
from labels.load import Stop
from maps import track as trackmod
from model import evaluate, states, stations
from model.infer import Result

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


def _lab(T, moving_ranges=()):
    mode = np.full(T, UNKNOWN)
    for a, b in moving_ranges:
        mode[a:b] = MOVING
    return FrameLabels(v=np.full(T, nan), confident=np.zeros(T, bool), mode=mode,
                       on_train=np.ones(T, int), phone=np.zeros(T, int),
                       leg=np.full(T, ""), source=np.full(T, ""))


def _loc_with_calls(tr, calls):
    """calls: list of (t_stop, station_idx, direction)."""
    n = len(tr.stations)
    J = len(calls)
    now = np.zeros((J, n, 2))
    for j, (_, a, d) in enumerate(calls):
        now[j, a, d] = 0.99
    return stations.Localisation(
        t_stop=np.array([t for t, _, _ in calls], int),
        leg_m=np.zeros(max(J - 1, 0)), filt=now, smooth=now,
        p_real_filt=np.ones(J), p_real=np.ones(J), now_filt=now,
    )


def test_p_true_allows_early_arrival_within_pad_and_unlabelled_pre_open():
    tr = trackmod.load()
    names = tr.stations[3:6]  # southbound (dir 0)
    T = 700
    # Stop 0: boarding at 100..130; Stop 1: labelled t_arrive=300; Stop 2: unlabelled t_arrive, t_open=510
    stops = [
        Stop(names[0], 100.0, 102.0, 104.0, 125.0, 127.0, 130.0),
        Stop(names[1], 300.0, 302.0, 304.0, 325.0, 327.0, 330.0),
        Stop(names[2], nan, 510.0, 512.0, 535.0, 537.0, nan),
    ]
    lab = _lab(T, moving_ranges=((130, 300), (330, 498)))

    # Calling stop 1 at t=296 (4 s before labelled t_arrive=300) and stop 2 at t=500 (10 s before
    # unlabelled t_open=510, after last moving frame 498): both count as right.
    loc_ok = _loc_with_calls(tr, [(102, 3, 0), (296, 4, 0), (500, 5, 0)])
    wrong = np.zeros(T, bool)
    p = evaluate._p_true(loc_ok, stops, lab, T, wrong=wrong)
    assert not wrong[130:537].any()
    assert (p[130:537] > 0.9).all()

    # Calling stop 1 way too early (t=280, 20 s before labelled t_arrive=300) is still wrong
    loc_too_early = _loc_with_calls(tr, [(102, 3, 0), (280, 4, 0), (500, 5, 0)])
    wrong2 = np.zeros(T, bool)
    evaluate._p_true(loc_too_early, stops, lab, T, wrong=wrong2)
    assert wrong2[280:295].all()
    assert not wrong2[295:537].any()

    # Calling stop 2 far too early on a leg with NO moving labels (t=400, > PRE_MAX_S + PAD_S before t_open=510)
    lab_unlabelled = _lab(T, moving_ranges=((130, 300),))
    loc_unlab_early = _loc_with_calls(tr, [(102, 3, 0), (305, 4, 0), (400, 5, 0)])
    wrong3 = np.zeros(T, bool)
    evaluate._p_true(loc_unlab_early, stops, lab_unlabelled, T, wrong=wrong3)
    assert wrong3[400:485].all()
    assert not wrong3[485:537].any()

    # Wrong station inside the arrival window is still confidently wrong
    loc_wrong_st = _loc_with_calls(tr, [(102, 3, 0), (297, 8, 0)])
    wrong4 = np.zeros(T, bool)
    evaluate._p_true(loc_wrong_st, stops, lab, T, wrong=wrong4)
    assert wrong4[297:330].all()


def test_moving_err_s_excludes_switch_pad_unknown_and_off_train():
    T = 100
    mode = np.full(T, UNKNOWN)
    mode[10:30] = OPEN    # stopped at first stop
    mode[30:60] = MOVING  # switch at 30: excludes [27, 33)
    mode[60:80] = PRE     # hold (stopped): switch at 60 excludes [57, 63), ends at 80 (unknown) excludes [77, 80)
    on_train = np.ones(T, int)
    on_train[10:15] = 0   # off-train -> treated as unknown, so [15, 18) also excluded

    lab = FrameLabels(v=np.full(T, nan), confident=np.zeros(T, bool), mode=mode,
                      on_train=on_train, phone=np.zeros(T, int),
                      leg=np.full(T, ""), source=np.full(T, ""))
    keep, is_moving = evaluate._moving_eval_mask(lab, pad=3)

    # Kept ranges inside [10, 80): stopped [18, 27), moving [33, 57), stopped [63, 77)
    expected_keep = np.zeros(T, bool)
    expected_keep[18:27] = True
    expected_keep[33:57] = True
    expected_keep[63:77] = True
    assert np.array_equal(keep[10:80], expected_keep[10:80])

    # Errors only within ±3 s of switches (and off-train) count as 0 s
    p = np.where(is_moving, 0.9, 0.1)
    p[27:33] = 1.0 - p[27:33]
    p[57:63] = 1.0 - p[57:63]
    p[10:18] = 0.99
    assert evaluate._moving_err_s(p, keep, is_moving, 10, 80) == 0.0

    # Missing the whole hold (60:80 predicted moving): counts only the kept interior [63, 77) = 14 s
    p_miss_hold = p.copy()
    p_miss_hold[60:80] = 0.95
    assert evaluate._moving_err_s(p_miss_hold, keep, is_moving, 10, 80) == 14.0

    # Empty / all-excluded range returns None
    assert evaluate._moving_err_s(p, keep, is_moving, 27, 33) is None


def test_legs_reports_filt_and_smooth_moving_err_s():
    tr = trackmod.load()
    T = 200
    stops = [
        Stop(tr.stations[3], 10.0, 12.0, 18.0, 22.0, 28.0, 30.0),
        Stop(tr.stations[4], 150.0, 152.0, 158.0, 162.0, 168.0, 170.0),
    ]
    mode = np.full(T, UNKNOWN)
    mode[10:30] = OPEN
    mode[30:150] = MOVING
    mode[150:170] = PRE
    lab = FrameLabels(v=np.full(T, nan), confident=np.zeros(T, bool), mode=mode,
                      on_train=np.ones(T, int), phone=np.zeros(T, int),
                      leg=np.full(T, ""), source=np.full(T, ""))

    # Filtered is 2 s late at departure (within ±3 s -> 0 s) AND falsely stopped for 5 s mid-leg (80:85)
    # Smoothed is exact everywhere
    alpha = np.zeros((T, states.N))
    gamma = np.zeros((T, states.N))
    for t in range(T):
        sm_mov = 30 <= t < 150
        fi_mov = (32 <= t < 80) or (85 <= t < 152)
        gamma[t, states.N_STOPPED if sm_mov else 0] = 1.0
        alpha[t, states.N_STOPPED if fi_mov else 0] = 1.0

    res = Result(
        v=np.where((np.arange(T) >= 30) & (np.arange(T) < 150), 20.0, 0.0),
        v_sd=np.zeros(T),
        v_filt=np.where((np.arange(T) >= 32) & (np.arange(T) < 152), 20.0, 0.0),
        mode_p=states.mode_probs(gamma),
        path_mode=np.where((np.arange(T) >= 30) & (np.arange(T) < 150), MOVING, OPEN),
        path_v=np.zeros(T),
        path_regime=np.full(T, -1),
        phone=np.zeros(T, int),
        loglik=0.0,
        gamma=gamma,
        alpha=alpha,
    )

    rows = evaluate.legs(res, lab, stops, {"ride": "r", "variant": "all"})
    assert len(rows) == 1
    assert rows[0]["smooth_moving_err_s"] == 0.0
    assert rows[0]["filt_moving_err_s"] == 5.0
