"""Score a test ride's inference against its labels: the rows of model/schemas.py's tables.

The labels split the ride up; the model never sees them. Each labelled stop has a window:
its labelled times (wheels stop, door chimes, wheels start), widened by PAD_S on both
sides. A leg runs from one labelled stop to the next, and its moving window is the time
between the two stops' windows (it picks the leg's phone state).

Per leg, filtered and smoothed:
  dist_err       the speed summed from the first stop's door opening to the second's,
                 against the map distance between the two stations.
  depart_err_s   when the model has the train pull away from the first stop, against its
  arrive_err_s   labelled wheel start; when it has it come to a stand at the second, against
                 its labelled wheel stop (_wheel_times). Filtered: by the filter's P(moving)
                 at each second, so it includes how late the filter is; smoothed: on the
                 most likely path. Only where the wheel time is labelled (labels/README.md:
                 from the accelerometer where the phone lay still; on a ride in a hand
                 throughout, from an earlier model's own path, so not a measurement).
  moving_err_s   seconds misclassified between moving and stopped (P(moving) > 0.5 vs
                 labelled moving; filtered: mode_p_filt[:, MOVING]; smoothed: mode_p[:, MOVING])
                 over labelled on-train frames at least SWITCH_PAD_S (3 s) away from any
                 switch between moving, stopped, or unlabelled, door opening to door opening.
                 Also computed at ride level from the first stop's door opening to the last's.
(The causal localiser's legs, from speeds smoothed up to each stop it is given, come out
the same as the smoothed ones: it hears of a stop 10 s into the stand, and by then what
comes after no longer changes the leg.)

Per ride:
  the causal localiser (stations.localise(causal=True), on speeds smoothed up to each
  stop): its belief, after each stop
  it is given (stations.stops), about the station and direction of the last real stop (Localisation.now_filt);
  the truth is the last labelled stop's station and the ride's direction (while the ride is
  at a stop, from its first labelled time (the first stop: the start of the recording)
  until the train is known to have left it (_left), that stop and the one before both
  count: the localiser hears of a stop some time into it). Time to fix: from leaving the
  first labelled stop until that belief puts FIX_P on the truth. Lost: after
  that, the seconds it is below LOST_P. Confidently wrong: the seconds its most probable
  station and direction are above FIX_P and not the truth (the app then shows a wrong place
  as "confident"). The belief only changes at its stops for now.
  the localiser in hindsight, given the whole ride (stations.localise(): stops and legs from
  the smoothed belief), and its most likely path (Localisation.path): which of its stops it
  takes for real ones, and at which stations, all at once, against the labelled stops: a
  labelled stop is found if the path has a real stop in its window at its station, in the
  ride's direction; every other real stop in the path is spurious. And how likely the
  model itself finds its path (Localisation.path_p), which needs no labels.
"""

from __future__ import annotations

import numpy as np

from labels import load
from labels.frames import MOVING, PHONE_STATES, UNKNOWN, FrameLabels
from maps import track as trackmod
from model import pf, stations
from model.infer import Result
from model.patterns import StopPattern

PAD_S = 5.0  # a labelled stop's window reaches this far beyond its labelled times
PRE_MAX_S = 20.0  # unlabelled t_arrive: look back at most this far before the stop's first labelled time
SWITCH_PAD_S = 3  # exclude frames within ±3 s of a switch between moving and still
FIX_P = 0.9  # the localiser has a fix once it puts this on the true station and direction
LOST_P = 0.5  # ... and has lost it while that is below this

CONSTANTS = {"pad_s": PAD_S, "switch_pad_s": SWITCH_PAD_S, "fix_p": FIX_P, "lost_p": LOST_P}


def _window(st: load.Stop) -> tuple[int, int]:
    """Frames [t0, t1) of a labelled stop's window."""
    t = st.times
    return int(np.floor(t.min() - PAD_S)), int(np.ceil(t.max() + PAD_S))


def _anchor(st: load.Stop) -> float:
    """When the train is at the stop: the door opening, or (not in the recording) the
    earliest labelled time; it stands still in between, so the choice doesn't matter."""
    return st.t_open if np.isfinite(st.t_open) else float(st.times.min())


def _wheel_times(moving: np.ndarray, fa: int, fb: int) -> tuple[float | None, float | None]:
    """When a leg's wheels start and stop according to `moving` ([T] bool per frame), as
    recording times (frame n's state is at n + 0.5, so a change between frames n - 1 and n
    is at n); None if it never moves. Start: the first moving frame after the first stop's
    anchor frame fa, not counting a run of moving still going on at fa (that is the
    arrival into the first stop, late, not a departure from it). Stop: the frame after the
    last moving one before the second's anchor fb, or after the end of that run if it goes
    on past fb (a late arrival is as late as it is)."""
    while fa < fb and moving[fa]:
        fa += 1
    m = np.flatnonzero(moving[fa:fb])
    if not len(m):
        return None, None
    stop = fa + m[-1] + 1
    while stop < len(moving) and moving[stop]:
        stop += 1
    return float(fa + m[0]), float(stop)


def _moving_eval_mask(lab: FrameLabels, pad: int = SWITCH_PAD_S) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame (keep, is_moving) for scoring moving vs stopped: labelled on-train frames
    more than `pad` s away from any switch between moving, stopped, or unlabelled."""
    cls = np.where((lab.mode == UNKNOWN) | (lab.on_train == 0), -1,
                   np.where(lab.mode == MOVING, 1, 0))
    keep = cls >= 0
    for d in range(1, pad + 1):
        keep[d:] &= cls[d:] == cls[:-d]
        keep[:-d] &= cls[:-d] == cls[d:]
    return keep, cls == 1


def _moving_err_s(p_moving: np.ndarray, keep: np.ndarray, is_moving: np.ndarray, fa: int, fb: int) -> float | None:
    """Misclassified seconds (P(moving) > 0.5 vs labelled moving) in [fa, fb) over `keep`
    frames; None if no frames are evaluated."""
    lo, hi = max(fa, 0), min(fb, len(p_moving))
    if hi <= lo:
        return None
    k = keep[lo:hi]
    if not np.any(k):
        return None
    return float(np.sum((p_moving[lo:hi][k] > 0.5) != is_moving[lo:hi][k]))


def legs(res: Result, lab: FrameLabels, stops: list[load.Stop], key: dict) -> list[dict]:
    T = len(res.v)
    rows = []
    p_moving = {"filt": res.mode_p_filt[:, MOVING], "smooth": res.mode_p[:, MOVING]}
    moving = {"filt": p_moving["filt"] > 0.5, "smooth": res.path_mode == MOVING}
    keep, is_moving = _moving_eval_mask(lab)
    for i in range(len(stops) - 1):
        a, b = stops[i], stops[i + 1]
        fa, fb = int(round(_anchor(a))), int(round(_anchor(b)))
        map_m = load.leg_m(a.station, b.station)
        move_w = (_window(a)[1], _window(b)[0])
        mw = np.arange(max(move_w[0], 0), min(move_w[1], T))
        phone = PHONE_STATES[np.bincount(lab.phone[mw], minlength=3).argmax()] if len(mw) else PHONE_STATES[0]
        row = {**key, "leg": i + 1, "from_station": a.station, "to_station": b.station, "phone": phone,
               "t_from_s": _anchor(a), "t_to_s": _anchor(b), "map_m": map_m, "duration_s": _anchor(b) - _anchor(a)}
        for name, dist in (("filt", res.distance_filt), ("smooth", res.distance)):
            d = float(dist[fb] - dist[fa])
            row[f"{name}_dist_m"] = d
            row[f"{name}_dist_err"] = d / map_m - 1
            start, stop = _wheel_times(moving[name], fa, fb)
            row[f"{name}_depart_err_s"] = start - a.t_depart if start is not None else None
            row[f"{name}_arrive_err_s"] = stop - b.t_arrive if stop is not None else None
            row[f"{name}_moving_err_s"] = _moving_err_s(p_moving[name], keep, is_moving, fa, fb)
        rows.append(_nan_to_none(row))
    return rows


def _arrived(stops: list[load.Stop], i: int, lab: FrameLabels) -> float:
    """When the train may already have arrived at stop i: 0 for the first stop, its labelled
    arrival if present, else the end of the last labelled moving second before what is
    labelled there (capped at PRE_MAX_S earlier so an unlabelled leg doesn't reach back to
    the previous stop)."""
    if i == 0:
        return 0.0
    st = stops[i]
    if np.isfinite(st.t_arrive):
        return float(st.t_arrive)
    start = float(st.times.min())
    prev_end = float(stops[i - 1].times.max())
    c = np.arange(len(lab.mode)) + 0.5
    moving = np.flatnonzero((lab.mode == MOVING) & (c > prev_end) & (c < start))
    back = float(moving[-1] + 1) if len(moving) else prev_end
    return max(back, start - PRE_MAX_S)


def _left(stops: list[load.Stop], i: int, lab: FrameLabels, T: int) -> float:
    """When the train is known to have left stop i: its labelled departure, else the first
    labelled moving second after what is labelled there, else the next stop's first
    labelled time, else (the ride ends there) the end of the recording. Until then it may
    still be at the stop, whatever its labels leave out."""
    st = stops[i]
    if np.isfinite(st.t_depart):
        return float(st.t_depart)
    end = st.times.max()
    moving = np.flatnonzero((lab.mode == MOVING) & (np.arange(len(lab.mode)) + 0.5 > end))
    if len(moving):
        return float(moving[0])
    return float(stops[i + 1].times.min()) if i + 1 < len(stops) else float(T)


def _truth(tr, stops: list[load.Stop]) -> tuple[list[int], int]:
    """The labelled stops' station indices (maps/track.py), and the ride's direction (0:
    station index increasing, south; 1: north)."""
    at = [tr.stations.index(st.station) for st in stops]
    return at, 0 if at[-1] > at[0] else 1


def _p_true(loc: stations.Localisation | pf.OnlineLocalisation, stops: list[load.Stop], lab: FrameLabels, T: int,
            wrong: np.ndarray | None = None, best: np.ndarray | None = None,
            best_place: np.ndarray | None = None, best_wrong: np.ndarray | None = None,
            top_wrong: np.ndarray | None = None) -> np.ndarray:
    """[T] the causal localiser's probability for the true (last station, direction).
    Accepts either a 1 Hz `pf.OnlineLocalisation` (`now_p: [T, n_st, 2]`) or a stop-indexed
    `stations.Localisation` (`now_filt: [J, n_st, 2]`).
    `wrong` ([T] bool), if given, is set where its most probable (station, direction) is
    above FIX_P and not the truth: where the app would show a wrong place as confident.
    `best` ([T] float), if given, gets the probability of that most probable one, and
    `best_place` ([T, 2] int) its station index (maps/track.py) and direction (0 south,
    1 north); -1 before the first stop. `best_wrong` ([T] bool), if given, is set where
    that most probable one is not the truth, however probable. `top_wrong` ([T] float), if
    given, gets the probability of the most probable (station, direction) that is not the
    truth."""
    tr = trackmod.load()
    idx, d_true = _truth(tr, stops)
    # each stop's span: from when the train may have arrived (minus PAD_S, matching _window)
    # until it is known to have left (_left); the first stop's reaches back to the start of
    # the recording (before boarding, the phone is at that station), and the last one's on to
    # its end. Clamped against the previous stop's labelled end so spans stay ordered.
    span = np.empty((len(stops), 2))
    for i in range(len(stops)):
        lo = 0.0 if i == 0 else max(span[i - 1, 0], float(stops[i - 1].times.max()), _arrived(stops, i, lab) - PAD_S)
        span[i] = lo, _left(stops, i, lab, T)
    t_mid = np.arange(T) + 0.5
    k = np.searchsorted(span[:, 0], t_mid, side="right") - 1  # last labelled stop at t (-1: none yet)
    at_stop = (k >= 0) & (t_mid < span[np.maximum(k, 0), 1])
    p = np.zeros(T)

    if isinstance(loc, pf.OnlineLocalisation):
        if loc.t_start is None or len(loc.now_p) == 0:
            return p
        now_p = loc.now_p[:T]
        flat_best = np.argmax(now_p.reshape(T, -1), axis=1)
        best_a, best_d = flat_best // 2, flat_best % 2
        best_val = now_p[np.arange(T), best_a, best_d]
        active = now_p.reshape(T, -1).sum(axis=1) > 1e-9
        for ti in range(T):
            if not active[ti]:
                continue
            kk = int(k[ti])
            if kk < 0:
                continue
            right = (kk, kk - 1) if at_stop[ti] else (kk,)
            valid = [idx[i] for i in right if i >= 0]
            p[ti] = max((float(now_p[ti, a_, d_true]) for a_ in valid), default=0.0)
            a, d = int(best_a[ti]), int(best_d[ti])
            bval = float(best_val[ti])
            if best is not None:
                best[ti] = bval
            if best_place is not None:
                best_place[ti] = a, d
            is_truth = (d == d_true) and (a in valid)
            if top_wrong is not None:
                others = now_p[ti].copy()
                for a_ in valid:
                    others[a_, d_true] = 0.0
                top_wrong[ti] = float(others.max())
            if wrong is not None:
                wrong[ti] = bval > FIX_P and not is_truth
            if best_wrong is not None:
                best_wrong[ti] = not is_truth
        return p

    j = np.searchsorted(loc.t_stop, np.arange(T), side="right") - 1  # last stop given by frame t
    if len(loc.t_stop) == 0:
        return p
    flat_best = np.argmax(loc.now_filt.reshape(len(loc.t_stop), -1), axis=1)
    best_a, best_d = flat_best // 2, flat_best % 2
    # (j, k, at_stop) is piecewise constant across the ~30-50 change points in the ride
    changed = np.r_[True, (j[1:] != j[:-1]) | (k[1:] != k[:-1]) | (at_stop[1:] != at_stop[:-1]), True]
    edges = np.flatnonzero(changed)
    for t0, t1 in zip(edges[:-1], edges[1:]):
        jj = int(j[t0])
        if jj < 0:
            continue
        now = loc.now_filt[jj]
        kk = int(k[t0])
        right = (kk, kk - 1) if at_stop[t0] else (kk,)
        valid = [idx[i] for i in right if i >= 0]
        p[t0:t1] = max((float(now[a_, d_true]) for a_ in valid), default=0.0)
        a, d = int(best_a[jj]), int(best_d[jj])
        bval = float(now[a, d])
        if best is not None:
            best[t0:t1] = bval
        if best_place is not None:
            best_place[t0:t1] = a, d
        is_truth = d == d_true and a in valid
        if top_wrong is not None:
            others = now.copy()
            for a_ in valid:
                others[a_, d_true] = 0.0
            top_wrong[t0:t1] = float(others.max())
        if wrong is not None:
            wrong[t0:t1] = bval > FIX_P and not is_truth
        if best_wrong is not None:
            best_wrong[t0:t1] = not is_truth
    return p


def _departure(first: load.Stop, lab: FrameLabels) -> int:
    """When the train leaves the ride's first stop: its labelled wheel start, else the end of
    what is labelled there (the doors closing), or the first labelled moving second if
    that is earlier. (The labels' moving seconds alone can start much later: where a leg's
    wheel times aren't labelled, only confidently fast seconds are called moving.)"""
    if np.isfinite(first.t_depart):
        return int(np.floor(first.t_depart))
    moving = np.flatnonzero(lab.mode == MOVING)
    t = int(np.ceil(first.times.max()))
    return min(t, int(moving[0])) if len(moving) else t


def ride(res: Result, f: dict, lab: FrameLabels, stops: list[load.Stop], leg_rows: list[dict], key: dict,
         trace: dict | None = None, patterns: tuple[StopPattern, ...] | None = None) -> dict:
    """`trace`, if given, gets the causal localiser's belief per second (model/ride_view.py)."""
    T = len(res.v)
    t_move0 = _departure(stops[0], lab)
    t_end = min(int(np.ceil(stops[-1].times.max())), T)
    row = {**key, "stops": len(stops), "legs": len(leg_rows), "moving_s": float(t_end - t_move0)}

    loc_c = res.loc_online if isinstance(res.loc_online, pf.OnlineLocalisation) else pf.localise_online(res, f, patterns)
    wrong, best, best_place, best_wrong = np.zeros(T, bool), np.zeros(T), np.full((T, 2), -1), np.zeros(T, bool)
    top_wrong = np.zeros(T)
    p = _p_true(loc_c, stops, lab, T, wrong, best, best_place, best_wrong, top_wrong)
    if trace is not None:
        # Compact 1 Hz pattern posterior trace: emit frame 0, stop frames, and frames where any pattern shifts >0.01
        keep_t = [0]
        last_p = loc_c.pattern_p[0] if T else None
        stop_set = set(int(s) for s in loc_c.t_stop)
        for ti in range(1, T):
            if ti in stop_set or float(np.max(np.abs(loc_c.pattern_p[ti] - last_p))) > 0.01:
                keep_t.append(ti)
                last_p = loc_c.pattern_p[ti]
        trace.update(p_true=p, p_best=best, p_top_wrong=top_wrong, best_place=best_place, best_wrong=best_wrong,
                     wrong=wrong, stops=loc_c.t_stop, stops_m=loc_c.leg_m,
                     patterns=loc_c.patterns,
                     pattern_p_t=keep_t, pattern_p_series=loc_c.pattern_p[keep_t] if T else np.empty((0, len(loc_c.patterns))))
    row["loc_filt_confident_wrong_s"] = float(np.sum(wrong[t_move0:t_end]))
    fixed = np.flatnonzero(p[t_move0:t_end] >= FIX_P)
    if len(fixed):
        t_fix = t_move0 + int(fixed[0])
        row["loc_filt_time_to_fix_s"] = float(t_fix - t_move0)
        row["loc_filt_lost_s"] = float(np.sum(p[t_fix:t_end] < LOST_P))
    else:
        row["loc_filt_time_to_fix_s"] = row["loc_filt_lost_s"] = None
    row["loc_filt_stops"] = len(loc_c.t_stop)

    loc = pf.localise_hindsight(res, f, patterns).loc
    if trace is not None:
        trace.update(stops_hindsight=loc.t_stop, stops_hindsight_m=loc.leg_m)
    real = loc.path >= 0
    row.update(_stop_scores(loc.t_stop[real], loc.path[real], loc.path_dir, stops, T))
    row["loc_hindsight_path_p"] = loc.path_p
    row["loc_hindsight_stops"] = len(loc.t_stop)

    fa0, fbl = int(round(_anchor(stops[0]))), int(round(_anchor(stops[-1])))
    keep, is_moving = _moving_eval_mask(lab)
    for name, p_mov in (("filt", res.mode_p_filt[:, MOVING]), ("smooth", res.mode_p[:, MOVING])):
        err = [abs(r[f"{name}_dist_err"]) for r in leg_rows]
        row[f"{name}_dist_err_mean_abs"] = float(np.mean(err)) if err else None
        row[f"{name}_moving_err_s"] = _moving_err_s(p_mov, keep, is_moving, fa0, fbl)
    return row


def _stop_scores(t_real: np.ndarray, station: np.ndarray, direction: int, stops: list[load.Stop], T: int) -> dict:
    """The localiser's real stops (frames and stations of the stops its most likely path
    takes for real, the direction it has them in) against the labelled ones. A labelled
    stop is found if one of them is in its window (_window; the first stop's reaches back
    to the start of the recording and the last's on to its end: before boarding and after
    getting off, the phone is at those stations), at its station, in the ride's direction;
    every real stop that isn't the one that finds a labelled stop is spurious. So a stop at
    the right time but the wrong station is both. Every labelled stop counts, whether or not
    the measurements could show it."""
    t = t_real + 0.5
    windows = [_window(st) for st in stops]
    windows[0] = (0, windows[0][1])
    windows[-1] = (windows[-1][0], T)
    idx, d_true = _truth(trackmod.load(), stops)
    finder = [np.flatnonzero((t >= w0) & (t < w1) & (station == a))[:1] if direction == d_true else []
              for (w0, w1), a in zip(windows, idx)]  # the real stop (one at most) that finds each labelled stop
    return {"loc_hindsight_stops_missing": sum(len(x) == 0 for x in finder),
            "loc_hindsight_stops_spurious": len(t) - len({int(i) for x in finder for i in x})}


def _nan_to_none(row: dict) -> dict:
    return {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in row.items()}


def summary_line(r: dict) -> str:
    fix = "never" if r["loc_filt_time_to_fix_s"] is None else f"{r['loc_filt_time_to_fix_s']:4.0f} s"
    lost = "" if r["loc_filt_lost_s"] is None else f", lost {r['loc_filt_lost_s']:3.0f} s"
    fe = " n/a" if r.get("filt_moving_err_s") is None else f"{r['filt_moving_err_s']:3.0f}s"
    se = " n/a" if r.get("smooth_moving_err_s") is None else f"{r['smooth_moving_err_s']:3.0f}s"
    return (f"{r['variant']:28s} leg distance |err| filt {r['filt_dist_err_mean_abs']:6.1%} smooth {r['smooth_dist_err_mean_abs']:6.1%}"
            f"  moving err filt {fe} smooth {se}"
            f"  localiser: fix after {fix}{lost};"
            f" hindsight: stops missing {r['loc_hindsight_stops_missing']}/{r['stops']}, spurious {r['loc_hindsight_stops_spurious']},"
            f" P(path) {r['loc_hindsight_path_p']:.3f}")
