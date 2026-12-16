"""Second layer: where on the line are we? An HMM over station stops.

The first layer (model/infer.py) knows nothing about the map; it reports when the train
stood and how far it ran in between, which stops() turns into the stops this layer is given.
This layer explains those with the map:

  hidden state at the j-th stop:          (pattern, station) — equivalently a mixture of
                                          directed stop-pattern HMMs (model/patterns.py),
                                          each restricted to its served stops with a
                                          normalized skip prior, plus an all-stations
                                          "unknown" fallback in both directions.
  transition j -> j+1:                    to any station further along in that pattern
                                          (row-normalized geometric skip prior p_skip^s)
  measurements of a transition a -> b:
    distance   the first layer's distance d for the leg, as its relative error against the
               map distance m between a and b, e = d / m - 1: a Gaussian core and Laplace
               outliers, both centred on 0 (leg_loglik_parts; LEG_CORE, LEG_SD, LEG_OUTLIER_B)
    yaw        the rotation rate about the vertical during the leg
               ~ N(direction x speed x track curvature at the position the leg hypothesis
               puts us, YAW_SD), a robust version, discounted for correlation
  post-hoc compass update (recordings with fused attitude; any phone state): at each stop,
  the travel direction is smoothed over the measurements since the first stop using a local
  regression window (HEADING_AXIS_S) so curves resolve distinct departure and arrival
  bearings. After the distance + yaw HMM, each stop's belief over (station, direction) is
  updated once by Bayes' rule combining the departure heading (against the earlier station)
  and arrival heading (against the current station), guarded by magnetometer accuracy
  (MIN_MAG_ACCURACY), a 5-minute sliding-window gyro-frame drift check (HEADING_MAX_DRIFT),
  and a bounded bad-compass floor (HEADING_P_BAD). Because heading stays outside the HMM,
  it never votes on whether a stop was real or false.

Start: any station, either direction, equally likely. The forward pass gives, after every
stop, the probability of each station using only the past, which is what a phone
could show live; between stops, position = that station + direction x distance since.
With `causal=True` its inputs are causal too: the stops are read off the first
layer's filtered modes, and at each stop the whole layer is run again on the first
layer's speeds (and travel heading) smoothed over everything up to that stop, so every leg so
far is measured with all that is known by then. `filt`, `now_filt` and `p_real_filt` are
then what a phone running both layers live would show at each stop.

Not every stop the first layer finds is a stop at a station (a hold at a signal, other
trains' noise on a platform taken for motion): each may be false, with prior P_FALSE, and
then the leg runs on to the next stop. Whether stops were at stations is decided by the
distances, which a false one splits into two legs that fit no pair of stations; the other
measurements only say which stations. filt and smooth are given that the stop was at a
station; p_real_filt and p_real say how likely that was. `path` is instead the single most
likely explanation of all the stops together (which were real, and at which stations): one
consistent story, where p_real >= 0.5 taken stop by stop need not be.

This two-layer split is exact inference for the joint model only in so far as the map says
nothing about speed (we ignore speed limits) and the first layer's stop detections are
right or false (not missed: a stop it missed reads as a station passed); in exchange each
layer is small enough to read.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from features import motion, phone_state
from labels.frames import MOVING
from maps import track as trackmod
from model import along, hmm, patterns as patmod, states
from model.infer import N_REFINE, Result
from model.patterns import StopPattern
from model.states import DT

ALL = ("yaw", "heading")  # the optional measurements; distance is always used
P_SKIP = 0.3  # each station passed without stopping
# a leg's relative distance error d / map - 1: LEG_CORE of legs measured well, N(0, LEG_SD),
# the rest far off, Laplace(0, LEG_OUTLIER_B). Set by hand after the leg errors the first
# layer makes (the viewer's leg errors page fits this shape): a Gaussian alone is far too
# narrow in the tails.
LEG_CORE = 0.7
LEG_SD = 0.003
LEG_OUTLIER_B = 0.04
LEG_PRUNE = 20.0  # nats: station pairs this much less likely by distance than the best skip the other measurements
P_UNEXPLAINED = 1e-6  # a leg that fits nothing (a bad distance): any hop ahead is then equally likely
P_FALSE = 0.05  # a stop the first layer found that wasn't at a station
TERMINUS_TOL_M = 200.0  # distance floor (m) for open-tail overshoot checks at a terminus
YAW_SD = 0.004  # rad/s: gyro noise and the bias left after removing the stretch median
YAW_OUTLIER = 0.05  # share of yaw readings that aren't the track (a nudge of the phone)
YAW_WEIGHT = 0.2  # consecutive seconds of yaw residual are correlated: count 1 in 5
MIN_YAW_SPEED = 5.0  # m/s; below this v x curvature is too small to matter
YAW_CROSS_SD = 0.008  # rad/s: that yaw rate's error (7 mrad/s against the map, in a hand)
# heading (recordings with fused attitude): on most rides it is within 20 degrees of the
# track, with a slow steady offset of ~5-15 degrees, so the sd is set wide: heading then
# settles north- or southbound early and barely votes on position. Three layers guard
# against broken compasses on steel electric trains:
#   1. sensor gate: reject frames with mag_accuracy < MIN_MAG_ACCURACY;
#   2. gyro-frame consistency: magnetic north rotated into the gyro frame should stay fixed
#      (hand rotations and train curves cancel); once it moves more than HEADING_MAX_DRIFT
#      within any HEADING_DRIFT_WINDOW_S sliding window (immune to slow linear gyro bias),
#      compass is latched off for the rest of the ride;
#   3. bounded post-hoc Bayes update: applied once outside the distance + yaw HMM, with
#      prior HEADING_P_BAD that the compass is uninformative. Because it is outside the HMM
#      and applied once (not compounded across legs), it never biases p_real and distances +
#      yaw automatically override even a static 180-degree backwards compass.
MIN_MAG_ACCURACY = 1  # -1 uncalibrated, 0 low/unreliable, 1 medium, 2 high
HEADING_MAX_DRIFT = 60.0  # degrees: max north drift in the gyro frame within HEADING_DRIFT_WINDOW_S
HEADING_DRIFT_WINDOW_S = 300  # 5-minute causal sliding window
HEADING_AXIS_S = 60.0  # local Gaussian window (s) for smoothing travel direction across departure and arrival
HEADING_AXIS_STEP_S = 15  # centres (s) at which that local travel direction is fitted
HEADING_MAX_SLOPE_SD = 0.25  # max standard error of the fitted acceleration slope for the axis to count as known
HEADING_SD = 30.0  # degrees
HEADING_OUTLIER = 0.02
HEADING_P_BAD = 0.1  # prior probability that the compass is uninformative
HEADING_VS_ANY = np.log(360 / (np.sqrt(2 * np.pi) * HEADING_SD))  # Gaussian peak against uniform 1/360


@dataclass
class Localisation:
    t_stop: np.ndarray  # [J] frame of each stop (stops())
    leg_m: np.ndarray  # [J-1] first-layer distance of each leg
    filt: np.ndarray  # [J, n_stations, 2] P(station, direction | stops so far); direction 0 = south
    smooth: np.ndarray  # [J, n_stations, 2] given all stops
    # filt and smooth are given that the stop was at a station (real); how likely that was:
    p_real_filt: np.ndarray  # [J] given the stops so far
    p_real: np.ndarray  # [J] given all
    # where the train last stopped, as known right after each stop: P(the last real stop
    # among stops 0..j was at station, direction | stops 0..j), not conditioned on j
    # being real; the rest of the mass is "no real stop yet"
    now_filt: np.ndarray  # [J, n_stations, 2]
    # the most likely explanation of all the stops at once (Viterbi): the station of
    # each stop it calls real, -1 for those it calls false; and the direction travelled
    path: np.ndarray = None  # [J] int
    path_dir: int = -1  # 0 south, 1 north, -1 none
    # P(path | all the stops): how likely it is that this whole explanation, every stop's
    # real or false and every station and the direction, is the right one
    path_p: float = float("nan")
    # stop-pattern mixture metadata and posteriors (None only when J == 0 without patterns)
    patterns: tuple[StopPattern, ...] | None = None
    pattern_p_filt: np.ndarray | None = None  # [J, M] P(pattern | stops up to j)
    pattern_p: np.ndarray | None = None  # [M] P(pattern | all stops)


def _robust(r, outlier, weight):
    """Summed log-likelihood of standardised residuals r: Gaussian with a flat floor. Over
    the last axis: one per row of a 2-D r."""
    return weight * np.sum(np.log((1 - outlier) * np.exp(-0.5 * r * r) + outlier * 0.05), axis=-1)


def _leg_yaw_ll(tr, dist, v, meas, t0, t1, a, b, d_meas):
    """[P] yaw log-likelihood along the leg for P station-pair hypotheses."""
    ll = np.zeros(len(a))
    if meas["yaw"] is None:
        return ll
    v = v[t0:t1]
    ok = np.isfinite(meas["yaw"][t0:t1]) & (v > MIN_YAW_SPEED)
    if ok.sum() >= 5:
        pos = (dist[t0:t1] - dist[t0]) * tr.leg_m(a, b)[:, None] / d_meas
        pred = v[ok] * tr.curvature_on_leg(a, b, pos[:, ok])
        ll += _robust((meas["yaw"][t0:t1][ok] - pred) / meas["yaw_sd"][t0:t1][ok], YAW_OUTLIER, YAW_WEIGHT)
    return ll


def _circ_mean_deg(seg: np.ndarray) -> float | None:
    """Circular mean (degrees in [0, 360)) of finite angles in `seg`, or None if fewer than 5."""
    seg = seg[np.isfinite(seg)]
    if len(seg) < 5:
        return None
    r = np.radians(seg)
    return float(np.degrees(np.arctan2(np.sin(r).mean(), np.cos(r).mean())) % 360)


def _station_heading_like(tr, deg: float | None) -> np.ndarray | None:
    """[n_stations, 2] Gaussian + outlier compass likelihood in (0, 1] against each station's
    standing track bearing (direction 0 = south, 1 = north), before HEADING_VS_ANY and HEADING_P_BAD."""
    if deg is None:
        return None
    out = np.empty((len(tr.stations), 2))
    for d, direction in enumerate((1, -1)):
        diff = (deg - tr.heading_standing(direction) + 180) % 360 - 180
        zz = diff / HEADING_SD
        out[:, d] = (1 - HEADING_OUTLIER) * np.exp(-0.5 * zz * zz) + HEADING_OUTLIER * 0.05
    return out


def _bounded_heading_ratio(like: np.ndarray | None) -> np.ndarray | None:
    """Turn a raw (0, 1] compass likelihood into the bounded likelihood ratio against uniform 1/360."""
    if like is None:
        return None
    return (1 - HEADING_P_BAD) * (like * np.exp(HEADING_VS_ANY)) + HEADING_P_BAD


def _heading_leg_ratios(tr, h: np.ndarray | None, t_stop: np.ndarray, j: int,
                        stand: np.ndarray | None, spans_k: list[int]):
    """Precompute the station-grid bounded compass heading ratios for stop j, shared across
    all stop patterns. Returns (L_first [n, 2] | None, leg_log_L: dict[k -> [n, n, 2] | None])
    or None if no usable compass heading exists for stop j."""
    if h is None:
        return None
    n = len(tr.stations)
    tj = int(t_stop[j])
    t_prev = int(t_stop[j - 1]) if j > 0 else max(tj - 15, 0)
    arr_only = _station_heading_like(tr, _circ_mean_deg(h[max(tj - 30, t_prev):min(tj + 15, len(h))]))
    L_first = _bounded_heading_ratio(arr_only)
    if j == 0:
        return (L_first, {}) if L_first is not None else None

    any_used = L_first is not None
    leg_log_L: dict[int, np.ndarray | None] = {}
    for k in spans_k:
        tk = int(t_stop[k])
        like_arr = _station_heading_like(tr, _circ_mean_deg(h[max(tj - 30, tk):min(tj + 15, len(h))]))
        if stand is not None:
            mv = np.flatnonzero(~stand[tk:min(tj + 1, len(stand))])
            t_dep = tk + int(mv[0]) if len(mv) else tk
        else:
            t_dep = tk
        like_dep = _station_heading_like(tr, _circ_mean_deg(h[max(tk, t_dep - 5):min(t_dep + 30, tj + 1, len(h))]))
        if like_dep is None and like_arr is None:
            leg_log_L[k] = None
            continue
        any_used = True
        log_L = np.empty((n, n, 2))
        for d in range(2):
            if like_dep is not None and like_arr is not None:
                like_ab = np.sqrt(like_dep[:, d, None] * like_arr[None, :, d])
            elif like_dep is not None:
                like_ab = np.broadcast_to(like_dep[:, d, None], (n, n))
            else:
                like_ab = np.broadcast_to(like_arr[None, :, d], (n, n))
            log_L[:, :, d] = np.log(_bounded_heading_ratio(like_ab))
        leg_log_L[k] = log_L
    if not any_used:
        return None
    return L_first, leg_log_L


def _pattern_heading_ratio(pat: StopPattern, j: int, la_m: np.ndarray, logw_m: dict,
                           l_head_j: np.ndarray, l_real: float, pre_h) -> np.ndarray | None:
    """[k_m] effective bounded compass likelihood ratio at stop j for pattern `pat`."""
    if pre_h is None:
        return None
    L_first, leg_log_L = pre_h
    stops_idx = np.asarray(pat.stops, int)
    k_m = len(stops_idx)
    d = pat.direction
    if j == 0:
        return L_first[stops_idx, d] if L_first is not None else None

    t_first = l_head_j + l_real - math.log(k_m)
    if L_first is not None:
        t_first = t_first + np.log(L_first[stops_idx, d])
    terms = [t_first]
    for k in range(j):
        if (k, j) not in logw_m:
            continue
        log_L = leg_log_L.get(k)
        if log_L is None:
            w_ab = logw_m[k, j]
        else:
            w_ab = logw_m[k, j] + log_L[stops_idx[:, None], stops_idx[None, :], d]
        terms.append(_lse(la_m[k, :, None] + w_ab, axis=0))
    la_h = _lse(np.stack(terms), axis=0)
    with np.errstate(invalid="ignore"):
        diff = np.clip(la_h - la_m[j], -20.0, 20.0)
    return np.where(np.isfinite(la_m[j]) & np.isfinite(la_h), np.exp(diff), 1.0)


def _log_skip_matrix(k: int, p_skip: float) -> np.ndarray:
    """[k, k] upper-triangular log P(next stop is v | current stop is u) for u < v.
    Each non-terminal row sums to 1 in probability; row k - 1 and lower triangle are -inf."""
    out = np.full((k, k), -np.inf)
    if k < 2:
        return out
    u, v = np.triu_indices(k, 1)
    skips = v - u - 1
    out[u, v] = skips * math.log(p_skip) if p_skip > 0 else np.where(skips == 0, 0.0, -np.inf)
    row_lse = _lse(out[:-1], axis=1)
    out[:-1] -= row_lse[:, None]
    return out


def _log_unexp_row_matrix(k: int) -> np.ndarray:
    """[k, k] upper-triangular log(1 / (k - 1 - u)) for u < v: uniform hop ahead."""
    out = np.full((k, k), -np.inf)
    if k < 2:
        return out
    u, v = np.triu_indices(k, 1)
    out[u, v] = -np.log(k - 1 - u)
    return out


def leg_loglik_parts(d, m):
    """log p(a leg measured as d metres, and measured well | its map distance is m), and
    the same for measured badly: its relative error e = d / m - 1 is from the core,
    LEG_CORE N(0, LEG_SD^2), or the outliers, (1 - LEG_CORE) Laplace(0, LEG_OUTLIER_B); per
    metre of d (hence / m). Broadcasts over m."""
    pi, sigma, b = LEG_CORE, LEG_SD, LEG_OUTLIER_B
    e = d / m - 1
    core = np.log(pi) - 0.5 * (e / sigma) ** 2 - np.log(sigma * np.sqrt(2 * np.pi)) - np.log(m)
    out = (np.log1p(-pi) - np.abs(e) / b - np.log(2 * b) - np.log(m)) if pi < 1 else np.full_like(e, -np.inf)
    return core, out


def _span_obs(tr, dist, v, meas, use, t0, t1, d, n_false, pre_line):
    """([n, n] lw_obs, total_line): pure observation log-likelihood of a span from station a
    to station b (distance core + yaw + distance outlier + false-stop position density),
    independent of stop pattern.

    Yaw is shifted by one shared full-line scalar so it never biases p_real while still
    voting freely between directions and across stop patterns. And yaw only scales the
    distance core: outlier legs keep what distance alone gives them."""
    n = len(tr.stations)
    true_d, log_true_d, log_trans_base = pre_line
    d = max(d, 1.0)
    false_pos = math.lgamma(n_false + 1) - n_false * log_true_d if n_false else 0.0
    lcore_obs, lout_obs = (x + false_pos for x in leg_loglik_parts(d, true_d))
    np.fill_diagonal(lcore_obs, -np.inf)
    np.fill_diagonal(lout_obs, -np.inf)

    lcore_base = lcore_obs + log_trans_base
    lout_base = lout_obs + log_trans_base
    total_line = float(_lse(np.logaddexp(lcore_base, lout_base), axis=None))
    if not np.isfinite(total_line):  # nothing explains it: its distance anywhere on the line
        lw_obs = np.logaddexp(lcore_obs, lout_obs)
        np.fill_diagonal(lw_obs, -np.inf)
        return lw_obs, -math.log(tr.length_m)

    lw_core_obs = lcore_obs
    if "yaw" in use:
        mask = lcore_obs >= lcore_obs.max() - LEG_PRUNE
        a, b = np.nonzero(mask)
        if len(a):
            ls_vals = _leg_yaw_ll(tr, dist, v, meas, t0, t1, a, b, d)
            ls = np.full((n, n), float(ls_vals.min()))
            ls[a, b] = ls_vals
            np.fill_diagonal(ls, -np.inf)
            core_total = float(_lse(lcore_base, axis=None))
            if np.isfinite(core_total):
                c_yaw = core_total - float(_lse(lcore_base + ls, axis=None))
                lw_core_obs = lcore_obs + ls + c_yaw

    lw_obs = np.logaddexp(lw_core_obs, lout_obs)
    np.fill_diagonal(lw_obs, -np.inf)
    return lw_obs, total_line


def _pattern_span_logw(lw_obs: np.ndarray, total_line: float, stops_idx: np.ndarray,
                       log_T: np.ndarray, log_unexp_row: np.ndarray, n_all: int,
                       n_false: int, p_false: float) -> np.ndarray:
    """[k_m, k_m] upper-triangular log transition+observation weight for one stop pattern."""
    sub_obs = lw_obs[np.ix_(stops_idx, stops_idx)]
    lw = sub_obs + log_T
    unexp = total_line + math.log(P_UNEXPLAINED / (2 * n_all)) + log_unexp_row
    lw = np.logaddexp(lw, unexp)
    return lw + float(_times_log(n_false, p_false)) + math.log1p(-p_false)


def _times_log(m, p):
    """m x log p, with 0 x log 0 = 0."""
    m = np.asarray(m, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(m == 0, 0.0, m * np.log(p))


def _end_bound(d_m: float, cap_m: np.ndarray) -> np.ndarray:
    """[n, 2] log-likelihood penalty when open-tail travel `d_m` exceeds the remaining
    track length `cap_m` (floored at TERMINUS_TOL_M for jitter at a terminus), using the
    same Laplace outlier tail and unexplained floor as leg distances."""
    cap = np.maximum(cap_m, TERMINUS_TOL_M)
    over = np.maximum(d_m / cap - 1.0, 0.0)
    return np.where(over > 0.0, np.logaddexp(-over / LEG_OUTLIER_B, math.log(P_UNEXPLAINED)), 0.0)


def _lse(x, axis):
    m = np.max(x, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    with np.errstate(divide="ignore"):
        out = np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True)) + m
    return out.reshape(()) if axis is None else np.squeeze(out, axis=axis)


START_CHIME_S = 1.0  # the localiser starts once a door chime has been heard this long in a row,
START_CHIME_MIN = 0.15  # counting only seconds with at least this much of it (fit.CHIME_EDGES[0])
STAND_AFTER_MOVING_S = 20  # after that, a stand counts only after moving this long in a row since the last stop
STAND_MIN_S = 10  # ... and once it has lasted this long


def start(f: dict) -> int | None:
    """The frame the localiser starts at: when a door chime, opening or closing, has been
    heard for START_CHIME_S over consecutive seconds (each second counting the fraction of
    it the chime is heard, features/frames.py, if at least START_CHIME_MIN: a smear of
    faint seconds doesn't add up to one). None: never."""
    best = None
    for x in (np.asarray(f["open_chime"], float), np.asarray(f["close_chime"], float)):
        acc = 0.0
        for t, v in enumerate(x):
            acc = acc + v if v >= START_CHIME_MIN else 0.0
            if acc >= START_CHIME_S:
                best = t if best is None else min(best, t)
                break
    return best


def stops(res: Result, f: dict, causal: bool) -> np.ndarray:
    """The stops the second layer is given. Nothing until the first door chime (start()):
    before it the phone may not be on a train at all (a platform's other trains sound like
    one moving). That moment is the first stop, the train standing at a station with its
    doors working. After it, frames where the first layer has the train standing for
    STAND_MIN_S, after moving for STAND_AFTER_MOVING_S in a row since the last stop (so the
    stand the chime was in isn't another). Standing: standing(), smoothed (hindsight) or
    filtered (causal). The frame is when the stand becomes known, not when it
    started: the train hasn't moved since, so the distances are the same. A stand the
    recording ends in that would have counted had it gone on counts, at the last frame.

    What the doors do after the start doesn't matter: a stop where they don't open in this
    car, or whose opening chime isn't heard, is a stop all the same, and doors reopening
    during a hold are not another one. (The door-open chime still matters: it re-anchors
    the first layer to standing, model/emissions.py.)"""
    return stops_from(start(f), standing(res, causal))


def standing(res: Result, causal: bool) -> np.ndarray:
    """[T] whether stops() takes the train to be standing in each frame: P(standing) above
    1/2, smoothed over the whole ride (hindsight) or (causal) filtered. Not the first layer's
    Viterbi path: as one path it can stand where the belief second by second says moving
    (on one ride, the last 48 s of an approach), which drops that distance and puts the
    stop early."""
    p = res.mode_p_filt if causal else res.mode_p
    return p[:, MOVING] < 0.5


def stops_from(t0: int | None, stand: np.ndarray) -> np.ndarray:
    """stops()' rule, given where it starts (None: never) and whether the train stands in
    each frame ([T] bool). Also applied to the labels (model/ride_view.py)."""
    if t0 is None:
        return np.zeros(0, int)
    out, moving, standing, leg = [t0], 0, 0, False
    for t in range(t0 + 1, len(stand)):
        moving, standing = (0, standing + 1) if stand[t] else (moving + 1, 0)
        leg |= moving >= STAND_AFTER_MOVING_S
        if leg and standing >= STAND_MIN_S:
            out.append(t)
            leg = False
    if leg and standing > 0:  # the recording ends during a stand that would have counted
        out.append(len(stand) - 1)
    return np.array(out, dtype=int)


def _sliding_drift_exceeded(th: np.ndarray, window: int, max_drift: float) -> np.ndarray:
    """[M] bool: True from the first frame where max - min of `th` inside the causal sliding
    window of length `window` exceeds `max_drift` (latched True for the rest of the ride)."""
    M = len(th)
    if M == 0:
        return np.zeros(0, bool)
    span = np.empty(M)
    for i in range(M):
        seg = th[max(0, i - window + 1):i + 1]
        span[i] = seg.max() - seg.min()
    return np.maximum.accumulate(span > max_drift)


def _local_axis(h: np.ndarray, dv: np.ndarray, sd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Local weighted regression of horizontal acceleration `h` [L, 2] on speed change `dv` [L]
    in a Gaussian window of HEADING_AXIS_S: returns (slope [L, 2], slope_sd [L])."""
    L = len(dv)
    t = np.arange(L)
    centres = np.arange(0, L + HEADING_AXIS_STEP_S, HEADING_AXIS_STEP_S)
    X = np.c_[dv, np.ones(L)]
    slopes = np.zeros((len(centres), 2))
    slope_sds = np.zeros(len(centres))
    w0 = (np.abs(dv) <= along.MAX_DV) / sd**2
    for i, c in enumerate(centres):
        w = np.exp(-0.5 * ((t - c) / HEADING_AXIS_S) ** 2) * w0
        xtw = (X * w[:, None]).T
        info = xtw @ X + 1e-9 * np.eye(2)
        slopes[i] = np.linalg.solve(info, xtw @ h)[0]
        det = info[0, 0] * info[1, 1] - info[0, 1] ** 2
        slope_sds[i] = np.sqrt(max(info[1, 1] / max(det, 1e-18), 0.0))
    return (np.stack([np.interp(t, centres, slopes[:, k]) for k in range(2)], axis=1),
            np.interp(t, centres, slope_sds))


def _smoothed_travel_heading(f: dict, v: np.ndarray, t0: int, M: int, causal: bool) -> np.ndarray | None:
    """[M] travel compass heading smoothed over frames t0..M-1 using only inputs up to M-1."""
    acc_key = "acc_live" if causal else "acc_frame"
    gq_key = "live_q" if causal else "frame_q"
    if M - t0 < 15:
        return None
    hz = motion.horizontal({"acc_frame": f[acc_key][t0:M]})
    hs, turning = along.steps(hz["h"], 10.0 ** f["gyro_rms"][t0:M].astype(float))
    turn = along.turned(f[gq_key][t0:M])
    dv = np.r_[np.diff(v[t0:M]), 0.0] / DT
    sd = np.hypot(along.ACCEL_SD, along.ACCEL_SD_PER_RAD_S * turning)
    r = np.where(np.abs(dv) <= along.MAX_DV,
                 along.ACCEL_SD**2 + (along.ZERO_SD_PER_RAD_S * turning) ** 2 + along.ZERO_DV_SD**2,
                 1e6)
    q = along.ZERO_WALK**2 + (along.ZERO_WALK_PER_RAD * turn) ** 2
    zero = None
    for _ in range(N_REFINE):
        slope, slope_sd = _local_axis(hs if zero is None else hs - zero, dv, sd)
        gain = np.linalg.norm(slope, axis=1)
        u = -slope / np.maximum(gain, 1e-9)[:, None]
        rest = hs + u * dv[:, None]
        zero = np.stack([along.smooth_walk(rest[:, k], r, q) for k in range(2)], axis=1)
    used = (gain >= along.MIN_GAIN) & (slope_sd <= HEADING_MAX_SLOPE_SD)
    used[-1] = False
    if not used.any():
        return None
    out = np.full(M, np.nan)
    seg = motion.compass(f["att_q"][t0:M], f[gq_key][t0:M], hz["e1"], hz["e2"], u)
    seg[~used] = np.nan
    out[t0:M] = seg
    return out


def _heading_meas(f: dict, v: np.ndarray, t_stop: np.ndarray, causal: bool,
                  upto: int | None = None) -> np.ndarray | None:
    """Compass heading [:upto] after smoothing travel direction since the first stop and
    applying Layer 1 (mag_accuracy gate) and Layer 2 (causal 5-minute sliding-window
    gyro-frame north-drift gate starting at the first stop, latched off once tripped), or
    None if fused attitude / IMU is absent or no usable frames remain."""
    acc_key = "acc_live" if causal else "acc_frame"
    gq_key = "live_q" if causal else "frame_q"
    if not (len(t_stop) and "att_q" in f and acc_key in f and gq_key in f and "gyro_rms" in f):
        return None
    M = len(v) if upto is None else min(int(upto), len(v))
    t0 = int(t_stop[0])
    h = _smoothed_travel_heading(f, v, t0, M, causal)
    if h is None:
        return None
    if "mag_accuracy" in f:
        h[np.asarray(f["mag_accuracy"])[:M] < MIN_MAG_ACCURACY] = np.nan
    if t0 < M:
        th = motion.compass_drift(f["att_q"][:M], f[gq_key][:M])[t0:]
        h[t0:][_sliding_drift_exceeded(th, HEADING_DRIFT_WINDOW_S, HEADING_MAX_DRIFT)] = np.nan
    return h if np.isfinite(h).any() else None


def localise(res: Result, f: dict, use=ALL, causal=False, p_false=P_FALSE,
             patterns: tuple[StopPattern, ...] | list[StopPattern] | None = None) -> Localisation:
    """`use`: which optional measurements to include. `causal`: what a
    phone could show live at each stop (see above). `p_false`: prior that a stop the
    first layer found was not at a station (0: trust them all). `patterns`: candidate
    directed stop patterns (from model/patterns.py); None uses the all-stations unknown
    fallback in both directions.

    Causal: `smooth`, `p_real`, `path`, `path_p` and `pattern_p` are from the last stop's
    run (given everything up to it)."""
    tr = trackmod.load()
    pats = tuple(patterns) if patterns is not None else patmod.unknown_only(len(tr.stations), p_skip=P_SKIP)
    t_stop = stops(res, f, causal)
    # the yaw rate: the gyro's where the phone rests; elsewhere the one the train's sideways
    # acceleration implies (model/along.py, Curves), which needs no resting phone
    yaw = yaw_sd = None
    if "yaw" in use:
        yaw = motion.yaw_rate(f, res.phone[:, phone_state.RESTING])
        yaw_sd = np.full(len(yaw), YAW_SD)
        cross = res.yaw_cross_filt if causal else res.yaw_cross
        if cross is not None:
            yaw_sd[~np.isfinite(yaw)] = YAW_CROSS_SD
            yaw = np.where(np.isfinite(yaw), yaw, cross[:len(yaw)])
    meas = {"yaw": yaw, "yaw_sd": yaw_sd, "heading": None}
    # the legs' distances: no distance while the train is taken to be standing, else a long
    # hold, at a P(moving) of a few tenths, adds hundreds of metres to the next leg.
    # Standing as the stops' own rule has it, except that live, at each stop, it is read off
    # the same smoothing over everything up to then as the speeds: the filter is slow to
    # believe a departure, and would take tens of seconds off the start of every leg.
    odometry = lambda v, stand: np.r_[0, np.cumsum(np.where(stand, 0.0, v) * DT)]
    if not causal:
        stand_full = standing(res, False)
        meas["heading"] = _heading_meas(f, res.v, t_stop, False) if "heading" in use else None
        return _localise(tr, meas, use, t_stop, odometry(res.v, stand_full), res.v, p_false,
                         stand=stand_full, patterns=pats)
    runs = []
    prev_g = prev_b = None
    v = res.v_filt.copy()
    stand = np.zeros(len(v), bool)
    span_cache: dict = {}
    last_idx = len(t_stop) - 1
    for j, tj in enumerate(t_stop):
        tj = int(tj)
        g, b_msg, t_conv = hmm.smooth_upto_cached(res.msgs, res.log_b, res.trans, tj, prev_g, prev_b)
        prev_g, prev_b = g, b_msg
        s0 = t_conv + 1
        v[s0:tj + 1] = g[s0:] @ states.V
        stand[s0:tj + 1] = g[s0:, states.N_STOPPED:].sum(axis=1) < 0.5
        meas_j = {**meas, "heading": _heading_meas(f, v, t_stop[:j + 1], True, upto=tj + 1) if "heading" in use else None}
        runs.append(_localise(tr, meas_j, use, t_stop[:j + 1], odometry(v, stand), v, p_false,
                              stand=stand, full=(j == last_idx), span_cache=span_cache, valid_upto=t_conv,
                              patterns=pats))
    if not runs:
        stand_c = standing(res, True)
        return _localise(tr, meas, use, t_stop, odometry(res.v_filt, stand_c), res.v_filt, p_false,
                         stand=stand_c, patterns=pats)
    last = runs[-1]
    return Localisation(t_stop=t_stop, leg_m=np.array([r.leg_m[-1] for r in runs[1:]]),
                        filt=np.array([r.filt[-1] for r in runs]), smooth=last.smooth,
                        p_real_filt=np.array([r.p_real_filt[-1] for r in runs]), p_real=last.p_real,
                        now_filt=np.array([r.now_filt[-1] for r in runs]), path=last.path, path_dir=last.path_dir,
                        path_p=last.path_p, patterns=pats,
                        pattern_p_filt=np.array([r.pattern_p_filt[-1] for r in runs]),
                        pattern_p=last.pattern_p)


def _norm_log(x: np.ndarray) -> np.ndarray:
    """Exponentiate and normalize a log-array to sum to 1 (zeros if all -inf)."""
    s = float(_lse(x, axis=None))
    if not np.isfinite(s):
        return np.zeros_like(x, float)
    p = np.exp(x - s)
    tot = float(p.sum())
    return p / tot if tot > 0 else np.zeros_like(x, float)


def _mix_grid(log_priors: np.ndarray, patterns: tuple[StopPattern, ...],
              per_pat: list[np.ndarray], n: int, extra_log: np.ndarray | None = None) -> np.ndarray:
    """Combine per-pattern [k_m] log arrays into a single [n, 2] log array via logsumexp."""
    stacked = np.full((len(patterns), n, 2), -np.inf)
    for m, (pat, arr) in enumerate(zip(patterns, per_pat)):
        w = log_priors[m] + (0.0 if extra_log is None else float(extra_log[m]))
        stacked[m, pat.stops, pat.direction] = w + arr
    return _lse(stacked, axis=0)


def _localise(tr, meas, use, t_stop, dist, v, p_false, stand: np.ndarray | None = None, full: bool = True,
              span_cache: dict | None = None, valid_upto: int = -1,
              patterns: tuple[StopPattern, ...] | list[StopPattern] | None = None) -> Localisation:
    """The layer over the stops t_stop, given the first layer's odometry and speed, as a
    mixture over candidate directed stop patterns."""
    n = len(tr.stations)
    pats = tuple(patterns) if patterns is not None else patmod.unknown_only(n, p_skip=P_SKIP)
    M = len(pats)
    priors = np.array([p.prior for p in pats], float)
    priors = priors / priors.sum()
    with np.errstate(divide="ignore"):
        log_priors = np.log(priors)

    leg_m = np.diff(dist[t_stop])
    J = len(t_stop)
    if J == 0:
        z = np.zeros((0, n, 2))
        return Localisation(t_stop=t_stop, leg_m=leg_m, filt=z, smooth=z, p_real_filt=np.zeros(0), p_real=np.zeros(0),
                            now_filt=z, path=np.zeros(0, int), path_p=1.0,
                            patterns=pats, pattern_p_filt=np.zeros((0, M)), pattern_p=priors.copy())

    idx = np.arange(n)
    true_d = tr.leg_m(idx[:, None], idx[None, :]).astype(float)
    # Remaining track ahead of each (station, direction): south to station n-1, north to 0.
    rem = np.column_stack([true_d[:, n - 1], true_d[:, 0]])
    rem[n - 1, 0] = 0.0
    rem[0, 1] = 0.0
    np.fill_diagonal(true_d, 1.0)
    base_south = _log_skip_matrix(n, P_SKIP)
    log_trans_base = np.where(np.triu(np.ones((n, n), bool), 1), base_south, base_south[::-1, ::-1])
    pre_line = (true_d, np.log(true_d), log_trans_base)

    # spans between two real stops k < j, with the j - k - 1 stops between them false
    # (any number of them: each costs a factor p_false; none at all when that is 0)
    spans = [(k, j) for j in range(J) for k in range(j) if p_false > 0 or k == j - 1]
    span_obs: dict[tuple[int, int], tuple[np.ndarray, float]] = {}
    for k, j in spans:
        if span_cache is not None and (k, j) in span_cache and t_stop[j] <= valid_upto:
            span_obs[k, j] = span_cache[k, j]
        else:
            obs = _span_obs(tr, dist, v, meas, use, t_stop[k], t_stop[j],
                            dist[t_stop[j]] - dist[t_stop[k]], j - k - 1, pre_line)
            span_obs[k, j] = obs
            if span_cache is not None:
                span_cache[k, j] = obs

    # a false stop with no real stop after it (before the first, after the last):
    # anywhere on an average leg of the full line, bounded by remaining track to the line's
    # end (depends only on station & direction, so open false stops never bias pattern weights)
    l_open = lambda m: float(_times_log(m, p_false * (n - 1) / tr.length_m))
    l_real = math.log1p(-p_false)
    zeros_n2 = np.zeros((n, 2))
    head_grid = [
        l_open(j) + (_end_bound(float(dist[t_stop[j]] - dist[t_stop[0]]), rem[:, ::-1]) if j > 0 else zeros_n2)
        for j in range(J)
    ]
    tail_grid = {
        (k, j): l_open(j - k) + (_end_bound(float(dist[t_stop[j]] - dist[t_stop[k]]), rem) if j > k else zeros_n2)
        for j in range(J) for k in range(j + 1)
    }

    # Per-pattern forward pass
    pat_stops = [np.asarray(p.stops, int) for p in pats]
    pat_logw: list[dict[tuple[int, int], np.ndarray]] = []
    la_list: list[np.ndarray] = []
    lreal_mat = np.full((M, J), -np.inf)
    for m, pat in enumerate(pats):
        stops_idx = pat_stops[m]
        k_m = len(stops_idx)
        d = pat.direction
        log_T = _log_skip_matrix(k_m, pat.p_skip)
        log_unexp = _log_unexp_row_matrix(k_m)
        lw_m = {
            (k, j): _pattern_span_logw(span_obs[k, j][0], span_obs[k, j][1], stops_idx,
                                       log_T, log_unexp, n, j - k - 1, p_false)
            for k, j in spans
        }
        pat_logw.append(lw_m)
        la_m = np.full((J, k_m), -np.inf)
        for j in range(J):
            terms = [head_grid[j][stops_idx, d] + l_real - math.log(k_m)]  # the first real stop
            for k in range(j):
                if (k, j) in lw_m:
                    terms.append(_lse(la_m[k, :, None] + lw_m[k, j], axis=0))
            la_m[j] = _lse(np.stack(terms), axis=0)
        la_list.append(la_m)
        lreal_mat[m] = [_lse(la_m[j], axis=None) for j in range(J)]

    use_heading = "heading" in use and meas["heading"] is not None

    def _filtered_at(j: int) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, list[np.ndarray] | None]:
        """At stop j, return (filt_j [n, 2], pr_j, now_j [n, 2], pat_p_j [M], L_per_pat | None)."""
        lreal_mix = float(_lse(log_priors + lreal_mat[:, j], axis=None))
        # lfalse per pattern, then mixed
        lfalse_m = np.empty(M)
        lnow_per: list[np.ndarray] = []
        for m in range(M):
            stops_idx, d = pat_stops[m], pats[m].direction
            tail_terms = [la_list[m][k] + tail_grid[k, j][stops_idx, d] for k in range(j + 1)]
            false_terms = [l_open(j + 1)] + [float(_lse(tail_terms[k], axis=None)) for k in range(j)]
            lfalse_m[m] = float(_lse(np.array(false_terms), axis=0))
            lnow_per.append(_lse(np.stack(tail_terms), axis=0))
        lfalse_mix = float(_lse(log_priors + lfalse_m, axis=None))
        pr_j = 1.0 / (1.0 + math.exp(lfalse_mix - lreal_mix)) if np.isfinite(lreal_mix) else 0.0

        lnow_grid = _mix_grid(log_priors, pats, lnow_per, n)
        lall_real = float(_lse(lnow_grid, axis=None))
        lall = float(np.logaddexp(lall_real, l_open(j + 1)))
        now_j = np.exp(lnow_grid - lall)
        la_grid = _mix_grid(log_priors, pats, [la_list[m][j] for m in range(M)], n)
        filt_j = _norm_log(la_grid)

        L_per_pat = None
        if use_heading:
            spans_k = [k for k in range(j) if p_false > 0 or k == j - 1]
            pre_h = _heading_leg_ratios(tr, meas["heading"], t_stop, j, stand, spans_k)
            if pre_h is not None:
                L_per_pat = [
                    _pattern_heading_ratio(pats[m], j, la_list[m], pat_logw[m],
                                           head_grid[j][pat_stops[m], pats[m].direction], l_real, pre_h)
                    for m in range(M)
                ]
                with np.errstate(divide="ignore"):
                    log_L_per = [np.log(L) for L in L_per_pat]
                la_h_grid = _mix_grid(log_priors, pats, [la_list[m][j] + log_L_per[m] for m in range(M)], n)
                filt_j = _norm_log(la_h_grid)
                mass = float(now_j.sum())
                if mass > 0:
                    lnow_h_grid = _mix_grid(log_priors, pats, [lnow_per[m] + log_L_per[m] for m in range(M)], n)
                    now_h = _norm_log(lnow_h_grid)
                    if float(now_h.sum()) > 0:
                        now_j = now_h * mass

        # Live pattern posterior P(m | stops 0..j), keeping P(all false) unchanged under heading
        lnow_tot_m = np.array([float(_lse(lnow_per[m], axis=None)) for m in range(M)])
        if L_per_pat is not None and np.isfinite(lall_real):
            with np.errstate(divide="ignore"):
                lnow_h_tot_m = np.array([float(_lse(lnow_per[m] + np.log(L_per_pat[m]), axis=None)) for m in range(M)])
            lall_h_real = float(_lse(log_priors + lnow_h_tot_m, axis=None))
            if np.isfinite(lall_h_real):
                lnow_tot_m = lnow_h_tot_m + (lall_real - lall_h_real)
        ltot_m = np.logaddexp(lnow_tot_m, l_open(j + 1))
        pat_p_j = _norm_log(log_priors + ltot_m)
        return filt_j, pr_j, now_j, pat_p_j, L_per_pat

    if not full:
        filt_last, pr_last, now_last, pat_p_last, _ = _filtered_at(J - 1)
        return Localisation(t_stop=t_stop, leg_m=leg_m, filt=filt_last[None], smooth=None,
                            p_real_filt=np.array([pr_last]), p_real=None, now_filt=now_last[None],
                            patterns=pats, pattern_p_filt=pat_p_last[None], pattern_p=None)

    # Full pass: filtered at every stop, backward pass, smoothed, and mixture Viterbi
    filt = np.zeros((J, n, 2))
    p_real_filt = np.ones(J)
    now_filt = np.zeros((J, n, 2))
    pattern_p_filt = np.zeros((J, M))
    last_L_per: list[np.ndarray] | None = None
    last_j = -1
    for j in range(J):
        filt[j], p_real_filt[j], now_filt[j], pattern_p_filt[j], L_per = _filtered_at(j)
        if L_per is not None:
            last_L_per, last_j = L_per, j

    # Per-pattern backward pass & Viterbi
    post_list: list[np.ndarray] = []
    lz_m = np.full(M, -np.inf)
    cand_paths: list[tuple[np.ndarray, int]] = []
    for m, pat in enumerate(pats):
        stops_idx, d = pat_stops[m], pat.direction
        k_m = len(stops_idx)
        lw_m = pat_logw[m]
        lb_m = np.full((J, k_m), -np.inf)
        for k in range(J - 1, -1, -1):
            terms = [tail_grid[k, J - 1][stops_idx, d]]  # the last real stop
            for j in range(k + 1, J):
                if (k, j) in lw_m:
                    terms.append(_lse(lw_m[k, j] + lb_m[j, None, :], axis=1))
            lb_m[k] = _lse(np.stack(terms), axis=0)
        post_list.append(la_list[m] + lb_m)
        lz_m[m] = float(_lse(np.stack([la_list[m][k] + tail_grid[k, J - 1][stops_idx, d] for k in range(J)]), axis=None))
        head_m = [head_grid[j][stops_idx, d] for j in range(J)]
        tail_m = [tail_grid[j, J - 1][stops_idx, d] for j in range(J)]
        local_path, l_pm = _viterbi_pattern(J, k_m, lw_m, head_m, tail_m, l_real)
        if np.isfinite(l_pm):
            global_path = np.where(local_path >= 0, stops_idx[np.maximum(local_path, 0)], -1)
            cand_paths.append((global_path, d))

    lz_mix = float(_lse(log_priors + lz_m, axis=None))
    # p_real (outside heading, so compass never alters whether stops were real)
    p_real = np.zeros(J)
    for j in range(J):
        post_grid_j = _mix_grid(log_priors, pats, [post_list[m][j] for m in range(M)], n)
        p_real[j] = min(math.exp(float(_lse(post_grid_j, axis=None)) - lz_mix), 1.0) if np.isfinite(lz_mix) else 0.0

    # One ride-level heading update across patterns for hindsight smooth, pattern_p, and Viterbi
    r_pat = np.ones(M)
    if last_L_per is not None and np.isfinite(lz_mix):
        p_m_real = _norm_log(log_priors + lz_m)
        w_m = np.empty(M)
        for m in range(M):
            sm_m = _norm_log(post_list[m][last_j])
            w_m[m] = float(sm_m @ last_L_per[m]) if float(sm_m.sum()) > 0 else float(last_L_per[m].mean())
        w_bar = float(p_m_real @ w_m)
        if w_bar > 0:
            r_pat = w_m / w_bar

    with np.errstate(divide="ignore"):
        log_r_pat = np.log(r_pat)
    smooth = np.zeros((J, n, 2))
    for j in range(J):
        if last_L_per is not None and j == last_j:
            with np.errstate(divide="ignore"):
                per = [post_list[m][j] + np.log(last_L_per[m]) for m in range(M)]
            smooth[j] = _norm_log(_mix_grid(log_priors, pats, per, n))
        else:
            smooth[j] = _norm_log(_mix_grid(log_priors, pats, [post_list[m][j] for m in range(M)], n, extra_log=log_r_pat))

    l_none = l_open(J)
    l_total_mix = float(np.logaddexp(lz_mix, l_none))
    # Hindsight posterior over patterns (real part weighted by r_pat; all-false unaffected)
    pat_real_log = log_priors + lz_m + log_r_pat
    pat_tot_log = np.logaddexp(pat_real_log, log_priors + l_none)
    pattern_p = _norm_log(pat_tot_log)

    # Deduplicate candidate Viterbi paths and sum probability across all patterns that agree
    seen_cands: set[tuple[tuple[int, ...], int]] = set()
    best_p = float(np.exp(l_none - l_total_mix))
    best_path = np.full(J, -1)
    best_dir = -1
    stop_maps = [{int(s): u for u, s in enumerate(p.stops)} for p in pats]
    for gpath, d in cand_paths:
        key = (tuple(int(x) for x in gpath), d)
        if key in seen_cands:
            continue
        seen_cands.add(key)
        scores = np.array([
            log_priors[m] + log_r_pat[m] + _score_path_under_pattern(
                gpath, d, pats[m], stop_maps[m], pat_logw[m], l_open, head_grid, tail_grid, l_real)
            for m in range(M)
        ])
        l_cand = float(_lse(scores, axis=None))
        p_cand = float(np.exp(l_cand - l_total_mix)) if np.isfinite(l_cand) else 0.0
        if p_cand > best_p:
            best_p, best_path, best_dir = p_cand, gpath, d

    return Localisation(t_stop=t_stop, leg_m=leg_m, filt=filt, smooth=smooth,
                        p_real_filt=p_real_filt, p_real=p_real, now_filt=now_filt,
                        path=best_path, path_dir=best_dir, path_p=min(best_p, 1.0),
                        patterns=pats, pattern_p_filt=pattern_p_filt, pattern_p=pattern_p)


def _viterbi_pattern(J: int, k_m: int, logw_m: dict, head_m: list[np.ndarray],
                     tail_m: list[np.ndarray], l_real: float) -> tuple[np.ndarray, float]:
    """Best real-stop path (in pattern-local indices 0..k_m-1, -1 for false) and its log joint probability."""
    if J == 0 or k_m == 0:
        return np.zeros(0, int), -np.inf
    m = np.full((J, k_m), -np.inf)
    back = np.full((J, k_m, 2), -1)  # (k, u) of the real stop before (j, v); -1: none
    for j in range(J):
        best = head_m[j] + l_real - math.log(k_m)  # the first real stop
        for k in range(j):
            if (k, j) not in logw_m:
                continue
            x = m[k, :, None] + logw_m[k, j]  # [u, v] (lower & diag are -inf)
            u = np.argmax(x, axis=0)
            v = x[u, np.arange(k_m)]
            better = v > best
            best[better] = v[better]
            back[j, better, 0] = k
            back[j, better, 1] = u[better]
        m[j] = best
    tail_scores = [m[j] + tail_m[j] for j in range(J)]
    ends = np.array([float(np.max(s)) for s in tail_scores])
    j = int(np.argmax(ends))
    l_best = float(ends[j])
    path = np.full(J, -1)
    if not np.isfinite(l_best):
        return path, -np.inf
    u = int(np.argmax(tail_scores[j]))
    while j >= 0:
        path[j] = u
        j, u = int(back[j, u, 0]), int(back[j, u, 1])
    return path, l_best


def _score_path_under_pattern(path: np.ndarray, direction: int, pat: StopPattern,
                              stop_map: dict[int, int], logw_m: dict, l_open,
                              head_grid: list[np.ndarray], tail_grid: dict, l_real: float) -> float:
    """Exact log p(observations, path | pat), or -inf if `path` is not valid under `pat`."""
    if direction != pat.direction:
        return -np.inf
    real_j = np.flatnonzero(path >= 0)
    J = len(path)
    if len(real_j) == 0:
        return l_open(J)
    us = []
    for j in real_j:
        u = stop_map.get(int(path[j]))
        if u is None:
            return -np.inf
        us.append(u)
    if any(b <= a for a, b in zip(us, us[1:])):
        return -np.inf
    j0, jl = int(real_j[0]), int(real_j[-1])
    score = float(head_grid[j0][int(path[j0]), direction]) + l_real - math.log(len(pat.stops))
    for k, uk, j, uj in zip(real_j, us, real_j[1:], us[1:]):
        lw = logw_m.get((int(k), int(j)))
        if lw is None:
            return -np.inf
        score += float(lw[uk, uj])
    score += float(tail_grid[jl, J - 1][int(path[jl]), direction])
    return score


def describe(loc: Localisation, truth: list[str] | None = None) -> list[str]:
    """One line per stop: what the forward pass believes at that moment."""
    tr = trackmod.load()
    lines = []
    for j in range(len(loc.t_stop)):
        p = loc.filt[j]
        a, d = np.unravel_index(np.argmax(p), p.shape)
        line = (f"stop {j + 1:2d} at {loc.t_stop[j]:5d} s: {tr.stations[a]:18s} {'south' if d == 0 else 'north'}bound"
                f"  p={p[a, d]:.2f}  a stop: p={loc.p_real_filt[j]:.2f}")
        if truth and j < len(truth):
            pt = p[tr.stations.index(truth[j])].sum()
            line += f"   truth {truth[j]:18s} p={pt:.2f} {'ok' if tr.stations[a] == truth[j] else 'WRONG'}"
        if j:
            line += f"   (leg {loc.leg_m[j - 1]:5.0f} m)"
        lines.append(line)
    return lines
