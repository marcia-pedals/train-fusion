"""Second layer: where on the line are we? An HMM over station stops.

The first layer (model/infer.py) knows nothing about the map; it reports when the train
stood and how far it ran in between, which stops() turns into the stops this layer is given.
This layer explains those with the map:

  hidden state at the j-th stop:          (station, direction of travel)
  transition j -> j+1:                    to any station further along in that direction
                                          (a skipped station costs P_SKIP)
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
from model import along, hmm, states
from model.infer import N_REFINE, Result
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


def _heading_likelihood(tr, h: np.ndarray | None, t_stop: np.ndarray, j: int,
                        stand: np.ndarray | None, la: np.ndarray, logw: dict,
                        south: np.ndarray, l_open, l_real: float) -> np.ndarray | None:
    """[n_stations, 2] effective bounded likelihood ratio at stop j.

    At j == 0, uses the arrival window around stop j. At j > 0, scores each incoming
    transition (k, a) -> (j, b) with the geometric mean of the departure heading match at
    station a (as the train pulls out of stop k) and the arrival heading match at station b
    (around stop j), keeping the single-observation sway cap unchanged while using both ends
    of the leg."""
    if h is None:
        return None
    n = len(tr.stations)
    tj = int(t_stop[j])
    t_prev = int(t_stop[j - 1]) if j > 0 else max(tj - 15, 0)
    arr_only = _station_heading_like(tr, _circ_mean_deg(h[max(tj - 30, t_prev):min(tj + 15, len(h))]))
    if j == 0:
        return _bounded_heading_ratio(arr_only)

    L_first = _bounded_heading_ratio(arr_only)
    any_used = L_first is not None
    t_first = np.full((n, 2), l_open(j) + l_real - np.log(2 * n))
    if L_first is not None:
        t_first = t_first + np.log(L_first)
    terms = [t_first]
    for k in range(j):
        if (k, j) not in logw:
            continue
        tk = int(t_stop[k])
        like_arr = _station_heading_like(tr, _circ_mean_deg(h[max(tj - 30, tk):min(tj + 15, len(h))]))
        if stand is not None:
            mv = np.flatnonzero(~stand[tk:min(tj + 1, len(stand))])
            t_dep = tk + int(mv[0]) if len(mv) else tk
        else:
            t_dep = tk
        like_dep = _station_heading_like(tr, _circ_mean_deg(h[max(tk, t_dep - 5):min(t_dep + 30, tj + 1, len(h))]))
        if like_dep is None and like_arr is None:
            terms.append(_forward(la[k], logw[k, j], south))
            continue
        any_used = True
        cols = []
        for d, mask in enumerate((south, south.T)):
            if like_dep is not None and like_arr is not None:
                like_ab = np.sqrt(like_dep[:, d, None] * like_arr[None, :, d])
            elif like_dep is not None:
                like_ab = np.broadcast_to(like_dep[:, d, None], (n, n))
            else:
                like_ab = np.broadcast_to(like_arr[None, :, d], (n, n))
            w_ab = np.where(mask, logw[k, j] + np.log(_bounded_heading_ratio(like_ab)), -np.inf)
            cols.append(_lse(la[k, :, d, None] + w_ab, axis=0))
        terms.append(np.stack(cols, axis=1))
    if not any_used:
        return None
    la_h = _lse(np.stack(terms), axis=0)
    with np.errstate(invalid="ignore"):
        diff = np.clip(la_h - la[j], -20.0, 20.0)
    return np.where(np.isfinite(la[j]) & np.isfinite(la_h), np.exp(diff), 1.0)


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


def _span_logw(tr, dist, v, meas, use, t0, t1, d, n_false, p_false, pre=None):
    """[n, n] log p(a span of the first layer's output | it ran from station a to station b),
    including that n_false stops inside it were false and the one at its end real.

    Whether stops were real is decided by the distance alone: the span's total is what
    the distance (and the skip and false priors) give it, and yaw only moves weight between
    the station pairs within it. (Let yaw vote on it too and a ride whose yaw fits the
    track badly everywhere is explained best by calling most of its stops false.)

    And only the weight of the leg measured well (the distance's core): yaw compares the
    track with positions from the odometry stretched onto the leg, which a leg measured badly
    (an outlier) puts in the wrong places. Each pair's outlier weight is what the distance
    gives it, whatever yaw says."""
    n = len(tr.stations)
    d = max(d, 1.0)
    if pre is None:
        idx = np.arange(n)
        true_d = tr.leg_m(idx[:, None], idx[None, :]).astype(float)
        np.fill_diagonal(true_d, 1.0)
        log_true_d = np.log(true_d)
        skip_prior = (np.abs(idx[None, :] - idx[:, None]) - 1) * np.log(P_SKIP)
    else:
        true_d, log_true_d, skip_prior = pre
    # distance (measured well, or badly) and priors
    prior = skip_prior
    if n_false:
        # where the false stops fell: anywhere along the leg (ordered uniforms)
        prior = prior + math.lgamma(n_false + 1) - n_false * log_true_d
    lcore, lout = (x + prior for x in leg_loglik_parts(d, true_d))
    np.fill_diagonal(lcore, -np.inf)
    np.fill_diagonal(lout, -np.inf)
    total = _lse(np.logaddexp(lcore, lout), axis=None)
    if not np.isfinite(total):  # nothing explains it: its distance anywhere on the line
        lw, total = np.logaddexp(lcore, lout), -np.log(tr.length_m)
    else:
        ls = np.zeros((n, n))
        if "yaw" in use:
            a, b = np.nonzero(lcore >= lcore.max() - LEG_PRUNE)
            ls[a, b] = _leg_yaw_ll(tr, dist, v, meas, t0, t1, a, b, d)
        core_total = _lse(lcore, axis=None)
        lw_core = lcore + ls
        if np.isfinite(core_total):
            lw_core += core_total - _lse(lw_core, axis=None)
        lw = np.logaddexp(lw_core, lout)
    # an unexplained span: any hop ahead, P_UNEXPLAINED as likely as all the explanations
    lw = np.logaddexp(lw, total + np.log(P_UNEXPLAINED / (n * (n - 1))))
    np.fill_diagonal(lw, -np.inf)
    return lw + _times_log(n_false, p_false) + np.log1p(-p_false)


def _times_log(m, p):
    """m x log p, with 0 x log 0 = 0."""
    m = np.asarray(m, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(m == 0, 0.0, m * np.log(p))


def _lse(x, axis):
    m = np.max(x, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    with np.errstate(divide="ignore"):
        out = np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True)) + m
    return out.reshape(()) if axis is None else np.squeeze(out, axis=axis)


def _forward(la, lw, south=None):
    """la [n, 2] log belief at the earlier stop, lw [n, n] span -> [n, 2] at the later one.
    Direction 0 = south (station index increases), 1 = north."""
    if south is None:
        south = np.triu(np.ones(lw.shape, bool), 1)
    return np.stack([_lse(la[:, 0, None] + np.where(south, lw, -np.inf), axis=0),
                     _lse(la[:, 1, None] + np.where(south.T, lw, -np.inf), axis=0)], axis=1)


def _backward(lb, lw, south=None):
    if south is None:
        south = np.triu(np.ones(lw.shape, bool), 1)
    return np.stack([_lse(np.where(south, lw, -np.inf) + lb[None, :, 0], axis=1),
                     _lse(np.where(south.T, lw, -np.inf) + lb[None, :, 1], axis=1)], axis=1)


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


def localise(res: Result, f: dict, use=ALL, causal=False, p_false=P_FALSE) -> Localisation:
    """`use`: which optional measurements to include. `causal`: what a
    phone could show live at each stop (see above). `p_false`: prior that a stop the
    first layer found was not at a station (0: trust them all).

    Causal: `smooth`, `p_real`, `path` and `path_p` are from the last stop's run (given everything up to it)."""
    tr = trackmod.load()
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
        return _localise(tr, meas, use, t_stop, odometry(res.v, stand_full), res.v, p_false, stand=stand_full)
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
                              stand=stand, full=(j == last_idx), span_cache=span_cache, valid_upto=t_conv))
    if not runs:
        stand_c = standing(res, True)
        return _localise(tr, meas, use, t_stop, odometry(res.v_filt, stand_c), res.v_filt, p_false, stand=stand_c)
    last = runs[-1]
    return Localisation(t_stop=t_stop, leg_m=np.array([r.leg_m[-1] for r in runs[1:]]),
                        filt=np.array([r.filt[-1] for r in runs]), smooth=last.smooth,
                        p_real_filt=np.array([r.p_real_filt[-1] for r in runs]), p_real=last.p_real,
                        now_filt=np.array([r.now_filt[-1] for r in runs]), path=last.path, path_dir=last.path_dir,
                        path_p=last.path_p)


def _apply_heading(belief: np.ndarray, L: np.ndarray | None) -> np.ndarray:
    """Multiply a [n, 2] belief table by likelihood ratio L, preserving its total probability mass."""
    if L is None:
        return belief
    mass = float(belief.sum())
    if mass <= 0:
        return belief
    upd = belief * L
    s = float(upd.sum())
    return upd * (mass / s) if s > 0 else belief


def _localise(tr, meas, use, t_stop, dist, v, p_false, stand: np.ndarray | None = None, full: bool = True,
              span_cache: dict | None = None, valid_upto: int = -1) -> Localisation:
    """The layer over the stops t_stop, given the first layer's odometry and speed."""
    n = len(tr.stations)
    leg_m = np.diff(dist[t_stop])
    J = len(t_stop)
    if J == 0:
        z = np.zeros((0, n, 2))
        return Localisation(t_stop=t_stop, leg_m=leg_m, filt=z, smooth=z, p_real_filt=np.zeros(0), p_real=np.zeros(0),
                            now_filt=z, path=np.zeros(0, int), path_p=1.0)
    idx = np.arange(n)
    true_d = tr.leg_m(idx[:, None], idx[None, :]).astype(float)
    np.fill_diagonal(true_d, 1.0)
    pre = (true_d, np.log(true_d), (np.abs(idx[None, :] - idx[:, None]) - 1) * np.log(P_SKIP))
    south = np.triu(np.ones((n, n), bool), 1)
    # spans between two real stops k < j, with the j - k - 1 stops between them false
    # (any number of them: each costs a factor p_false; none at all when that is 0)
    spans = [(k, j) for j in range(J) for k in range(j) if p_false > 0 or k == j - 1]
    logw = {}
    for k, j in spans:
        if span_cache is not None and (k, j) in span_cache and t_stop[j] <= valid_upto:
            logw[k, j] = span_cache[k, j]
        else:
            w = _span_logw(tr, dist, v, meas, use, t_stop[k], t_stop[j],
                           dist[t_stop[j]] - dist[t_stop[k]], j - k - 1, p_false, pre=pre)
            logw[k, j] = w
            if span_cache is not None:
                span_cache[k, j] = w
    # a false stop with no real stop after it (before the first, after the last):
    # anywhere on an average leg; times how many
    l_open = lambda m: _times_log(m, p_false * (n - 1) / tr.length_m)
    l_real = np.log1p(-p_false)

    # forward: la[j] = log p(stops up to j, j real, state at j)
    la = np.zeros((J, n, 2))
    for j in range(J):
        terms = [np.full((n, 2), l_open(j) + l_real - np.log(2 * n))]  # the first real stop
        terms += [_forward(la[k], logw[k, j], south) for k in range(j) if (k, j) in logw]
        la[j] = _lse(np.stack(terms), axis=0)
    lreal = np.array([_lse(la[j], axis=None) for j in range(J)])

    def norm(x):
        x = np.exp(x - _lse(x, axis=None))
        return x / x.sum()

    use_heading = "heading" in use and meas["heading"] is not None

    if not full:
        j = J - 1
        lfalse = _lse(np.r_[l_open(j + 1), lreal[:j] + l_open(j - np.arange(j))], axis=0)
        pr_last = 1 / (1 + np.exp(lfalse - lreal[j])) if np.isfinite(lreal[j]) else 0.0
        terms = np.stack([la[k] + l_open(j - k) for k in range(j + 1)])
        lall = np.logaddexp(_lse(terms, axis=None), l_open(j + 1))
        now_last = np.exp(_lse(terms, axis=0) - lall)
        filt_last = norm(la[j])
        if use_heading:
            L = _heading_likelihood(tr, meas["heading"], t_stop, j, stand=stand,
                                    la=la, logw=logw, south=south, l_open=l_open, l_real=l_real)
            filt_last = _apply_heading(filt_last, L)
            now_last = _apply_heading(now_last, L)
        return Localisation(t_stop=t_stop, leg_m=leg_m, filt=filt_last[None], smooth=None,
                            p_real_filt=np.array([pr_last]), p_real=None, now_filt=now_last[None])

    # backward: lb[k] = log p(stops after k | k real, state at k)
    lb = np.zeros((J, n, 2))
    for k in range(J - 1, -1, -1):
        terms = [np.full((n, 2), l_open(J - 1 - k))]  # the last real stop
        terms += [_backward(lb[j], logw[k, j], south) for j in range(k + 1, J) if (k, j) in logw]
        lb[k] = _lse(np.stack(terms), axis=0)
    lz = _lse(lreal + l_open(J - 1 - np.arange(J)), axis=0)
    # p(j real | stops up to j): against "j false", every real stop before it (or none)
    p_real_filt = np.ones(J)
    for j in range(J):
        lfalse = _lse(np.r_[l_open(j + 1), lreal[:j] + l_open(j - np.arange(j))], axis=0)
        p_real_filt[j] = 1 / (1 + np.exp(lfalse - lreal[j])) if np.isfinite(lreal[j]) else 0.0
    # the last real stop among 0..j is k: k real, the j - k stops after it false
    now_filt = np.zeros((J, n, 2))
    for j in range(J):
        terms = np.stack([la[k] + l_open(j - k) for k in range(j + 1)])
        lall = np.logaddexp(_lse(terms, axis=None), l_open(j + 1))
        now_filt[j] = np.exp(_lse(terms, axis=0) - lall)
    post = la + lb
    p_real = np.minimum(np.array([np.exp(_lse(post[j], axis=None) - lz) for j in range(J)]), 1.0)
    filt = np.array([norm(la[j]) for j in range(J)]).reshape(J, n, 2)
    smooth = np.array([norm(post[j]) for j in range(J)]).reshape(J, n, 2)
    paths_by_dir, l_paths_by_dir = _viterbi_by_dir(J, n, logw, l_open, l_real)

    # Post-hoc compass update (outside the HMM, so p_real is never affected)
    r_dir = np.ones(2)
    if use_heading:
        last_L = None
        last_j = -1
        for j in range(J):
            L = _heading_likelihood(tr, meas["heading"], t_stop, j, stand=stand,
                                    la=la, logw=logw, south=south, l_open=l_open, l_real=l_real)
            if L is not None:
                filt[j] = _apply_heading(filt[j], L)
                now_filt[j] = _apply_heading(now_filt[j], L)
                last_L, last_j = L, j
        if last_L is not None:
            # One ride-level direction update for hindsight smooth & Viterbi, keeping total
            # real-stop probability unchanged (sum_d P(d | D) * r_dir[d] = 1).
            lz_d = np.array([_lse(np.array([_lse(la[j, :, d], axis=None) for j in range(J)]) + l_open(J - 1 - np.arange(J)), axis=0)
                             for d in range(2)])
            p_dir = np.exp(lz_d - _lse(lz_d, axis=None))
            w_dir = np.array([
                float((smooth[last_j, :, d] * last_L[:, d]).sum() / smooth[last_j, :, d].sum())
                if smooth[last_j, :, d].sum() > 0 else float(last_L[:, d].mean())
                for d in range(2)
            ])
            w_bar = float(p_dir @ w_dir)
            if w_bar > 0:
                r_dir = w_dir / w_bar
                for j in range(J):
                    smooth[j] = _apply_heading(smooth[j], last_L if j == last_j else r_dir[None, :])

    l_total = np.logaddexp(lz, l_open(J))
    l_none = float(l_open(J))
    p_dirs = [float(np.exp(l_paths_by_dir[d] - l_total)) * r_dir[d] if np.isfinite(l_paths_by_dir[d]) else 0.0
              for d in range(2)]
    p_none = float(np.exp(l_none - l_total))
    best_d = 0 if p_dirs[0] >= p_dirs[1] else 1
    if p_dirs[best_d] > p_none:
        path, path_dir, path_p = paths_by_dir[best_d], best_d, min(p_dirs[best_d], 1.0)
    else:
        path, path_dir, path_p = np.full(J, -1), -1, min(p_none, 1.0)
    return Localisation(t_stop=t_stop, leg_m=leg_m, filt=filt, smooth=smooth,
                        p_real_filt=p_real_filt, p_real=p_real, now_filt=now_filt,
                        path=path, path_dir=path_dir, path_p=path_p)


def _viterbi_by_dir(J, n, logw, l_open, l_real):
    """Best real-stop path in each direction (0 south, 1 north) and its log joint probability."""
    if J == 0:
        return [np.zeros(0, int), np.zeros(0, int)], [-np.inf, -np.inf]
    allowed = (np.triu(np.ones((n, n), bool), 1),)
    allowed += (allowed[0].T,)
    m = np.zeros((J, n, 2))
    back = np.full((J, n, 2, 2), -1)  # (k, a) of the real stop before (j, b, d); -1: none
    for j in range(J):
        best = np.full((n, 2), l_open(j) + l_real - np.log(2 * n))  # the first real stop
        for k in range(j):
            if (k, j) not in logw:
                continue
            for d in range(2):
                x = m[k][:, d, None] + np.where(allowed[d], logw[k, j], -np.inf)  # [a, b]
                a = np.argmax(x, axis=0)
                v = x[a, np.arange(n)]
                better = v > best[:, d]
                best[better, d] = v[better]
                back[j, better, d, 0] = k
                back[j, better, d, 1] = a[better]
        m[j] = best
    paths, l_paths = [], []
    for d in range(2):
        ends = np.array([np.max(m[j, :, d]) + l_open(J - 1 - j) for j in range(J)])
        j = int(np.argmax(ends))
        l_paths.append(float(ends[j]))
        path = np.full(J, -1)
        b = int(np.argmax(m[j, :, d]))
        while j >= 0:
            path[j] = b
            j, b = (int(x) for x in back[j, b, d])
        paths.append(path)
    return paths, l_paths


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
