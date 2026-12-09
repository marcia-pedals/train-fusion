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
    yaw        (phone resting only) the rotation rate about the vertical during the leg
               ~ N(direction x speed x track curvature at the position the leg hypothesis
               puts us, YAW_SD), a robust version, discounted for correlation
    heading    (recordings with iOS's attitude; any phone state) the compass heading of
               travel against the track's heading at that position and direction
    baro       (recordings with a barometer; any phone state) pressure altitude against
               the track's elevation along the leg, up to a free offset per leg
  measurement at a stop: heading again, against the track's heading at each station.
  Whatever a recording lacks simply contributes nothing, so older recordings are
  treated exactly as before.

Start: any station, either direction, equally likely. The forward pass gives, after every
stop, the probability of each station using only the past, which is what a phone
could show live; between stops, position = that station + direction x distance since.
With `causal=True` its inputs are causal too: the stops are read off the first
layer's filtered modes, and at each stop the whole layer is run again on the first
layer's speeds smoothed over everything up to that stop (Result.v_upto), so every leg so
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
from model import hmm, states
from model.infer import Result
from model.states import DT

ALL = ("yaw", "heading", "baro")  # the optional measurements; distance is always used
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
# heading (recordings with iOS's attitude): on two rides it was within 20
# degrees of the track always, but off by a steady 13 degrees for one whole stretch. A
# steady offset is poison for telling one place from another by its track direction (with
# sd 12 it made one ride worse), so the sd is set wide: heading then decides
# north- or southbound and barely votes on position.
HEADING_SD = 30.0  # degrees
HEADING_OUTLIER = 0.02
HEADING_WEIGHT = 0.05  # its error is a slow offset, not noise: count 1 second in 20
# ... and sometimes not a steady one: on one ride the compass drifted 150 degrees over the
# ride (iOS still rating its magnetometer calibration high), which made heading decide the
# wrong direction. So each leg's heading (and each stop's) may be off altogether, and then
# says nothing; with this anywhere from 0.05 to 0.5 that ride came out right.
HEADING_P_OFF = 0.2
HEADING_VS_ANY = np.log(360 / (np.sqrt(2 * np.pi) * HEADING_SD))  # Gaussian peak against any heading


def _heading_off(ratio):
    """Heading log-likelihood against any heading -> the same, allowing that it's off."""
    return np.logaddexp(np.log1p(-HEADING_P_OFF) + ratio, np.log(HEADING_P_OFF))
# barometer (recordings with one; any phone state): pressure altitude against track
# elevation, free offset per leg (weather, the car's own pressure); residual 2.4-3.7 m
BARO_SD = 3.5  # m
BARO_OUTLIER = 0.05
BARO_WEIGHT = 0.05  # the car's pressure wanders over tens of seconds: count 1 second in 20
MIN_BARO_SPEED = 2.0  # m/s: leave out the dwell, where opening doors step the pressure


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


def _leg_loglik(tr, dist, v, meas, use, t0, t1, a, b, d_meas):
    """[P] log p(what was measured along the leg | it ran from station a[i] to station b[i]),
    beyond its length, for P hypotheses at once (a, b: [P] station indices). dist, v: the
    first layer's odometry and speed."""
    # metres into the leg: the first layer's odometry stretched so the leg ends exactly at b
    pos = (dist[t0:t1] - dist[t0]) * tr.leg_m(a, b)[:, None] / d_meas  # [P, t1 - t0]
    v = v[t0:t1]
    ll = np.zeros(len(a))
    if "yaw" in use:
        ok = np.isfinite(meas["yaw"][t0:t1]) & (v > MIN_YAW_SPEED)
        if ok.sum() >= 5:
            pred = v[ok] * tr.curvature_on_leg(a, b, pos[:, ok])
            ll += _robust((meas["yaw"][t0:t1][ok] - pred) / meas["yaw_sd"][t0:t1][ok], YAW_OUTLIER, YAW_WEIGHT)
    if "heading" in use and meas["heading"] is not None:
        ok = np.isfinite(meas["heading"][t0:t1])
        if ok.sum() >= 5:
            diff = (meas["heading"][t0:t1][ok] - tr.heading_on_leg(a, b, pos[:, ok]) + 180) % 360 - 180
            ll += _heading_off(_robust(diff / HEADING_SD, HEADING_OUTLIER, HEADING_WEIGHT)
                               + HEADING_WEIGHT * ok.sum() * HEADING_VS_ANY)
    if "baro" in use and meas["baro"] is not None:
        ok = v > MIN_BARO_SPEED
        if ok.sum() >= 20:
            r = meas["baro"][t0:t1][ok] - tr.elevation_on_leg(a, b, pos[:, ok])
            ll += _robust((r - np.median(r, axis=1, keepdims=True)) / BARO_SD, BARO_OUTLIER, BARO_WEIGHT)
    return ll


def _stop_loglik(tr, meas, use, t):
    """[n_stations, 2] log p(heading measured around a stop | station, direction)."""
    n = len(tr.stations)
    out = np.zeros((n, 2))
    if "heading" in use and meas["heading"] is not None:
        h = meas["heading"][max(t - 15, 0):t + 15]
        h = h[np.isfinite(h)]
        if len(h) >= 5:
            r = np.radians(h)
            here = np.degrees(np.arctan2(np.sin(r).mean(), np.cos(r).mean()))
            for d, direction in enumerate((1, -1)):
                diff = (here - tr.heading_standing(direction) + 180) % 360 - 180
                z = diff / HEADING_SD
                out[:, d] = _heading_off(np.log((1 - HEADING_OUTLIER) * np.exp(-0.5 * z * z) + HEADING_OUTLIER * 0.05)
                                         + HEADING_VS_ANY)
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


def _span_logw(tr, dist, v, meas, use, t0, t1, d, n_false, p_false, pre=None):
    """[n, n] log p(a span of the first layer's output | it ran from station a to station b),
    including that n_false stops inside it were false and the one at its end real.

    Whether stops were real is decided by the distance alone: the span's total is what
    the distance (and the skip and false priors) give it, and the other measurements only
    move weight between the station pairs within it, like the heading at a stop. (Let them
    vote on it too and a ride whose yaw or heading fits the track badly everywhere is
    explained best by calling most of its stops false.)

    And only the weight of the leg measured well (the distance's core): they compare the
    track with positions from the odometry stretched onto the leg, which a leg measured badly
    (an outlier) puts in the wrong places. Each pair's outlier weight is what the distance
    gives it, whatever they say. (Shared out over all of it, they took the weight from the
    true pair of a leg measured far short and gave it to pairs whose curves happened to fit.)"""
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
        # the other measurements share out the core's weight: only among the pairs it leaves
        # in the running (the rest would share out a weight too small to matter)
        ls = np.zeros((n, n))
        if use:
            a, b = np.nonzero(lcore >= lcore.max() - LEG_PRUNE)
            ls[a, b] = _leg_loglik(tr, dist, v, meas, use, t0, t1, a, b, d)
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


def localise(res: Result, f: dict, use=ALL, causal=False, p_false=P_FALSE) -> Localisation:
    """`use`: which optional measurements to include; each also needs the recording to
    have the sensor (and, for yaw and heading, the phone to be resting). `causal`: what a
    phone could show live at each stop (see above). `p_false`: prior that a stop the
    first layer found was not at a station (0: trust them all).

    Causal: `smooth`, `p_real`, `path` and `path_p` are from the last stop's run (given everything up to it)."""
    tr = trackmod.load()
    heading = res.travel_heading_filt if causal and res.travel_heading_filt is not None else res.travel_heading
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
    meas = {"yaw": yaw, "yaw_sd": yaw_sd,
            "heading": heading if heading is not None and np.isfinite(heading).any() else None,
            "baro": f["baro_alt"].astype(float) if "baro_alt" in f else None}
    t_stop = stops(res, f, causal)
    # the legs' distances: no distance while the train is taken to be standing, else a long
    # hold, at a P(moving) of a few tenths, adds hundreds of metres to the next leg.
    # Standing as the stops' own rule has it, except that live, at each stop, it is read off
    # the same smoothing over everything up to then as the speeds: the filter is slow to
    # believe a departure, and would take tens of seconds off the start of every leg.
    odometry = lambda v, stand: np.r_[0, np.cumsum(np.where(stand, 0.0, v) * DT)]
    if not causal:
        return _localise(tr, meas, use, t_stop, odometry(res.v, standing(res, False)), res.v, p_false)
    runs = []
    prev_g = prev_b = None
    v = res.v_filt.copy()
    stand = np.zeros(len(v), bool)
    span_cache: dict = {}
    loge_cache: list = []
    last_idx = len(t_stop) - 1
    for j, tj in enumerate(t_stop):
        tj = int(tj)
        g, b_msg, t_conv = hmm.smooth_upto_cached(res.msgs, res.log_b, res.trans, tj, prev_g, prev_b)
        prev_g, prev_b = g, b_msg
        s0 = t_conv + 1
        v[s0:tj + 1] = g[s0:] @ states.V
        stand[s0:tj + 1] = g[s0:, states.N_STOPPED:].sum(axis=1) < 0.5
        runs.append(_localise(tr, meas, use, t_stop[:j + 1], odometry(v, stand), v, p_false,
                              full=(j == last_idx), span_cache=span_cache, loge_cache=loge_cache, valid_upto=t_conv))
    if not runs:
        return _localise(tr, meas, use, t_stop, odometry(res.v_filt, standing(res, True)), res.v_filt, p_false)
    last = runs[-1]
    return Localisation(t_stop=t_stop, leg_m=np.array([r.leg_m[-1] for r in runs[1:]]),
                        filt=np.array([r.filt[-1] for r in runs]), smooth=last.smooth,
                        p_real_filt=np.array([r.p_real_filt[-1] for r in runs]), p_real=last.p_real,
                        now_filt=np.array([r.now_filt[-1] for r in runs]), path=last.path, path_dir=last.path_dir,
                        path_p=last.path_p)


def _localise(tr, meas, use, t_stop, dist, v, p_false, full: bool = True,
              span_cache: dict | None = None, loge_cache: list | None = None, valid_upto: int = -1) -> Localisation:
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
            w = _span_logw(tr, dist, v, meas, use, t_stop[k], t_stop[j], dist[t_stop[j]] - dist[t_stop[k]], j - k - 1, p_false, pre=pre)
            logw[k, j] = w
            if span_cache is not None:
                span_cache[k, j] = w
    # heading at the stop says which station, not whether it was one: mean 1 over the states
    loge = []
    for j in range(J):
        if loge_cache is not None and j < len(loge_cache):
            loge.append(loge_cache[j])
        else:
            e = _stop_loglik(tr, meas, use, int(t_stop[j]))
            le = e - _lse(e, axis=None) + np.log(e.size)
            loge.append(le)
            if loge_cache is not None:
                loge_cache.append(le)
    line_m = tr.length_m
    # a false stop with no real stop after it (before the first, after the last):
    # anywhere on an average leg; times how many
    l_open = lambda m: _times_log(m, p_false * (n - 1) / line_m)
    l_real = np.log1p(-p_false)
    # forward: la[j] = log p(stops up to j, j real, state at j)
    la = np.zeros((J, n, 2))
    for j in range(J):
        terms = [np.full((n, 2), l_open(j) + l_real - np.log(2 * n))]  # the first real stop
        terms += [_forward(la[k], logw[k, j], south) for k in range(j) if (k, j) in logw]
        la[j] = _lse(np.stack(terms), axis=0) + loge[j]
    lreal = np.array([_lse(la[j], axis=None) for j in range(J)])

    def norm(x):
        x = np.exp(x - _lse(x, axis=None))
        return x / x.sum()

    if not full:
        j = J - 1
        lfalse = _lse(np.r_[l_open(j + 1), lreal[:j] + l_open(j - np.arange(j))], axis=0)
        pr_last = 1 / (1 + np.exp(lfalse - lreal[j])) if np.isfinite(lreal[j]) else 0.0
        terms = np.stack([la[k] + l_open(j - k) for k in range(j + 1)])
        lall = np.logaddexp(_lse(terms, axis=None), l_open(j + 1))
        now_last = np.exp(_lse(terms, axis=0) - lall)
        return Localisation(t_stop=t_stop, leg_m=leg_m, filt=norm(la[j])[None], smooth=None,
                            p_real_filt=np.array([pr_last]), p_real=None, now_filt=now_last[None])

    # backward: lb[k] = log p(stops after k | k real, state at k)
    lb = np.zeros((J, n, 2))
    for k in range(J - 1, -1, -1):
        terms = [np.full((n, 2), l_open(J - 1 - k))]  # the last real stop
        terms += [_backward(loge[j] + lb[j], logw[k, j], south) for j in range(k + 1, J) if (k, j) in logw]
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
        lnone = l_open(j + 1)
        lall = np.logaddexp(_lse(terms, axis=None), lnone)
        now_filt[j] = np.exp(_lse(terms, axis=0) - lall)
    post = la + lb
    p_real = np.array([np.exp(_lse(post[j], axis=None) - lz) for j in range(J)])
    filt = np.array([norm(la[j]) for j in range(J)]).reshape(J, n, 2)
    smooth = np.array([norm(post[j]) for j in range(J)]).reshape(J, n, 2)
    path, path_dir, l_path = _viterbi(J, n, logw, loge, l_open, l_real)
    # the path's joint probability with the stops, over that of every explanation (lz, and
    # the one where none of the stops is real, which the path may also be)
    path_p = float(np.exp(l_path - np.logaddexp(lz, l_open(J))))
    return Localisation(t_stop=t_stop, leg_m=leg_m, filt=filt, smooth=smooth,
                        p_real_filt=p_real_filt, p_real=np.minimum(p_real, 1.0), now_filt=now_filt,
                        path=path, path_dir=path_dir, path_p=min(path_p, 1.0))


def _viterbi(J, n, logw, loge, l_open, l_real):
    """The forward pass of _localise with max for sum, and back again: ([J] station of each
    stop in the most likely explanation or -1 where it calls it false, its direction, and
    the log of its joint probability with the stops)."""
    path = np.full(J, -1)
    if J == 0:
        return path, -1, 0.0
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
        m[j] = best + loge[j]
    # the last real stop is j, the stops after it false; or none real at all
    ends = np.array([np.max(m[j]) + l_open(J - 1 - j) for j in range(J)])
    j = int(np.argmax(ends))
    if not ends[j] > l_open(J):
        return path, -1, float(l_open(J))
    l_path = float(ends[j])
    b, d = (int(x) for x in np.unravel_index(np.argmax(m[j]), m[j].shape))
    while j >= 0:
        path[j] = b
        j, b = (int(x) for x in back[j, b, d])
    return path, d, l_path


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
