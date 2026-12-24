"""The train's along-track acceleration out of the phone's horizontal acceleration
(features/motion.py horizontal()), whatever the phone is doing.

Each second the phone reads, in the gyro frame's horizontal plane,

    h = -u x (the train's acceleration) + b + noise

  u      which way the train is heading in that plane: a unit vector that turns only as
         the track does and as the gyro frame drifts (minutes)
  b      the zero: gravity leaking sideways through the frame's tilt error (and the track's
         grade). It wanders slowly while the phone is still and steps when it is turned
         over, when the gyro's errors add up quickest
  noise  the hand: its own accelerations, small in a still hand, large when walking

Neither u nor b is known beforehand, and both are found from what the model believes the
speed did (model/infer.py: a first pass without the acceleration, then alternately these
and the model):

  u      regress h on the believed speed change, over a window of AXIS_S around each moment
  b      what is left of h after the believed speed change along u, smoothed as a random
         walk seen in noise (a Kalman smoother, per axis), mostly from the seconds the
         phone is still

What the model then gets, per second: (h - b) along -u, a reading of the speed change in
m/s^2, and how far to trust it (`sd`: the noise above, from how much the phone is turning).
A phone lying still is the same thing with little noise: nothing here asks what the phone
is doing.

The speeds are the model's per second (frame t = its middle), so the change from frame t to
t + 1 is centred on the second boundary: h is averaged over the two frames to match.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from common.dsp import quat_conj, quat_mul, quat_rotate

G = 9.80665

# sd (m/s^2) of a second's reading about the train's acceleration: ACCEL_SD with the phone
# still, growing with how fast it is turning (rad/s rms over the second, features/frames.py
# gyro_rms): a hand that turns the phone also shoves it. Against speed labels the residual
# is 0.01-0.03 lying still or in a still hand and 0.1-0.2 while walking (turning at 1-3
# rad/s); set a little wider, since the zero and the axis are themselves estimates. A rider
# walking down the car while the train brakes still reads the braking to 0.1 m/s^2 over 5 s:
# with three times this, such a stretch lost to a steady tone the model took for the motor's.
ACCEL_SD = 0.05
ACCEL_SD_PER_RAD_S = 0.15
# The zero's random walk, m/s^2 per sqrt(s): while still, and per radian the phone turned
# by in the second (turned(): the net change of attitude. A gyro scale error of a few per
# cent makes a quarter turn into about 0.1 m/s^2 of gravity leaking sideways; shaking to
# and fro cancels, so it is the net turn that counts, not the rate).
ZERO_WALK = 0.005
ZERO_WALK_PER_RAD = 0.05
# What a second's leftover says about the zero: the reading's own noise, more for a phone
# being turned than the model itself allows it (ZERO_SD_PER_RAD_S against
# ACCEL_SD_PER_RAD_S), plus how wrong the believed speed change of one second may be
# (ZERO_DV_SD). While the phone is handled the first pass is at its least reliable (the
# tone is under rustle and speech), and a zero fitted there takes the train's braking for
# tilt: the zero is then carried over from the still seconds on either side instead.
ZERO_SD_PER_RAD_S = 1.0
ZERO_DV_SD = 0.15
ZERO_DV_SD_INIT = 0.25  # wider on the first pass, when dv has no accelerometer input yet
AXIS_S = 300.0  # sd of the Gaussian window the direction is fitted over
AXIS_STEP_S = 30  # ... at centres this far apart, interpolated between
# A believed speed change beyond this (m/s^2) is no train's: the belief jumping (before the
# first door chime it follows platform noise, and the chime resets it from any speed). Such
# seconds are left out of both fits; a few of them, tens of m/s each, otherwise outweigh
# minutes of real speed changes and flatten the direction's fit around them.
MAX_DV = 1.5
MIN_GAIN = 0.3  # where h follows the believed speed changes by less than this (1 = fully), it isn't used


@dataclass
class Along:
    a: np.ndarray  # [T] the reading for the step from frame t to t + 1: speed change, m/s^2
    sd: np.ndarray  # [T] its sd
    used: np.ndarray  # [T] bool: whether the model may use it
    u: np.ndarray  # [T, 2] the train's heading on horizontal()'s basis (unit vectors)
    zero: np.ndarray  # [T, 2] b
    gain: np.ndarray  # [T] how much of the believed speed change h showed along u (1 = all)


def steps(h: np.ndarray, turning: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """h and the phone's turning rate, per step t -> t + 1: [T, 2] h averaged over the two
    frames, [T] the larger of their turning rates."""
    return np.r_[(h[:-1] + h[1:]) / 2, h[-1:]], np.maximum(turning, np.r_[turning[1:], turning[-1:]])


def smooth_walk(y: np.ndarray, r: np.ndarray, q: np.ndarray) -> np.ndarray:
    """[T] a random walk b (steps of variance q[t]) given y[t] = b[t] + noise of variance
    r[t]: its posterior mean given all of y (Kalman filter, then Rauch-Tung-Striebel)."""
    T = len(y)
    m, p, m_pred, p_pred = np.zeros(T), np.zeros(T), np.zeros(T), np.zeros(T)
    mean, var = 0.0, 1.0
    for t in range(T):
        m_pred[t], p_pred[t] = mean, var
        k = var / (var + r[t])
        mean, var = mean + k * (y[t] - mean), (1 - k) * var
        m[t], p[t] = mean, var
        var += q[t]
    for t in range(T - 2, -1, -1):
        m[t] += p[t] / p_pred[t + 1] * (m[t + 1] - m_pred[t + 1])
    return m


def axis(h: np.ndarray, dv: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """[T, 2] the slope of h on the speed change dv (and a constant), fitted with weights
    1 / sd^2 (0 beyond MAX_DV) in a Gaussian window of AXIS_S around each moment: its
    direction is -u, its length how much of dv shows in h."""
    T = len(dv)
    t = np.arange(T)
    centres = np.arange(0, T + AXIS_STEP_S, AXIS_STEP_S)
    X = np.c_[dv, np.ones(T)]
    slopes = np.zeros((len(centres), 2))
    w0 = (np.abs(dv) <= MAX_DV) / sd**2
    for i, c in enumerate(centres):
        w = np.exp(-0.5 * ((t - c) / AXIS_S) ** 2) * w0
        slopes[i] = np.linalg.solve((X * w[:, None]).T @ X + 1e-9 * np.eye(2), (X * w[:, None]).T @ h)[0]
    return np.stack([np.interp(t, centres, slopes[:, k]) for k in range(2)], axis=1)


def turned(frame_q: np.ndarray) -> np.ndarray:
    """[T] the angle (rad) the phone turned by between the middles of frames t and t + 1:
    the net change of its attitude (features/frames.py frame_q), not how much it shook."""
    q = frame_q.astype(float)
    return np.r_[2 * np.arccos(np.abs((q[:-1] * q[1:]).sum(axis=1)).clip(0, 1)), 0.0]


def _rot2(v: np.ndarray, ang: np.ndarray) -> np.ndarray:
    """Rotate [T, 2] vectors `v` by angles `ang` (rad) in the (e1, e2) plane."""
    c, s = np.cos(ang), np.sin(ang)
    return np.stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1]], axis=1)


def resting_turn(frame_q: np.ndarray, e1: np.ndarray, e2: np.ndarray, resting: np.ndarray) -> np.ndarray:
    """[T] signed vertical yaw turn (rad) over each step t -> t + 1 while the phone rests
    on the train, on the horizontal basis (e1, e2); 0 outside resting pairs or above
    CROSS_MAX_TURN."""
    T = len(resting)
    out = np.zeros(T)
    if T < 2:
        return out
    fq = frame_q[:T].astype(float)
    dq = quat_mul(fq[1:], quat_conj(fq[:-1]))
    e1_s, e2_s = e1[:T - 1], e2[:T - 1]
    e1_then = quat_rotate(dq, e1_s)
    tu = np.arctan2((e1_then * e2_s).sum(axis=1), (e1_then * e1_s).sum(axis=1))
    ok = resting[:-1] & resting[1:] & (np.abs(tu) < CROSS_MAX_TURN)
    out[:-1] = np.where(ok, tu, 0.0)
    return out


def estimate(h: np.ndarray, turning: np.ndarray, turn: np.ndarray, dv: np.ndarray,
             zero: np.ndarray | None = None, turn_u: np.ndarray | None = None,
             v: np.ndarray | None = None) -> Along:
    """One round: the direction and the zero from the speed changes `dv` ([T], frame t to
    t + 1, m/s^2) the model believes for now, and with them the reading. h, turning: from
    steps(); turn: from turned(). zero: the last round's, if any (taken out before fitting
    the direction). turn_u: optional [T] resting-phone curve yaw per step (resting_turn());
    un-rotated before fitting the slowly varying axis so sharp curves don't smear across
    AXIS_S, and with speed `v` used to remove lateral centripetal acceleration from `rest`."""
    sd = np.hypot(ACCEL_SD, ACCEL_SD_PER_RAD_S * turning)
    h_in = h if zero is None else h - zero
    if turn_u is not None:
        theta = np.r_[0.0, np.cumsum(turn_u[:-1])]
        slope = _rot2(axis(_rot2(h_in, -theta), dv, sd), theta)
    else:
        slope = axis(h_in, dv, sd)
    gain = np.linalg.norm(slope, axis=1)
    u = -slope / np.maximum(gain, 1e-9)[:, None]
    z_dv = ZERO_DV_SD_INIT if zero is None else ZERO_DV_SD
    r = ACCEL_SD**2 + (ZERO_SD_PER_RAD_S * turning) ** 2 + z_dv**2
    q = ZERO_WALK**2 + (ZERO_WALK_PER_RAD * turn) ** 2
    r = np.where(np.abs(dv) <= MAX_DV, r, 1e6)  # as good as missing
    c_vec = ((CROSS_GAIN * v * turn_u)[:, None] * np.c_[u[:, 1], -u[:, 0]]
             if (turn_u is not None and v is not None) else 0.0)
    rest = h - c_vec + u * dv[:, None]
    zero = np.stack([smooth_walk(rest[:, k], r, q) for k in range(2)], axis=1)
    used = gain >= MIN_GAIN
    used[-1] = False  # no step out of the last frame
    return Along(a=-((h - zero) * u).sum(axis=1), sd=sd, used=used, u=u, zero=zero, gain=gain)


# ---- the same without looking ahead: what a phone can know of u and b at each second ----
#
# estimate() fits u and b to the whole recording. Live keeps a belief about them that each
# second's reading updates, for the model's online filter (model/infer.py):
#
#   u   one of DIRS directions, each with a probability. The train's acceleration shows at
#       full size (estimate() finds a gain of 0.98-1.0 on every ride), so the only unknown
#       is the angle; and a train pulling away from a stand can only speed up, so the first
#       second of the first departure settles it, sign included
#   b   a Gaussian (Kalman filter), walking and stepping as above. Kept by tilting the
#       vertical: the readings are taken across the vertical as believed so far, and what
#       the filter learns of b turns that vertical, so nothing here averages over minutes
#
# Each second the model's filter says how likely each speed change is from everything else
# (`w`); Live returns how likely the reading is under each (the factor for the model's
# step, with u and b summed out), and takes up what the reading says about u and b given
# those speed changes, each weighed by how likely it now is.
DIRS = 24
AXIS_WALK = 0.01  # rad per sqrt(s): how fast u may turn (curves use dq while resting)
# What is believed of u is given up (spread over every direction again) by the share of a
# step that the model's belief jumped in (it had been following something that wasn't the
# train, and so had u), and by AXIS_RESET of the share of a reading that fits no speed
# change (as when u was learnt from a platform's noise before boarding: pulling away then
# reads as braking from a stand, which nothing allows). Never otherwise: left free to, the
# belief flips end for end on a slow stretch where nothing else says which way the speed
# is changing, and reads the next departure as braking.
AXIS_RESET = 0.02
# ... except end for end, a little every moving second: which end of the axis is forward is
# the one thing a few wrong seconds can get wrong for good, and the next departure from a
# stand (where the speed can only rise) puts it right if it is still in doubt. Small enough
# that long slow cruises don't decay r below KNOWN, and frozen while standing still.
SIGN_FORGET = 0.0002
ZERO_START_SD = 2.0  # m/s^2: how far off the first second's vertical may be
KNOWN = 0.9  # u counts as known where the belief's resultant length is above this
# Open-door zero recovery. If |y| drifts past ~0.4 m/s^2 (e.g. startup gyro bias error or
# sustained drift on a held phone), the outlier density beats the tight stopped density
# (`logs`), freezing `up` permanently. When standing with doors open (`w_still > 0.5`) and
# not being handled (`turning < ZERO_RECOVER_MAX_TURNING`), persisting as an outlier (or
# inverted hemisphere) for ZERO_RECOVER_S consecutive seconds inflates P to ZERO_START_SD^2
# so the next step re-anchors `up`, forgets `u` if the tilt error exceeded
# ZERO_RECOVER_FORGET_Y, and raises an adaptive drift walk (capped at ZERO_WALK_MAX, halving
# after each clean leg) so a genuinely drifting gyro frame stays honest on the next leg.
ZERO_RECOVER_S = 3
ZERO_RECOVER_MAX_TURNING = 0.25  # rad/s (~10**phone_state.HELD_MAX): resting or calmly held, not handled
ZERO_RECOVER_FORGET_Y = 1.0  # m/s^2: above this, heading belief may have gone stale while vertical was lost
ZERO_RECOVER_MIN_LEG_S = 30  # s: floor on elapsed leg time when estimating empirical drift walk
ZERO_WALK_MAX = 0.08  # m/s^2 per sqrt(s): cap on adaptive extra zero-walk rate
# Curves. With a resting phone, the gyro gives the track's yaw rate directly: u is kept
# fixed in the phone's own axes (turned as the phone's attitude in the frame turns), and
# each candidate direction k subtracts its own sideways acceleration CROSS_GAIN * v * w
# (with cross-track variance (CROSS_REL_SD * v * w)^2 for track cant and speed uncertainty).
# Modelling this per direction works even before u is KNOWN (r <= 0.9) and turns curves into
# a direction cue instead of fake along-track acceleration. When not resting, u follows
# curves through AXIS_WALK; sideways acceleration / speed is still reported as a yaw
# rate for the station layer above CROSS_MIN_V.
CROSS_GAIN = 0.85  # share of v x w felt laterally (track superelevation/cant cancels ~15%)
CROSS_REL_SD = 0.25  # relative cross-track uncertainty of v x w (cant variation + speed error)
CROSS_MIN_V = 10.0  # m/s
CROSS_MAX_TURN = 0.10  # rad/s: sharp approach curves reach ~0.07 rad/s; handling is much faster


@dataclass
class LiveTrace:
    factor: np.ndarray  # [T, D] the factor of step t -> t + 1 for each distinct speed change
    u: np.ndarray  # [T, 2] the direction believed after step t, on Live's horizontal basis
    known: np.ndarray  # [T] bool
    y: np.ndarray  # [T, 2] the reading of step t on that basis, m/s^2 (about the zero believed)
    u_frame: np.ndarray = None  # [T, 3] unit heading vector in the live gyro frame (nan when not known)


def _cross3(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


def _quat_rot1(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    qx, qy, qz, qw = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return np.array([vx + qw * tx + (qy * tz - qz * ty),
                     vy + qw * ty + (qz * tx - qx * tz),
                     vz + qw * tz + (qx * ty - qy * tx)])


def _log_gauss2(P: np.ndarray, var: float, y_k: np.ndarray, n: np.ndarray, dv: np.ndarray,
                dv2: np.ndarray, var_cross: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-direction 2-D Gaussian log density N(y_k - dv * n_k; 0, P + var I + var_cross across_k across_k^T)
    up to -log(2 pi), with optional cross-track variance `var_cross` along across_k = [-n1, n0]
    (for track cant and speed uncertainty on curves).
    Returns ([DIRS, len(dv)] log density, inv_k [DIRS, 2, 2], ny [DIRS], nn [DIRS])."""
    n0, n1 = n[:, 0], n[:, 1]
    a = float(P[0, 0] + var) + var_cross * (n1 * n1)
    b = float(P[0, 1]) - var_cross * (n0 * n1)
    c = float(P[1, 1] + var) + var_cross * (n0 * n0)
    det = a * c - b * b
    inv_det = 1.0 / det
    i00, i01, i11 = c * inv_det, -b * inv_det, a * inv_det
    y0, y1 = y_k[:, 0], y_k[:, 1]
    iy0 = i00 * y0 + i01 * y1
    iy1 = i01 * y0 + i11 * y1
    yiy = y0 * iy0 + y1 * iy1
    ny = n0 * iy0 + n1 * iy1
    nn = i00 * n0 * n0 + 2.0 * i01 * n0 * n1 + i11 * n1 * n1
    quad = yiy[:, None] - 2.0 * ny[:, None] * dv[None, :] + nn[:, None] * dv2[None, :]
    inv_k = np.empty((len(n), 2, 2))
    inv_k[:, 0, 0] = i00
    inv_k[:, 0, 1] = i01
    inv_k[:, 1, 0] = i01
    inv_k[:, 1, 1] = i11
    return -0.5 * quad - 0.5 * np.log(det)[:, None], inv_k, ny, nn


def _log_gauss2_zero(P: np.ndarray, var: float, y: np.ndarray) -> tuple[float, np.ndarray]:
    """(log N(y; 0, P + var I) up to -log(2 pi), inv(P + var I))."""
    a, b, c = float(P[0, 0] + var), float(P[0, 1]), float(P[1, 1] + var)
    det = a * c - b * b
    inv_det = 1.0 / det
    i00, i01, i11 = c * inv_det, -b * inv_det, a * inv_det
    y0, y1 = float(y[0]), float(y[1])
    yiy = y0 * (i00 * y0 + i01 * y1) + y1 * (i01 * y0 + i11 * y1)
    return -0.5 * yiy - 0.5 * math.log(det), np.array([[i00, i01], [i01, i11]])


class Live:
    def __init__(self, dv: np.ndarray, first: np.ndarray, outlier: tuple[float, float]):
        """dv [D]: the distinct speed changes of a step, m/s^2. first: the first second's
        reading (g, live gyro frame). outlier: (share, sd) of readings that say nothing."""
        self.dv = np.asarray(dv, float)
        self.dv2 = self.dv * self.dv
        self.jump = np.abs(self.dv) > MAX_DV
        self.real_idx = np.flatnonzero(~self.jump)
        self.dv_real = self.dv[self.real_idx]
        self.dv2_real = self.dv2[self.real_idx]
        self.eps, self.sd_out = outlier
        self._idx = np.arange(DIRS)
        self._r1 = (self._idx - 1) % DIRS
        self._rm1 = (self._idx + 1) % DIRS
        self._rflip = (self._idx + DIRS // 2) % DIRS
        self._ang_base = 2 * np.pi * self._idx / DIRS
        bin_rad = 2 * np.pi / DIRS
        self._mix = AXIS_WALK**2 / (2 * bin_rad**2)
        self.turned = 0.0  # how far the directions have been turned with the track, rad
        self._directions()
        self.p = np.full(DIRS, 1.0 / DIRS)
        self.up = first / math.sqrt(float(first @ first))
        self.e1 = np.zeros(3)
        self.e2 = np.zeros(3)
        self._set_basis(self.up)
        self.P = ZERO_START_SD**2 * np.eye(2)
        self._still_out = 0
        self._since_still = 0
        self._walk_extra = 0.0

    def _set_basis(self, up: np.ndarray, ref: np.ndarray | None = None) -> None:
        """Set `up` (unit) and orthonormal horizontal basis `(e1, e2)`, parallel-transporting
        `ref` when provided and not nearly collinear with `up`."""
        self.up = up
        e = None
        if ref is not None:
            cand = ref - float(ref @ up) * up
            cn = math.sqrt(float(cand @ cand))
            if cn >= 0.1:
                e = cand / cn
        if e is None:
            cand = _cross3(up, np.array([1.0, 0.0, 0.0]))
            cn = math.sqrt(float(cand @ cand))
            if cn < 0.1:
                cand = _cross3(up, np.array([0.0, 1.0, 0.0]))
                cn = math.sqrt(float(cand @ cand))
            e = cand / cn
        self.e1 = e
        self.e2 = _cross3(up, e)

    @property
    def u(self) -> tuple[np.ndarray, bool]:
        m = self.p @ self.n
        r = math.hypot(float(m[0]), float(m[1]))
        return -m / max(r, 1e-9), r > KNOWN

    @property
    def u_frame(self) -> np.ndarray:
        """[3] believed unit heading vector in the live gyro frame, or nan if not known."""
        u2, known = self.u
        if not known:
            return np.full(3, np.nan)
        return u2[0] * self.e1 + u2[1] * self.e2

    def _directions(self) -> None:
        ang = self._ang_base + self.turned
        self.n = np.c_[np.cos(ang), np.sin(ang)]  # the reading's direction for a train speeding up: -u

    def copy(self) -> Live:
        """Cheap snapshot sharing immutable grid arrays while copying mutable filter state."""
        c = object.__new__(Live)
        c.dv, c.dv2, c.jump = self.dv, self.dv2, self.jump
        c.real_idx, c.dv_real, c.dv2_real = self.real_idx, self.dv_real, self.dv2_real
        c.eps, c.sd_out = self.eps, self.sd_out
        c._idx, c._r1, c._rm1, c._rflip = self._idx, self._r1, self._rm1, self._rflip
        c._ang_base, c._mix = self._ang_base, self._mix
        c.turned = self.turned
        c.n = self.n.copy()
        c.p = self.p.copy()
        c.up = self.up.copy()
        c.e1 = self.e1.copy()
        c.e2 = self.e2.copy()
        c.P = self.P.copy()
        c._still_out = self._still_out
        c._since_still = self._since_still
        c._walk_extra = self._walk_extra
        if hasattr(self, "y"):
            c.y = self.y.copy()
        return c

    def forget(self, share: float) -> None:
        """Give up this share of what is believed of u."""
        share = min(max(share, 0.0), 1.0)
        self.p = (1 - share) * self.p + share / DIRS

    def step(self, acc: np.ndarray, turning: float, turn: float, v: float, w: np.ndarray, w_still: float, w_none: float = 0.0,
             dq: np.ndarray | None = None, all_dv: bool = True) -> np.ndarray:
        """One step of the model, t -> t + 1. acc [3]: the reading (g), averaged over the two
        frames; turning, turn: as in estimate(); v: the speed believed at t, m/s; w [D]: how
        likely each speed change of a moving train is from everything but this reading;
        w_still: how likely that the train stands through the step with its doors open;
        w_none: that nothing is known of the speed change (same scale, any; standing with
        the doors shut belongs here). dq [4]: with the phone resting, how its attitude in the
        frame turned over the step (the rotation taking its axes at t to those at t + 1,
        in the frame's axes); None otherwise. all_dv: False when jump entries (|dv| > MAX_DV)
        have zero transition weight this step (no re-anchor).
        Returns the reading's likelihood under each speed change [D] (any scale)."""
        e2 = self.e2
        y = np.array([G * float(acc @ self.e1), G * float(acc @ e2)])
        self.y = y.copy()
        # the curve: with a resting phone, turn u with the phone's attitude in the frame and
        # subtract each candidate direction's sideways acceleration CROSS_GAIN * v * turn_u
        turn_u = 0.0
        if dq is not None:
            e1_then = _quat_rot1(dq, self.e1)
            tu = math.atan2(float(e1_then @ e2), float(e1_then @ self.e1))
            if abs(tu) < CROSS_MAX_TURN:
                turn_u = tu

        if turn_u:
            c_lat = CROSS_GAIN * v * turn_u
            var_cross = (CROSS_REL_SD * v * turn_u) ** 2
            y_k = y[None, :] - c_lat * np.c_[-self.n[:, 1], self.n[:, 0]]
        else:
            var_cross = 0.0
            y_k = np.broadcast_to(y, (DIRS, 2))

        dv_use, dv2_use = (self.dv, self.dv2) if all_dv else (self.dv_real, self.dv2_real)
        var_l = ACCEL_SD**2 + (ACCEL_SD_PER_RAD_S * turning) ** 2
        logl, _, _, _ = _log_gauss2(self.P, var_l, y_k, self.n, dv_use, dv2_use, var_cross)
        logo, _ = _log_gauss2_zero(self.P, self.sd_out**2, y)
        top = max(float(logl.max()), logo)
        L, Lo = np.exp(logl - top), math.exp(logo - top)
        f_use = (1 - self.eps) * (self.p @ L) + self.eps * Lo
        if all_dv:
            factor = f_use
        else:
            factor = np.full(len(self.dv), self.eps * Lo)
            factor[self.real_idx] = f_use

        # for u and b the reading is taken as looser than that (ZERO_DV_SD, ZERO_SD_PER_RAD_S:
        # the model's speed changes of one second are themselves rough). Otherwise the few
        # hundredths of a m/s^2 of a cruise steer u about, and the braking that follows reads
        # as across the track
        var_c = ACCEL_SD**2 + (ZERO_SD_PER_RAD_S * turning) ** 2 + ZERO_DV_SD**2
        logc, inv_k, ny, nn = _log_gauss2(self.P, var_c, y_k, self.n, dv_use, dv2_use, var_cross)
        # ... except for a train that stands with its doors open: no speed change, exactly,
        # whichever way it faces, so the reading is the zero. This is what pins the zero at
        # every stop. Not so with the doors shut, before they open or after they close: the
        # model holds that belief on little (nothing else tells standing from the first
        # seconds of pulling away), and a zero that followed the reading through it would
        # take the departure for tilt, after which the reading says "standing" for good
        logs, inv_s = _log_gauss2_zero(self.P, ACCEL_SD**2 + (ZERO_SD_PER_RAD_S * turning) ** 2, y)
        # top shifts logc, logo, logs relative to w_none: if |y| is huge enough that a jump dv
        # would beat dv_real, include the full dv grid in top so w_none keeps the exact same scale
        logc_max = float(logc.max())
        if not all_dv and float(np.max(np.abs(ny / nn))) > MAX_DV:
            logc_full, _, _, _ = _log_gauss2(self.P, var_c, y_k, self.n, self.dv, self.dv2, var_cross)
            logc_max = float(logc_full.max())
        top = max(logc_max, logo, logs)
        w_use = w if all_dv else w[self.real_idx]
        joint = (1 - self.eps) * self.p[:, None] * w_use[None, :] * np.exp(logc - top)
        still = (1 - self.eps) * w_still * math.exp(logs - top)
        w_tot = float(w.sum()) + w_still
        out = self.eps * math.exp(logo - top) * w_tot
        Z = float(joint.sum()) + still + out + w_none  # (nothing known: fits as well as the best)
        still_p = 0.0
        out_p = 0.0
        if math.isfinite(Z) and Z > 0:
            inv_Z = 1.0 / Z
            joint *= inv_Z
            still *= inv_Z
            out *= inv_Z
            still_p = still
            out_p = out
            real = joint[:, self.real_idx] if all_dv else joint  # a speed change no train makes says nothing of u or b
            w0 = real.sum(axis=1)
            r_sum = float(w0.sum())
            rest = 1.0 - r_sum
            self.p = w0 + self.p * rest
            self.p /= float(self.p.sum())
            self.forget(AXIS_RESET * out)
            # the zero: each (direction, speed change)'s Kalman update, weighed, as one Gaussian
            # shift_{k,d} = K_k (y_k - dv_d n_k), so E[shift] and E[shift shift^T] reduce to 2x2 ops
            Ks = self.P @ inv_s
            ks_y = Ks @ y
            w1 = real @ self.dv_real
            w2 = real @ self.dv2_real
            K_k = np.einsum("ij,kjl->kil", self.P, inv_k)
            res1 = w0[:, None] * y_k - w1[:, None] * self.n
            mean = np.einsum("kij,kj->i", K_k, res1) + still * ks_y
            yy = w0[:, None, None] * (y_k[:, :, None] * y_k[:, None, :])
            yn = w1[:, None, None] * (y_k[:, :, None] * self.n[:, None, :] + self.n[:, :, None] * y_k[:, None, :])
            nn_t = w2[:, None, None] * (self.n[:, :, None] * self.n[:, None, :])
            second = np.einsum("kij,kjl,kml->im", K_k, yy - yn + nn_t, K_k) + still * np.outer(ks_y, ks_y)
            kp_avg = np.einsum("k,kij,jl->il", w0, K_k, self.P)
            self.P = self.P - kp_avg - still * (Ks @ self.P) + second - np.outer(mean, mean)
            self.P = (self.P + self.P.T) * 0.5
            # ... kept by tilting the vertical, and carrying the basis along
            up = self.up + (float(mean[0]) * self.e1 + float(mean[1]) * e2) / G
            self.up = up / math.sqrt(float(up @ up))
            e1 = self.e1 - float(self.e1 @ self.up) * self.up
            self.e1 = e1 / math.sqrt(float(e1 @ e1))
            self.e2 = _cross3(self.up, self.e1)
        upside = float(acc @ self.up) < 0.0
        if w_still > 0.5 and turning < ZERO_RECOVER_MAX_TURNING and (out_p > still_p or upside):
            self._still_out += 1
            if self._still_out >= ZERO_RECOVER_S:
                y_mag = math.hypot(float(y[0]), float(y[1]))
                if upside:
                    anorm = math.sqrt(float(acc @ acc))
                    if anorm > 0.1:
                        self._set_basis(acc / anorm, ref=self.e1)
                    y_mag = G
                self.P = np.diag([max(float(self.P[0, 0]), ZERO_START_SD**2),
                                  max(float(self.P[1, 1]), ZERO_START_SD**2)])
                obs_walk = min(y_mag / math.sqrt(max(self._since_still, ZERO_RECOVER_MIN_LEG_S)), ZERO_WALK_MAX)
                self._walk_extra = max(self._walk_extra, obs_walk)
                if y_mag > ZERO_RECOVER_FORGET_Y:
                    self.forget(1.0)
                self._still_out = 0
                self._since_still = 0
        else:
            self._still_out = 0
            if still_p > 0.5:
                if self._since_still > ZERO_RECOVER_MIN_LEG_S:
                    self._walk_extra *= 0.5
                self._since_still = 0
            else:
                self._since_still += 1
        walk = (ZERO_WALK + self._walk_extra) ** 2 + (ZERO_WALK_PER_RAD * turn) ** 2
        self.P[0, 0] += walk
        self.P[1, 1] += walk
        move_scale = 1.0 - still_p
        mix = self._mix * move_scale
        sf = SIGN_FORGET * move_scale
        self.p = (1 - 2 * mix) * self.p + mix * (self.p[self._r1] + self.p[self._rm1])
        self.p = (1 - sf) * self.p + sf * self.p[self._rflip]
        if turn_u:
            self.turned += turn_u
            self._directions()
        return factor
