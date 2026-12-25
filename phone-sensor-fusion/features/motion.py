"""Stage 3: what the IMU says about the train's motion.

In any phone state, `horizontal()`: the horizontal acceleration in the gyro frame
(features/frames.py), two numbers per second. The train's acceleration is in it, along one
direction that turns only as the track does; which direction, and the zero, are for the
model to find (model/along.py).

And once we know the phone is resting, `extract()`: per stretch of resting phone
(p_rest > 0.5 for at least MIN_STRETCH_S):

  up        the vertical = minus the stretch's mean accelerometer reading
  a_long    horizontal acceleration along its principal axis over the stretch, m/s^2.
            A train accelerates along the track far more than across it, so this is the
            along-track acceleration, up to (a) an unknown sign (which way the phone
            points) and (b) a small offset (track grade, and the stretch's true mean
            acceleration). The model estimates both per stretch (model/infer.py).
  yaw_rate  rotation rate about `up`, rad/s, minus its median over the stretch (gyro
            bias; most track is straight). Positive = turning left. Equals speed x track
            curvature, whichever way the phone lies.
  stretch   index of the stretch each frame belongs to (-1 = none)

Outside such stretches a_long and yaw_rate are nan. The model takes the yaw rate from here
(a hand's turning swamps the track's) and the acceleration from `horizontal()`; `a_long` is
what it used before, kept for the scripts in exploration/ that compare against it.

Not causal: `up` and the principal axis use the whole stretch, and `horizontal()` takes
the vertical from BASE_S of readings centred on each second. The model's smoothed estimates
use these; its filter keeps its own vertical as it goes (model/along.py Live).
"""

import numpy as np

from scipy.ndimage import uniform_filter1d

from common.dsp import quat_conj, quat_mul, quat_rotate
from maps.track import DECLINATION_DEG

G = 9.80665
MIN_STRETCH_S = 30
MIN_YAW_STRETCH_S = 5
EDGE_S = 2  # drop the first/last seconds of a stretch (being put down / picked up)
# horizontal(): the vertical at each second is the mean reading over this long around it.
# Long, so that the train's own acceleration (which averages out over a few legs) isn't
# taken for gravity, as iOS's fusion takes most of it (exploration/README.md, 11); the gyro
# frame drifts too little over it to matter, and what it does drift goes into the zero that
# model/along.py follows.
BASE_S = 600


def horizontal(f: dict) -> dict:
    """The horizontal acceleration through the recording, in the gyro frame:

      h       [T, 2] m/s^2: the reading minus its mean over BASE_S around it, across the
              vertical, on the basis below. iOS's sign: a train speeding up reads *against*
              its direction of travel
      e1, e2  [T, 3] that basis, unit vectors in the frame's axes. It is carried along as
              the vertical drifts (each second's e1 is the last one's, made horizontal
              again), so a direction given as (x, y) on it means the same from one second
              to the next
    """
    acc = f["acc_frame"].astype(float)
    base = uniform_filter1d(acc, BASE_S, axis=0, mode="nearest")
    up = base / np.linalg.norm(base, axis=1, keepdims=True)
    e1 = np.zeros_like(up)
    e = np.cross(up[0], [1.0, 0.0, 0.0])
    if np.linalg.norm(e) < 0.1:
        e = np.cross(up[0], [0.0, 1.0, 0.0])
    for t in range(len(up)):
        e = e - (e @ up[t]) * up[t]
        e /= np.linalg.norm(e)
        e1[t] = e
    e2 = np.cross(up, e1)
    d = (acc - base) * G
    return {"h": np.stack([(d * e1).sum(axis=1), (d * e2).sum(axis=1)], axis=1), "e1": e1, "e2": e2}


def compass_frame(att_q: np.ndarray, frame_q: np.ndarray, u_frame: np.ndarray) -> np.ndarray:
    """[T] compass heading, degrees true, of 3-D unit directions `u_frame` [T, 3] given in
    a gyro frame's axes: through phone axes (`frame_q`) into iOS's world axes (`att_q`: x
    magnetic north, y west). Needs iOS's attitude in the recording."""
    world = quat_rotate(att_q.astype(float), quat_rotate(quat_conj(frame_q.astype(float)), u_frame))
    out = (np.degrees(np.arctan2(-world[:, 1], world[:, 0])) + DECLINATION_DEG) % 360
    out[~np.isfinite(u_frame[:, 0])] = np.nan
    return out


def compass(att_q: np.ndarray, frame_q: np.ndarray, e1: np.ndarray, e2: np.ndarray, u: np.ndarray) -> np.ndarray:
    """[T] compass heading, degrees true, of the directions u [T, 2] given on the basis e1,
    e2 ([T, 3], in a gyro frame's axes: horizontal()'s)."""
    return compass_frame(att_q, frame_q, u[:, :1] * e1 + u[:, 1:] * e2)


def compass_drift(att_q: np.ndarray, frame_q: np.ndarray) -> np.ndarray:
    """[T] unwrapped yaw drift (degrees) of att_q's magnetic north in the gyro frame `frame_q`.
    Both hand rotations and train curves cancel out: only compass drift minus gyro drift remains."""
    q_att = np.asarray(att_q, float)
    q_g = np.asarray(frame_q, float)
    T = min(len(q_att), len(q_g))
    if T == 0:
        return np.zeros(0)
    q_att, q_g = q_att[:T], q_g[:T]
    north_g = quat_rotate(q_g, quat_rotate(quat_conj(q_att), np.tile([1.0, 0.0, 0.0], (T, 1))))
    up_g = quat_rotate(q_g, quat_rotate(quat_conj(q_att), np.tile([0.0, 0.0, 1.0], (T, 1))))
    s = (np.cross(north_g[:-1], north_g[1:]) * up_g[1:]).sum(axis=1)
    c = (north_g[:-1] * north_g[1:]).sum(axis=1)
    return np.r_[0.0, np.cumsum(np.degrees(np.arctan2(s, c)))]


def stretches(p_rest: np.ndarray) -> list[tuple[int, int]]:
    on = np.r_[False, p_rest > 0.5, False]
    edges = np.flatnonzero(on[1:] != on[:-1])
    out = [(a + EDGE_S, b - EDGE_S) for a, b in zip(edges[::2], edges[1::2])]
    return [(a, b) for a, b in out if b - a >= MIN_STRETCH_S]


def yaw_rate(f: dict, p_rest: np.ndarray, causal: bool = False) -> np.ndarray:
    """[T] rotation rate about the vertical while resting (rad/s, positive = left turn);
    nan outside resting stretches. Reads directly from the bias-corrected gyro frame
    (`live_q` causally, `frame_q` offline) so a short resting stretch sitting on a curve
    does not have its turn subtracted away as gyro bias."""
    T = len(p_rest)
    yaw = np.full(T, np.nan)
    q_key, acc_key = ("live_q", "acc_live") if causal else ("frame_q", "acc_frame")
    if q_key in f and acc_key in f and T > 1:
        q = np.asarray(f[q_key], float)[:T]
        acc = np.asarray(f[acc_key], float)[:T]
        ok = np.asarray(f["live_ok"], bool)[:T] if (causal and "live_ok" in f) else np.ones(T, bool)
        dq = quat_mul(q[1:], quat_conj(q[:-1]))
        dq = np.where(dq[:, 3:4] < 0, -dq, dq)
        vn = np.linalg.norm(dq[:, :3], axis=1)
        ang = 2.0 * np.arctan2(vn, dq[:, 3])
        rotvec = dq[:, :3] * np.where(vn > 1e-12, ang / np.maximum(vn, 1e-12), 2.0)[:, None]
        a_mid = 0.5 * (acc[:-1] + acc[1:])
        up = -a_mid / np.maximum(np.linalg.norm(a_mid, axis=1, keepdims=True), 1e-9)
        y_step = (rotvec * up).sum(axis=1)
        on = np.r_[False, (p_rest > 0.5) & ok, False]
        edges = np.flatnonzero(on[1:] != on[:-1])
        for a, b in zip(edges[::2], edges[1::2]):
            a2, b2 = max(int(a) + EDGE_S, 1), int(b) - EDGE_S
            if b2 - a2 >= MIN_YAW_STRETCH_S:
                yaw[a2:b2] = y_step[a2 - 1:b2 - 1]
        return yaw
    for a, b in stretches(p_rest):
        acc, gyr = f["acc_mean"][a:b].astype(float), f["gyro_mean"][a:b].astype(float)
        g = acc.mean(axis=0)
        up = -g / np.linalg.norm(g)  # iOS reports -1 g on the axis pointing up
        y = gyr @ up
        yaw[a:b] = y - np.median(y)
    return yaw


def extract(f: dict, p_rest: np.ndarray) -> dict:
    T = len(p_rest)
    a_long = np.full(T, np.nan)
    yaw = np.full(T, np.nan)
    stretch = np.full(T, -1)
    for i, (a, b) in enumerate(stretches(p_rest)):
        acc, gyr = f["acc_mean"][a:b].astype(float), f["gyro_mean"][a:b].astype(float)
        g = acc.mean(axis=0)
        up = -g / np.linalg.norm(g)  # iOS reports -1 g on the axis pointing up
        horiz = (acc - g) - np.outer((acc - g) @ up, up)
        w, vec = np.linalg.eigh(np.cov(horiz.T))
        a_long[a:b] = horiz @ vec[:, -1] * G
        y = gyr @ up
        yaw[a:b] = y - np.median(y)
        stretch[a:b] = i
    # rotation about `up` is counter-clockwise-positive seen from above: positive = left turn
    return {"a_long": a_long, "yaw_rate": yaw, "stretch": stretch}
