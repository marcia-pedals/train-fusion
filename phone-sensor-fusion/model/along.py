"""The train's along-track acceleration out of the phone's accelerometer in the gyro frame,
whatever the phone is doing.

In the gyro frame (`features/frames.py`: axes that don't turn with the phone), the
accelerometer reads gravity plus the train's horizontal acceleration plus hand motion:

    acc * G = g_hat * G - u * a_train + c * a_lat + noise

  g_hat  gravity in the gyro frame (g). Constant except for slow gyro-frame tilt drift and
         steps when the phone is turned over. Pinned at calm door-chime stops, tracked across
         curves/cruises, and (in hindsight and causal stop-time re-projection) smoothed as a
         random walk anchored at calm stops.
  u      the train's horizontal travel direction in the gyro frame (unit vector). Found
         without relying on other speed sensors:
           - unsigned axis from the carbody's lateral vibration anisotropy in the gyro frame
             (0.5-1.5 Hz lateral accel sway, `features/frames.py` `sway_cov_*`), rotated
             through curves with resting-phone gyro yaw (`dq`);
           - forward sign from the calm-stop departure burst and from braking into calm
             door-chime stops.
  noise  hand accelerations, trusted less the faster the phone is turning (`ACCEL_SD_PER_RAD_S`).

Online (`Live`): runs directly alongside the single forward HMM filter (no shadow blind HMM,
no 24-direction particle filter). Before the axis and sign lock, it emits a stateless
24-direction isotropic ring likelihood factor that still detects departures and braking
magnitudes; once locked, it emits a 1-D along-track Gaussian likelihood factor. Mid-leg
along-track gravity drift is guarded by kinematic speed bounds and a single peak-confirmed
fast-cruise check (`update_cruise`).

Causal stop-time re-projection & hindsight (`smooth_along`): given a prefix (at each stop
for the causal localiser) or the full recording (hindsight), fills any pre-lock heading
gaps backward through resting curves (`fill_heading_3d`), smooths 3-D gravity anchored at
calm stops (`smooth_walk`), verifies axis sign, and smooths residual along-track and
cross-track drift in one pass.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from features import frames as feat_frames

G = 9.80665

# sd (m/s^2) of a second's reading about the train's acceleration: ACCEL_SD with the phone
# still, growing with how fast it is turning (rad/s rms over the second, features/frames.py
# gyro_rms).
ACCEL_SD = 0.05
ACCEL_SD_PER_RAD_S = 0.15

# Random walk of gravity drift in the gyro frame, m/s^2 per sqrt(s) while still / held,
# plus per radian of net phone rotation (`turned()`).
ZERO_WALK = 0.005
ZERO_WALK_HELD = 0.015
ZERO_WALK_PER_RAD = 0.05
ZERO_SD_PER_RAD_S = 1.0
ZERO_START_SD = 2.0  # m/s^2: initial gravity uncertainty before a calm stop pins it

# Normal speed changes stay within +-MAX_DV (m/s^2); emergency braking reaches -MAX_BRAKE_DV.
# Larger speed changes are re-anchor jumps, not train acceleration. Before axis+sign lock,
# the sign-symmetric 2-D ring caps braking at -RING_MAX_BRAKE_DV so uncalibrated tilt never
# triggers the EBRAKE regime.
MAX_DV = 1.5
MAX_BRAKE_DV = 2.5
RING_MAX_BRAKE_DV = 1.0

# Turning threshold (rad/s) below which the phone is resting or calmly held (not handled).
CALM_TURNING = 0.25
# Door-chime presence threshold for a 2-second confirmed chime cluster.
CHIME_STRONG = 0.4

# Non-circular mid-leg hold anchor for `smooth_along`: anchors gravity/drift only on long
# calm non-chime stands corroborated by low high-pass 0.5-1.5 Hz carbody sway (blind to DC tilt).
HOLD_ANCHOR_SD = 0.08          # m/s^2: softer than a door-chime stop (0.03)
HOLD_ANCHOR_MIN_S = 15         # s: minimum contiguous qualifying stand
HOLD_ANCHOR_TRIM_S = 5         # s: trim both ends so braking/launch transitions stay free
HOLD_SWAY_MAX_DB_REST = -34.0  # dB of (m/s^2)^2 for resting phone (still ~-51, 1.5 m/s ~-32)
HOLD_SWAY_MAX_DB_HELD = -28.0  # dB of (m/s^2)^2 for held phone (still ~-29, moving ~-25..-16)
# Speed threshold (m/s) for the peak-confirmed fast-cruise gravity check (`update_cruise`).
FAST_V = 12.0

# Stateless isotropic ring directions used for the 2-D likelihood factor before lock.
RING_DIRS = 24
_RING_ANG = np.linspace(0.0, 2.0 * np.pi, RING_DIRS, endpoint=False)
_RING_N = np.c_[np.cos(_RING_ANG), np.sin(_RING_ANG)]  # [24, 2]

# Curves: with a resting phone, gyro yaw rotates `u`; sideways acceleration / speed above
# `CROSS_MIN_V` is reported as a yaw rate for the station layer in any phone state.
CROSS_MIN_V = 10.0
CROSS_MAX_TURN = 0.10


@dataclass
class Along:
    a: np.ndarray  # [T] the reading for the step from frame t to t + 1: speed change, m/s^2
    sd: np.ndarray  # [T] its sd
    used: np.ndarray  # [T] bool: whether the model may use it
    u_frame: np.ndarray  # [T, 3] unit heading vector in the gyro frame (nan when not used)
    g_frame: np.ndarray | None = None  # [T, 3] smoothed gravity vector in the gyro frame (g)
    b_res: np.ndarray | None = None  # [T] smoothed residual along-track drift (m/s^2)


@dataclass
class LiveTrace:
    factor: np.ndarray  # [T, D] the factor of step t -> t + 1 for each distinct speed change
    u: np.ndarray  # [T, 2] the direction believed after step t, on Live's horizontal basis
    known: np.ndarray  # [T] bool
    y: np.ndarray  # [T, 2] the reading of step t on that basis, m/s^2 (about the zero believed)
    u_frame: np.ndarray = None  # [T, 3] unit heading vector in the live gyro frame (nan when not known)
    g_frame: np.ndarray | None = None  # [T, 3] causal gravity estimate in the live gyro frame (g)
    p_g: np.ndarray | None = None  # [T] causal along-track gravity variance (m/s^2)^2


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


def _make_basis_s(gx: float, gy: float, gz: float,
                  rx: float, ry: float, rz: float, has_ref: bool
                  ) -> tuple[float, float, float, float, float, float, float, float, float]:
    """Scalar version of `_make_basis`: returns (upx, upy, upz, e1x, e1y, e1z, e2x, e2y, e2z)."""
    inv_n = 1.0 / max(math.sqrt(gx * gx + gy * gy + gz * gz), 1e-12)
    ux, uy, uz = gx * inv_n, gy * inv_n, gz * inv_n
    found = False
    ex = ey = ez = 0.0
    if has_ref:
        dot = rx * ux + ry * uy + rz * uz
        cx, cy, cz = rx - dot * ux, ry - dot * uy, rz - dot * uz
        cn = math.sqrt(cx * cx + cy * cy + cz * cz)
        if cn > 0.1:
            inv_c = 1.0 / cn
            ex, ey, ez = cx * inv_c, cy * inv_c, cz * inv_c
            found = True
    if not found:
        # cross(up, (1, 0, 0)) = (0, uz, -uy)
        cx, cy, cz = 0.0, uz, -uy
        cn = math.hypot(cy, cz)
        if cn < 0.1:
            # cross(up, (0, 1, 0)) = (-uz, 0, ux)
            cx, cy, cz = -uz, 0.0, ux
            cn = math.hypot(cx, cz)
        inv_c = 1.0 / cn
        ex, ey, ez = cx * inv_c, cy * inv_c, cz * inv_c
    return ux, uy, uz, ex, ey, ez, uy * ez - uz * ey, uz * ex - ux * ez, ux * ey - uy * ex


def _make_basis(up: np.ndarray, ref: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Orthonormal basis `(up, e1, e2)` in 3-D, parallel-transporting `ref` when possible."""
    if ref is not None:
        ux, uy, uz, e1x, e1y, e1z, e2x, e2y, e2z = _make_basis_s(
            float(up[0]), float(up[1]), float(up[2]), float(ref[0]), float(ref[1]), float(ref[2]), True)
    else:
        ux, uy, uz, e1x, e1y, e1z, e2x, e2y, e2z = _make_basis_s(
            float(up[0]), float(up[1]), float(up[2]), 0.0, 0.0, 0.0, False)
    return np.array([ux, uy, uz]), np.array([e1x, e1y, e1z]), np.array([e2x, e2y, e2z])


def _smooth_walk_var(y: np.ndarray, r: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """([T] posterior mean, [T] posterior variance) of a random walk b (steps of variance
    q[t]) given y[t] = b[t] + noise of variance r[t] (Kalman filter + RTS smoother)."""
    T = len(y)
    if T == 0:
        return np.empty(0), np.empty(0)
    m, p, m_pred, p_pred = np.zeros(T), np.zeros(T), np.zeros(T), np.zeros(T)
    mean, var = 0.0, 1.0
    for t in range(T):
        m_pred[t], p_pred[t] = mean, var
        k = var / (var + r[t])
        mean, var = mean + k * (y[t] - mean), (1 - k) * var
        m[t], p[t] = mean, var
        var += q[t]
    ps = p.copy()
    for t in range(T - 2, -1, -1):
        c = p[t] / p_pred[t + 1] if p_pred[t + 1] > 0.0 else 0.0
        m[t] += c * (m[t + 1] - m_pred[t + 1])
        ps[t] = p[t] + c * c * (ps[t + 1] - p_pred[t + 1])
    return m, np.maximum(ps, 0.0)


def smooth_walk(y: np.ndarray, r: np.ndarray, q: np.ndarray) -> np.ndarray:
    """[T] a random walk b (steps of variance q[t]) given y[t] = b[t] + noise of variance
    r[t]: its posterior mean given all of y (Kalman filter, then Rauch-Tung-Striebel)."""
    return _smooth_walk_var(y, r, q)[0]


def turned(frame_q: np.ndarray) -> np.ndarray:
    """[T] the angle (rad) the phone turned by between the middles of frames t and t + 1:
    the net change of its attitude (features/frames.py frame_q), not how much it shook."""
    T = len(frame_q)
    if T == 0:
        return np.empty(0)
    if T == 1:
        return np.zeros(1)
    q = frame_q.astype(float)
    return np.r_[2 * np.arccos(np.abs((q[:-1] * q[1:]).sum(axis=1)).clip(0, 1)), 0.0]


def chime_flags(open_chime: np.ndarray, close_chime: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Causal per-second 2-second confirmed door-chime flags `(open_ch_2s, close_ch_2s)`."""
    T = len(open_chime)
    oc_hi = open_chime >= CHIME_STRONG
    cc_hi = close_chime >= CHIME_STRONG
    open_ch_2s = np.zeros(T, bool)
    close_ch_2s = np.zeros(T, bool)
    if T > 1:
        open_ch_2s[1:] = oc_hi[1:] & oc_hi[:-1]
        close_ch_2s[1:] = cc_hi[1:] & cc_hi[:-1]
    return open_ch_2s, close_ch_2s


def _factor_1d_single(a_al: float, var_a: float, p_iso: float, dv_u: np.ndarray,
                      dv_real_idx: np.ndarray, all_dv: bool, eps: float, sd_out2: float,
                      dv_real: np.ndarray | None = None) -> np.ndarray:
    """1-D along-track Gaussian + outlier likelihood factor over candidate speed changes `dv_u`."""
    dv = dv_u if all_dv else (dv_real if dv_real is not None else dv_u[dv_real_idx])
    inv_2v = -0.5 / var_a
    log_norm = -0.5 * math.log(var_a)
    d = a_al - dv
    d *= d
    d *= inv_2v
    d += log_norm
    vo = p_iso + sd_out2
    logo = -0.5 * (a_al * a_al) / vo - 0.5 * math.log(vo)
    mx = float(d.max())
    top = mx if mx >= logo else logo
    d -= top
    np.exp(d, out=d)
    lo_e = eps * math.exp(logo - top)
    d *= 1.0 - eps
    d += lo_e
    if all_dv:
        return d
    out = np.full(len(dv_u), lo_e)
    out[dv_real_idx] = d
    return out


_RING_N0 = _RING_N[:, 0].copy()
_RING_N1 = _RING_N[:, 1].copy()
_V2_CACHE: tuple[int, np.ndarray] | None = None


def _factor_2d_ring(h0: float, h1: float, var: float, p_iso: float, dv_u: np.ndarray,
                    dv_real_idx: np.ndarray, all_dv: bool, eps: float, sd_out2: float,
                    dv_real: np.ndarray | None = None,
                    dv2_full: np.ndarray | None = None,
                    dv2_real: np.ndarray | None = None) -> np.ndarray:
    """Stateless 24-direction isotropic ring likelihood factor before axis lock."""
    dv = dv_u if all_dv else (dv_real if dv_real is not None else dv_u[dv_real_idx])
    dv2 = (dv2_full if dv2_full is not None else dv * dv) if all_dv else (
        dv2_real if dv2_real is not None else dv * dv)
    yy = h0 * h0 + h1 * h1
    yn = _RING_N0 * h0 + _RING_N1 * h1
    inv_2v = -0.5 / var
    log_v = -math.log(var)
    logl = (yy - 2.0 * yn[:, None] * dv[None, :] + dv2[None, :]) * inv_2v + log_v
    vo = p_iso + sd_out2
    logo = -0.5 * yy / vo - math.log(vo)
    mx = float(logl.max())
    top = mx if mx >= logo else logo
    logl -= top
    np.exp(logl, out=logl)
    l_mean = logl.mean(axis=0)
    lo_e = eps * math.exp(logo - top)
    l_mean *= 1.0 - eps
    l_mean += lo_e
    if all_dv:
        return l_mean
    out = np.full(len(dv_u), lo_e)
    out[dv_real_idx] = l_mean
    return out


class Live:
    """Causal pure-IMU vibration-axis + door-chime gravity calibrator."""

    def __init__(self, dv: np.ndarray, first_acc: np.ndarray, outlier: tuple[float, float]):
        self.dv = np.asarray(dv, float)
        self.real_idx = np.flatnonzero((self.dv >= -MAX_BRAKE_DV) & (self.dv <= MAX_DV))
        self._dv_real = self.dv[self.real_idx]
        self._dv2 = self.dv * self.dv
        self._dv_real2 = self._dv_real * self._dv_real
        self.ring_idx = np.flatnonzero((self.dv >= -RING_MAX_BRAKE_DV) & (self.dv <= MAX_DV))
        self._dv_ring = self.dv[self.ring_idx]
        self._dv_ring2 = self._dv_ring * self._dv_ring
        self.eps = float(outlier[0])
        self.sd_out2 = float(outlier[1]) ** 2

        self._gx = float(first_acc[0])
        self._gy = float(first_acc[1])
        self._gz = float(first_acc[2])
        self.g_pinned = False
        self.P = ZERO_START_SD ** 2
        self.P_lat = ZERO_START_SD ** 2
        (self._upx, self._upy, self._upz,
         self._e1x, self._e1y, self._e1z,
         self._e2x, self._e2y, self._e2z) = _make_basis_s(
            self._gx, self._gy, self._gz, 0.0, 0.0, 0.0, False)

        self._nx = 0.0
        self._ny = 0.0
        self.nem_w = 0.0
        self._has_un = False
        self._un0 = 0.0
        self._un1 = 0.0
        self.s_score = 0.0
        self._ev0 = 0.0
        self._ev1 = 0.0

        self.in_stop = False
        self.since_stop = 999
        self.dep_burst_s = 0
        self.dep_consec = 0
        self.saw_fast_since_stop = False
        self.seen_first_stop = False
        self.n_chime_stops = 0
        self._calm_stop_acc: list[tuple[float, float, float]] = []
        self._recent_acc: list[tuple[float, float, float]] = []

        self._has_pg = False
        self._pgx = 0.0
        self._pgy = 0.0
        self._pgz = 0.0
        self.prev_stop_t: int | None = None
        self.leg_turn_sum = 0.0
        self._drx = 0.0
        self._dry = 0.0
        self._drz = 0.0
        self.v_imu = 0.0

        self._y0 = 0.0
        self._y1 = 0.0
        self.locked = False
        self.is_stop = False
        self._has_lu = False
        self._lu0 = 1.0
        self._lu1 = 0.0
        self._lu3x = math.nan
        self._lu3y = math.nan
        self._lu3z = math.nan
        self._last_a = 0.0

    @property
    def g_hat(self) -> np.ndarray:
        return np.array([self._gx, self._gy, self._gz])

    @g_hat.setter
    def g_hat(self, val) -> None:
        self._gx, self._gy, self._gz = float(val[0]), float(val[1]), float(val[2])

    @property
    def up(self) -> np.ndarray:
        return np.array([self._upx, self._upy, self._upz])

    @property
    def e1(self) -> np.ndarray:
        return np.array([self._e1x, self._e1y, self._e1z])

    @property
    def e2(self) -> np.ndarray:
        return np.array([self._e2x, self._e2y, self._e2z])

    @property
    def nem(self) -> np.ndarray:
        return np.array([self._nx, self._ny])

    @nem.setter
    def nem(self, val) -> None:
        self._nx, self._ny = float(val[0]), float(val[1])

    @property
    def u_nem(self) -> np.ndarray | None:
        return np.array([self._un0, self._un1]) if self._has_un else None

    @u_nem.setter
    def u_nem(self, val) -> None:
        if val is None:
            self._has_un = False
        else:
            self._has_un = True
            self._un0, self._un1 = float(val[0]), float(val[1])

    @property
    def early_vec(self) -> np.ndarray:
        return np.array([self._ev0, self._ev1])

    @early_vec.setter
    def early_vec(self, val) -> None:
        self._ev0, self._ev1 = float(val[0]), float(val[1])

    @property
    def drift_rate(self) -> np.ndarray:
        return np.array([self._drx, self._dry, self._drz])

    @property
    def y(self) -> np.ndarray:
        return np.array([self._y0, self._y1])

    def copy(self) -> Live:
        c = object.__new__(Live)
        c.dv, c.real_idx = self.dv, self.real_idx
        c._dv_real, c._dv2, c._dv_real2 = self._dv_real, self._dv2, self._dv_real2
        c.ring_idx, c._dv_ring, c._dv_ring2 = self.ring_idx, self._dv_ring, self._dv_ring2
        c.eps, c.sd_out2 = self.eps, self.sd_out2
        c._gx, c._gy, c._gz = self._gx, self._gy, self._gz
        c.g_pinned = self.g_pinned
        c.P, c.P_lat = self.P, self.P_lat
        c._upx, c._upy, c._upz = self._upx, self._upy, self._upz
        c._e1x, c._e1y, c._e1z = self._e1x, self._e1y, self._e1z
        c._e2x, c._e2y, c._e2z = self._e2x, self._e2y, self._e2z
        c._nx, c._ny, c.nem_w = self._nx, self._ny, self.nem_w
        c._has_un, c._un0, c._un1 = self._has_un, self._un0, self._un1
        c.s_score = self.s_score
        c._ev0, c._ev1 = self._ev0, self._ev1
        c.in_stop = self.in_stop
        c.since_stop = self.since_stop
        c.dep_burst_s = self.dep_burst_s
        c.dep_consec = self.dep_consec
        c.saw_fast_since_stop = self.saw_fast_since_stop
        c.seen_first_stop = self.seen_first_stop
        c.n_chime_stops = self.n_chime_stops
        c._calm_stop_acc = list(self._calm_stop_acc)
        c._recent_acc = list(self._recent_acc)
        c._has_pg, c._pgx, c._pgy, c._pgz = self._has_pg, self._pgx, self._pgy, self._pgz
        c.prev_stop_t = self.prev_stop_t
        c.leg_turn_sum = self.leg_turn_sum
        c._drx, c._dry, c._drz = self._drx, self._dry, self._drz
        c.v_imu = self.v_imu
        c._y0, c._y1 = self._y0, self._y1
        c.locked = self.locked
        c.is_stop = self.is_stop
        c._has_lu, c._lu0, c._lu1 = self._has_lu, self._lu0, self._lu1
        c._lu3x, c._lu3y, c._lu3z = self._lu3x, self._lu3y, self._lu3z
        c._last_a = self._last_a
        return c

    @property
    def u(self) -> tuple[np.ndarray, bool]:
        if not self._has_lu:
            return np.array([1.0, 0.0]), False
        return np.array([self._lu0, self._lu1]), self.locked

    @property
    def u_frame(self) -> np.ndarray:
        """[3] unit heading vector in the gyro frame (nan before axis+sign are known)."""
        if not self._has_lu:
            return np.full(3, np.nan)
        return np.array([self._lu3x, self._lu3y, self._lu3z])

    @property
    def u_nem_frame(self) -> np.ndarray:
        """[3] unsigned vibration axis in the gyro frame (nan if not yet formed)."""
        if not self._has_un:
            return np.full(3, np.nan)
        u0, u1 = self._un0, self._un1
        return np.array([u0 * self._e1x + u1 * self._e2x,
                         u0 * self._e1y + u1 * self._e2y,
                         u0 * self._e1z + u1 * self._e2z])

    def reset_for_boarding(self) -> None:
        """Clear pre-boarding axis/sign state while retaining platform gravity `(g_hat, P)`."""
        self.seen_first_stop = True
        self._nx = 0.0
        self._ny = 0.0
        self.nem_w = 0.0
        self._has_un = False
        self.s_score = 0.0
        self._ev0 = 0.0
        self._ev1 = 0.0
        self.v_imu = 0.0
        self.dep_burst_s = 0
        self.dep_consec = 0
        self.saw_fast_since_stop = False
        self.leg_turn_sum = 0.0

    def step(self, t: int, acc_mid: np.ndarray, acc_cur: np.ndarray,
             sway_cov: np.ndarray,
             turning: float, turn: float, pstate_cur: int, pstate_prev: int,
             dq: np.ndarray | None, open_ch_2s: bool, close_ch_2s: bool,
             seen_door: bool,
             v_t: float, p_mov: float, all_dv: bool = True,
             need_factor: bool = True) -> tuple[np.ndarray | None, float]:
        """Advance one step t -> t + 1 and return `(factor [D], yaw_cross_num)`."""
        if seen_door and not self.seen_first_stop:
            self.reset_for_boarding()

        acx, acy, acz = float(acc_cur[0]), float(acc_cur[1]), float(acc_cur[2])
        amx, amy, amz = float(acc_mid[0]), float(acc_mid[1]), float(acc_mid[2])
        is_chime_stop = bool(open_ch_2s or close_ch_2s)

        e1x, e1y, e1z = self._e1x, self._e1y, self._e1z
        e2x, e2y, e2z = self._e2x, self._e2y, self._e2z

        # 1. Rotate axis accumulators with resting-phone curve yaw
        turn_u = 0.0
        if dq is not None and pstate_prev == 0 and pstate_cur == 0:
            qx, qy, qz, qw = float(dq[0]), float(dq[1]), float(dq[2]), float(dq[3])
            tx = 2.0 * (qy * e1z - qz * e1y)
            ty = 2.0 * (qz * e1x - qx * e1z)
            tz = 2.0 * (qx * e1y - qy * e1x)
            rx = e1x + qw * tx + (qy * tz - qz * ty)
            ry = e1y + qw * ty + (qz * tx - qx * tz)
            rz = e1z + qw * tz + (qx * ty - qy * tx)
            tu = math.atan2(rx * e2x + ry * e2y + rz * e2z, rx * e1x + ry * e1y + rz * e1z)
            if abs(tu) < CROSS_MAX_TURN:
                turn_u = tu
        if turn_u != 0.0:
            c2, s2 = math.cos(2.0 * turn_u), math.sin(2.0 * turn_u)
            nx, ny = self._nx, self._ny
            self._nx = c2 * nx - s2 * ny
            self._ny = s2 * nx + c2 * ny
            c1, s1 = math.cos(turn_u), math.sin(turn_u)
            if self._has_un:
                u0, u1 = self._un0, self._un1
                self._un0 = c1 * u0 - s1 * u1
                self._un1 = s1 * u0 + c1 * u1
            ev0, ev1 = self._ev0, self._ev1
            self._ev0 = c1 * ev0 - s1 * ev1
            self._ev1 = s1 * ev0 + c1 * ev1

        calm = turning < CALM_TURNING
        gx, gy, gz = self._gx, self._gy, self._gz

        # Held-phone stop-to-stop drift compensation (off while resting)
        if pstate_cur > 0 and self.g_pinned and (not is_chime_stop):
            gx += self._drx
            gy += self._dry
            gz += self._drz

        # 2. Pin gravity on door-chime stops; track platform gravity before first chime
        if is_chime_stop:
            if not self.in_stop:
                self.in_stop = True
                self._calm_stop_acc = []
                if not self.seen_first_stop:
                    self.reset_for_boarding()
                self.n_chime_stops += 1
            r_base = 0.03 if pstate_cur == 0 else 0.07
            zt = ZERO_SD_PER_RAD_S * turning
            r_pin = r_base * r_base + zt * zt
            k_pin = self.P / (self.P + r_pin)
            if calm:
                csa = self._calm_stop_acc
                csa.append((acx, acy, acz))
                n_c = len(csa)
                if n_c <= 5:
                    sx = sy = sz = 0.0
                    for a0, a1, a2 in csa:
                        sx += a0; sy += a1; sz += a2
                    inv_n = 1.0 / n_c
                    gx, gy, gz = sx * inv_n, sy * inv_n, sz * inv_n
                    p_new = r_pin / n_c
                    self.P = p_new if p_new > 0.015 * 0.015 else 0.015 * 0.015
                else:
                    gx = 0.8 * gx + 0.2 * acx
                    gy = 0.8 * gy + 0.2 * acy
                    gz = 0.8 * gz + 0.2 * acz
                    p_new = (1.0 - k_pin) * self.P
                    self.P = p_new if p_new > 0.015 * 0.015 else 0.015 * 0.015
                self.P_lat = self.P
                self.v_imu = 0.0
                self.g_pinned = True
                self.leg_turn_sum = 0.0
                # Braking into a calm stop points along +u (deceleration pulls forward)
                if n_c == 3 and len(self._recent_acc) >= 5:
                    sl = self._recent_acc[-10:-1]
                    sx = sy = sz = 0.0
                    for a0, a1, a2 in sl:
                        sx += a0; sy += a1; sz += a2
                    inv_sl = 1.0 / len(sl)
                    bx = (sx * inv_sl - gx) * G
                    by = (sy * inv_sl - gy) * G
                    bz = (sz * inv_sl - gz) * G
                    b0 = bx * e1x + by * e1y + bz * e1z
                    b1 = bx * e2x + by * e2y + bz * e2z
                    if math.hypot(b0, b1) > 0.2:
                        if pstate_cur == 0 and (self._ev0 * b0 + self._ev1 * b1) < 0.0:
                            self._ev0 = 2.0 * b0
                            self._ev1 = 2.0 * b1
                        else:
                            self._ev0 += b0
                            self._ev1 += b1
                        if self._has_un:
                            w_b2 = 5.0 if pstate_cur == 0 else 3.0
                            self.s_score += w_b2 * (b0 * self._un0 + b1 * self._un1)
            else:
                gx += k_pin * (acx - gx)
                gy += k_pin * (acy - gy)
                gz += k_pin * (acz - gz)
                p_new = (1.0 - k_pin) * self.P
                self.P = p_new if p_new > 0.08 * 0.08 else 0.08 * 0.08
                self.P_lat = self.P
                self.v_imu = 0.0
            self.since_stop = 0
            self.dep_burst_s = 0
            self.dep_consec = 0
            self.saw_fast_since_stop = False
        else:
            if self.in_stop:
                self.in_stop = False
                csa = self._calm_stop_acc
                if len(csa) >= 3:
                    sx = sy = sz = 0.0
                    for a0, a1, a2 in csa:
                        sx += a0; sy += a1; sz += a2
                    inv_n = 1.0 / len(csa)
                    cgx, cgy, cgz = sx * inv_n, sy * inv_n, sz * inv_n
                    if self._has_pg and (t - self.prev_stop_t) >= 40 and self.leg_turn_sum < 4.0:
                        inv_dt = 1.0 / (t - self.prev_stop_t)
                        orx = (cgx - self._pgx) * inv_dt
                        ory = (cgy - self._pgy) * inv_dt
                        orz = (cgz - self._pgz) * inv_dt
                        if math.sqrt(orx * orx + ory * ory + orz * orz) * G < 0.006 and pstate_cur > 0:
                            self._drx = 0.65 * self._drx + 0.35 * orx
                            self._dry = 0.65 * self._dry + 0.35 * ory
                            self._drz = 0.65 * self._drz + 0.35 * orz
                    self._has_pg = True
                    self._pgx, self._pgy, self._pgz = cgx, cgy, cgz
                    self.prev_stop_t = t
                    self.leg_turn_sum = 0.0
                self._recent_acc = []
            if not self.seen_first_stop:
                zt = ZERO_SD_PER_RAD_S * turning
                r_pre = 0.22 * 0.22 + zt * zt
                k_pre = self.P / (self.P + r_pre)
                gx += k_pre * (acx - gx)
                gy += k_pre * (acy - gy)
                gz += k_pre * (acz - gz)
                p_floor = 0.14 * 0.14 if calm else 0.18 * 0.18
                p_new = (1.0 - k_pre) * self.P
                self.P = p_new if p_new > p_floor else p_floor
                self.P_lat = self.P
            self.since_stop += 1
            self.leg_turn_sum += turn
            if calm:
                ra = self._recent_acc
                ra.append((acx, acy, acz))
                if len(ra) > 15:
                    ra.pop(0)

        (self._upx, self._upy, self._upz,
         e1x, e1y, e1z, e2x, e2y, e2z) = _make_basis_s(gx, gy, gz, e1x, e1y, e1z, True)
        self._e1x, self._e1y, self._e1z = e1x, e1y, e1z
        self._e2x, self._e2y, self._e2z = e2x, e2y, e2z

        d3cx = (acx - gx) * G; d3cy = (acy - gy) * G; d3cz = (acz - gz) * G
        h2c0 = d3cx * e1x + d3cy * e1y + d3cz * e1z
        h2c1 = d3cx * e2x + d3cy * e2y + d3cz * e2z
        d3mx = (amx - gx) * G; d3my = (amy - gy) * G; d3mz = (amz - gz) * G
        h2m0 = d3mx * e1x + d3my * e1y + d3mz * e1z
        h2m1 = d3mx * e2x + d3my * e2y + d3mz * e2z

        # 3. Pure-IMU nematic sway axis + calm-stop departure sign
        sway_moving = False
        dep_started_now = False
        if self.seen_first_stop and (not is_chime_stop) and calm:
            c00 = float(sway_cov[0, 0]); c01 = float(sway_cov[0, 1]); c02 = float(sway_cov[0, 2])
            c10 = float(sway_cov[1, 0]); c11 = float(sway_cov[1, 1]); c12 = float(sway_cov[1, 2])
            c20 = float(sway_cov[2, 0]); c21 = float(sway_cov[2, 1]); c22 = float(sway_cov[2, 2])
            # Ce1 = sway_cov @ e1, Ce2 = sway_cov @ e2
            ce1x = c00 * e1x + c01 * e1y + c02 * e1z
            ce1y = c10 * e1x + c11 * e1y + c12 * e1z
            ce1z = c20 * e1x + c21 * e1y + c22 * e1z
            ce2x = c00 * e2x + c01 * e2y + c02 * e2z
            ce2y = c10 * e2x + c11 * e2y + c12 * e2z
            ce2z = c20 * e2x + c21 * e2y + c22 * e2z
            ca00 = e1x * ce1x + e1y * ce1y + e1z * ce1z
            ca01 = e1x * ce2x + e1y * ce2y + e1z * ce2z
            ca11 = e2x * ce2x + e2y * ce2y + e2z * ce2z
            ta = ca00 + ca11
            sway_moving = (ta > 0.0 and math.sqrt(ta) > (0.015 if pstate_cur == 0 else 0.035))

            if sway_moving and p_mov > 0.5 and v_t >= 5.0 and self.since_stop > 6:
                decay = 0.996 if pstate_cur == 0 else 0.985
                self._nx *= decay
                self._ny *= decay
                self.nem_w *= decay
                if self.dep_burst_s == 0 or self.dep_burst_s > 8:
                    wa = 1.0 if pstate_cur == 0 else 0.7
                    inv_ta = wa / ta
                    self._nx += -(ca00 - ca11) * inv_ta
                    self._ny += (-2.0 * ca01) * inv_ta
                    self.nem_w += wa

            nem_norm = math.hypot(self._nx, self._ny)
            nem_coh = 0.08 if self._has_un else 0.15
            if self.nem_w > 4.0 and nem_norm / self.nem_w > nem_coh:
                ang2 = 0.5 * math.atan2(self._ny, self._nx)
                cand0, cand1 = math.cos(ang2), math.sin(ang2)
                if self._has_un:
                    if cand0 * self._un0 + cand1 * self._un1 < 0.0:
                        cand0, cand1 = -cand0, -cand1
                elif math.hypot(self._ev0, self._ev1) > 0.3:
                    dot_ev = cand0 * self._ev0 + cand1 * self._ev1
                    if dot_ev < 0.0:
                        cand0, cand1 = -cand0, -cand1
                        dot_ev = -dot_ev
                    self.s_score += dot_ev
                self._has_un = True
                self._un0, self._un1 = cand0, cand1

            if v_t >= FAST_V:
                self.saw_fast_since_stop = True

            # Calm-stop departure burst: accelerating away from a freshly pinned stop pulls -u
            p_sd = math.sqrt(self.P)
            dep_thresh = 0.35 if 0.35 >= 3.0 * p_sd else 3.0 * p_sd
            if (self.g_pinned and self.P < 0.06 * 0.06 and self.leg_turn_sum < 0.4
                    and pstate_cur <= 1 and turning < 0.15
                    and p_mov > 0.10 and (not self.saw_fast_since_stop)
                    and (1 <= self.since_stop <= 90) and self.dep_burst_s <= 12):
                h_mag = math.hypot(h2c0, h2c1)
                if self.dep_burst_s > 0:
                    if h_mag > (0.25 if 0.25 >= 2.2 * p_sd else 2.2 * p_sd):
                        w_dep = 1.0 if pstate_cur == 0 else 0.6
                        self._ev0 -= w_dep * h2c0
                        self._ev1 -= w_dep * h2c1
                        if self._has_un:
                            self.s_score -= w_dep * (h2c0 * self._un0 + h2c1 * self._un1)
                else:
                    if h_mag > dep_thresh:
                        self.dep_consec += 1
                        if self.dep_consec >= 2:
                            self.dep_burst_s = 1
                            dep_started_now = True
                            w_dep = 1.0 if pstate_cur == 0 else 0.6
                            self._ev0 -= w_dep * h2c0
                            self._ev1 -= w_dep * h2c1
                            if self._has_un:
                                self.s_score -= w_dep * (h2c0 * self._un0 + h2c1 * self._un1)
                    else:
                        self.dep_consec = 0

        if (not is_chime_stop) and self.dep_burst_s > 0 and not dep_started_now:
            self.dep_burst_s += 1

        if pstate_cur > 0 and (not is_chime_stop) and p_mov > 0.5:
            self._ev0 *= 0.992
            self._ev1 *= 0.992
            self.s_score *= 0.998
        ev_norm = math.hypot(self._ev0, self._ev1)
        if ev_norm > 6.0:
            sc = 6.0 / ev_norm
            self._ev0 *= sc
            self._ev1 *= sc
            ev_norm = 6.0
        if self.s_score > 6.0:
            self.s_score = 6.0
        elif self.s_score < -6.0:
            self.s_score = -6.0

        # 4. Combine vibration axis and departure/braking vector into signed heading u
        has_g = self.g_pinned or (self.P < 0.25 * 0.25 and self.n_chime_stops >= 1)
        if self._has_un and abs(self.s_score) > 0.3:
            if self.s_score > 0.0:
                us0, us1 = self._un0, self._un1
            else:
                us0, us1 = -self._un0, -self._un1
            w_nem_eff = self.nem_w * (1.0 if pstate_cur == 0 else 0.08)
            if ev_norm > 0.5 and (self._ev0 * us0 + self._ev1 * us1) > 0.0:
                ub0 = w_nem_eff * us0 + self._ev0
                ub1 = w_nem_eff * us1 + self._ev1
                inv_ub = 1.0 / max(math.hypot(ub0, ub1), 1e-9)
                ua0, ua1 = ub0 * inv_ub, ub1 * inv_ub
            else:
                ua0, ua1 = us0, us1
            u_known = True
            locked = has_g
        elif ev_norm > 0.5:
            inv_ev = 1.0 / ev_norm
            ua0, ua1 = self._ev0 * inv_ev, self._ev1 * inv_ev
            u_known = True
            locked = has_g
        else:
            ua0, ua1 = 1.0, 0.0
            u_known = False
            locked = False

        if not (is_chime_stop and calm):
            walk_base = ZERO_WALK if pstate_cur == 0 else ZERO_WALK_HELD
            wt = ZERO_WALK_PER_RAD * turn
            walk = walk_base * walk_base + wt * wt
            p_max = ZERO_START_SD * ZERO_START_SD
            self.P = p_max if self.P + walk > p_max else self.P + walk
            self.P_lat = p_max if self.P_lat + walk > p_max else self.P_lat + walk

        a_along = -(h2m0 * ua0 + h2m1 * ua1)
        u3x = ua0 * e1x + ua1 * e2x
        u3y = ua0 * e1y + ua1 * e2y
        u3z = ua0 * e1z + ua1 * e2z
        ca0, ca1 = -ua1, ua0
        lat_val = h2m0 * ca0 + h2m1 * ca1

        yaw_cross_num = lat_val if (locked and self.P_lat < 0.25 * 0.25) else math.nan

        # 5. Cross-track 1-D gravity tracking on straight track (keeps lateral zero honest)
        if u_known and (not is_chime_stop) and turning < 0.40 and abs(turn_u) < 0.003:
            c3x = ca0 * e1x + ca1 * e2x
            c3y = ca0 * e1y + ca1 * e2y
            c3z = ca0 * e1z + ca1 * e2z
            zt = ZERO_SD_PER_RAD_S * turning
            r_lat = 0.32 * 0.32 + zt * zt
            k_lat = self.P_lat / (self.P_lat + r_lat)
            lv_clip = 0.4 if lat_val > 0.4 else (-0.4 if lat_val < -0.4 else lat_val)
            step_lat_g = k_lat * lv_clip / G
            gx += step_lat_g * c3x
            gy += step_lat_g * c3y
            gz += step_lat_g * c3z
            if abs(lat_val) <= 0.4:
                p_new = (1.0 - k_lat) * self.P_lat
                self.P_lat = p_new if p_new > 0.03 * 0.03 else 0.03 * 0.03

        # 6. Kinematic speed-bound guard (bleed-restore along-track tilt drift if v_imu leaves [-4/-8, 44])
        if locked and not is_chime_stop:
            self.v_imu += a_along
            over = self.v_imu - 44.0 if self.v_imu > 44.0 else 0.0
            under = self.v_imu + (4.0 if sway_moving else 8.0)
            under = under if under < 0.0 else 0.0
            if over > 0.0 or under < 0.0:
                if self.P < 0.35 * 0.35:
                    self.P = 0.35 * 0.35
                excess = over if over > 0.0 else under
                sg = 0.015 * excess
                if sg > 0.08:
                    sg = 0.08
                elif sg < -0.08:
                    sg = -0.08
                step_g_over_g = -sg / G
                gx += step_g_over_g * u3x
                gy += step_g_over_g * u3y
                gz += step_g_over_g * u3z
                self.v_imu -= 0.05 * excess

        self._gx, self._gy, self._gz = gx, gy, gz

        # 7. Likelihood factor over candidate speed changes
        if need_factor:
            at = ACCEL_SD_PER_RAD_S * turning
            var_l = ACCEL_SD * ACCEL_SD + at * at
            p_iso = 0.5 * (self.P + self.P_lat)
            if locked:
                factor = _factor_1d_single(
                    a_along, var_l + self.P, p_iso, self.dv, self.real_idx, all_dv,
                    self.eps, self.sd_out2, self._dv_real,
                )
            else:
                factor = _factor_2d_ring(
                    h2m0, h2m1, var_l + p_iso, p_iso, self.dv, self.ring_idx, all_dv,
                    self.eps, self.sd_out2, self._dv_ring, self._dv2, self._dv_ring2,
                )
        else:
            factor = None

        self._y0, self._y1 = h2m0, h2m1
        self.locked = locked
        self.is_stop = is_chime_stop
        self._has_lu = u_known
        if u_known:
            self._lu0, self._lu1 = ua0, ua1
            self._lu3x, self._lu3y, self._lu3z = u3x, u3y, u3z
        else:
            self._lu3x = self._lu3y = self._lu3z = math.nan
        self._last_a = a_along
        return factor, yaw_cross_num

    def update_cruise(self, al_t: np.ndarray, al_no_acc: np.ndarray | None,
                      b_n: np.ndarray, turning: float, fast_mask: np.ndarray,
                      V: np.ndarray, n_stopped: int, V2: np.ndarray | None = None) -> None:
        """Peak-confirmed fast-cruise 1-D along-track gravity update.
        Runs only when locked, calm, fast (`P(v >= FAST_V) >= 0.9`), and the non-accel
        emissions show a clear spectral peak near the current speed."""
        if self.is_stop or (not self.locked) or turning >= CALM_TURNING or (not self._has_lu) or al_no_acc is None:
            return
        if float(al_t[fast_mask].sum()) < 0.9 or float(al_no_acc[fast_mask].sum()) < 0.9:
            return
        v_t = float(al_t @ V)
        v_n = float(al_no_acc @ V)
        dv_hmm = v_n - v_t
        if abs(dv_hmm) > MAX_DV:
            return
        if V2 is None:
            global _V2_CACHE
            if _V2_CACHE is None or _V2_CACHE[0] != id(V):
                _V2_CACHE = (id(V), V * V)
            V2 = _V2_CACHE[1]
        sd_t2 = float(al_t @ V2) - v_t * v_t
        if sd_t2 > 4.0:
            return
        sd_n2 = float(al_no_acc @ V2) - v_n * v_n
        if sd_n2 > 4.0:
            return
        b_mov = b_n[n_stopped:]
        i_peak = int(np.argmax(b_mov))
        b_max = float(b_mov[i_peak])
        if b_max <= 0.0:
            return
        v_peak = float(V[n_stopped + i_peak])
        if abs(v_peak - v_t) > 3.0:
            return
        if b_max < 3.0 * float(np.median(b_mov)):
            return
        err = dv_hmm - self._last_a
        zt = ZERO_SD_PER_RAD_S * turning
        r_obs = 0.22 * 0.22 + zt * zt
        k = self.P / (self.P + r_obs)
        ec = 0.6 if err > 0.6 else (-0.6 if err < -0.6 else err)
        step_g_over_g = k * ec / G
        self._gx += step_g_over_g * self._lu3x
        self._gy += step_g_over_g * self._lu3y
        self._gz += step_g_over_g * self._lu3z
        if abs(err) <= 0.6:
            p_new = (1.0 - k) * self.P
            self.P = p_new if p_new > 0.03 * 0.03 else 0.03 * 0.03
            self.g_pinned = True
            if self.P < 0.25 * 0.25:
                self.v_imu = 0.9 * self.v_imu + 0.1 * v_n


def fill_heading_3d(u3: np.ndarray, phone: np.ndarray, dq: np.ndarray) -> np.ndarray:
    """Fill NaN entries in `u3` ([M, 3] unit headings) backward from the first valid frame
    and forward across any gaps, rotating through resting-phone curves (`dq`)."""
    M = len(u3)
    out = u3.copy()
    valid = np.isfinite(out[:, 0])
    if not valid.any():
        return out
    fv = int(np.flatnonzero(valid)[0])
    for t in range(fv - 1, -1, -1):
        u_next = out[t + 1]
        if phone[t] == 0 and phone[t + 1] == 0:
            q = dq[t]
            u_prev = _quat_rot1(np.array([-q[0], -q[1], -q[2], q[3]]), u_next)
            out[t] = u_prev / max(math.sqrt(float(u_prev @ u_prev)), 1e-9)
        else:
            out[t] = u_next
    for t in range(fv + 1, M):
        if not np.isfinite(out[t, 0]):
            u_prev = out[t - 1]
            if phone[t - 1] == 0 and phone[t] == 0:
                u_cur = _quat_rot1(dq[t - 1], u_prev)
                out[t] = u_cur / max(math.sqrt(float(u_cur @ u_cur)), 1e-9)
            else:
                out[t] = u_prev
    return out


def still_hold_mask(is_stop: np.ndarray, p_stopped: np.ndarray, v: np.ndarray, v_sd: np.ndarray,
                    sway_cov: np.ndarray, phone: np.ndarray, turning_1s: np.ndarray,
                    ok: np.ndarray | None = None) -> np.ndarray:
    """[L] bool mask of long calm non-chime stands (`p_stopped > 0.9`, `v < 0.25`, low
    high-pass sway) that are safe to anchor gravity/drift on in `smooth_along`.

    Requiring low 0.5-1.5 Hz high-pass sway (independent of DC gravity), calm turning,
    non-handled phone, and continuous duration >= `HOLD_ANCHOR_MIN_S` trimmed by
    `HOLD_ANCHOR_TRIM_S` on both ends prevents circular anchoring during sustained
    acceleration (even if a missed door-close chime traps the filter in `OPEN`).
    """
    L = len(is_stop)
    ok_l = np.ones(L, bool) if ok is None else ok
    sw = feat_frames.sway_db(sway_cov[:L])
    sway_ok = sw <= np.where(phone[:L] == 0, HOLD_SWAY_MAX_DB_REST, HOLD_SWAY_MAX_DB_HELD)
    cand = ((~is_stop) & (p_stopped > 0.9) & (v < 0.25) & (v_sd < 0.5)
            & sway_ok & (phone[:L] != 2) & (turning_1s < CALM_TURNING) & ok_l)
    out = np.zeros(L, bool)
    if cand.any():
        edges = np.flatnonzero(np.diff(np.r_[False, cand, False].astype(int)))
        for a, b in zip(edges[::2], edges[1::2]):
            if (b - a) >= HOLD_ANCHOR_MIN_S:
                out[a + HOLD_ANCHOR_TRIM_S:b - HOLD_ANCHOR_TRIM_S] = True
    return out


def smooth_along(acc: np.ndarray, turning_1s: np.ndarray, turning: np.ndarray,
                 turn: np.ndarray, is_stop: np.ndarray, u3: np.ndarray,
                 v: np.ndarray, v_sd: np.ndarray, p_mov: np.ndarray,
                 ok: np.ndarray | None = None, *,
                 still_hold: np.ndarray | None = None,
                 sign_threshold: float = 0.0,
                 return_bias: bool = False
                 ):
    """One-pass gravity + residual-drift + lateral-zero smoother shared by causal stop-time
    prefix re-projection (`M = t1` steps on frames `0..t1`) and full-ride hindsight (`M = T`).

    Inputs:
      acc         [L, 3] accelerometer readings in gyro frame (g)
      turning_1s  [L] per-second turning rate (rad/s)
      turning     [M] per-step turning rate (rad/s)
      turn        [M] per-step net phone rotation (rad)
      is_stop     [L] bool door-chime stop mask
      u3          [M, 3] filled unit heading vectors in gyro frame
      v, v_sd, p_mov [L] speed mean, speed sd, and P(v >= 3 m/s)
      ok          optional [L] bool live_ok mask (default all True)
      still_hold  optional [L] bool verified non-chime hold mask (`still_hold_mask()`)

    Returns `(a_smooth [M], sd_smooth [M], u3_signed [M, 3], lat_a [M])`.
    """
    L = len(acc)
    M = len(u3)
    ok_l = np.ones(L, bool) if ok is None else ok
    hold_l = np.zeros(L, bool) if still_hold is None else np.asarray(still_hold, bool)
    calm_stp = is_stop & (turning_1s < CALM_TURNING) & ok_l
    if calm_stp.sum() < 2:
        r_g = np.where(is_stop & ok_l, (0.07 / G) ** 2 + (ZERO_SD_PER_RAD_S * turning_1s / G) ** 2, 1e6)
    else:
        r_g = np.where(calm_stp, (0.03 / G) ** 2 + (0.2 * turning_1s / G) ** 2, 1e6)
    if hold_l.any():
        r_g = np.where(hold_l, np.minimum(r_g, (HOLD_ANCHOR_SD / G) ** 2 + (0.2 * turning_1s / G) ** 2), r_g)
    # Uniform q_g interpolates steady linear gyro drift smoothly between calm stop anchors
    # (putting turn spikes here dumps the whole leg's linear drift into a single phone flip
    # because g_sm has no mid-leg observations); actual turn-induced gravity steps are
    # detected and absorbed by b_res below, which does have mid-leg fast_ok observations.
    q_g = np.full(L, (ZERO_WALK / G) ** 2)
    g_sm = np.stack([smooth_walk(acc[:, k], r_g, q_g) for k in range(3)], axis=1)

    if M == L:
        acc_mid = np.r_[(acc[:-1] + acc[1:]) * 0.5, acc[-1:]]
        g_step = g_sm
        dv = np.r_[np.diff(v), 0.0]
        p_mov_cur, p_mov_nxt = p_mov, np.r_[p_mov[1:], 0.0]
        sd_cur, sd_nxt = v_sd, np.r_[v_sd[1:], 99.0]
        stp_step, calm_step, hold_step, ok_step = is_stop, calm_stp, hold_l, ok_l
    else:
        acc_mid = (acc[:-1] + acc[1:]) * 0.5
        g_step = g_sm[:-1]
        dv = np.diff(v)
        p_mov_cur, p_mov_nxt = p_mov[:-1], p_mov[1:]
        sd_cur, sd_nxt = v_sd[:-1], v_sd[1:]
        stp_step, calm_step, hold_step, ok_step = is_stop[:-1], calm_stp[:-1], hold_l[:-1], ok_l[:-1]

    u3_out = u3.copy()
    a_raw = -((acc_mid - g_step) * G * u3_out).sum(axis=1)

    sign_m = (p_mov_cur > 0.7) & (turning < CALM_TURNING) & (~stp_step) & (np.abs(dv) <= MAX_DV) & ok_step
    if sign_m.any() and float((a_raw[sign_m] * dv[sign_m]).sum()) < sign_threshold:
        u3_out = -u3_out
        a_raw = -a_raw

    fast_ok = ((p_mov_cur > 0.85) & (p_mov_nxt > 0.85) & (sd_cur < 2.0) & (sd_nxt < 2.0)
               & (np.abs(dv) <= MAX_DV) & (~stp_step) & (turning < CALM_TURNING) & ok_step)
    if M == L:
        fast_ok[-1] = False
    y_res = np.where(calm_step | hold_step, 0.0, np.where(fast_ok, a_raw - dv, 0.0))
    r_res = np.where(calm_step, 0.03 ** 2,
                     np.where(hold_step, HOLD_ANCHOR_SD ** 2,
                              np.where(fast_ok, 0.25 ** 2 + (ZERO_SD_PER_RAD_S * turning) ** 2, 1e6)))
    q_res = ZERO_WALK ** 2 + (ZERO_WALK_PER_RAD * turn) ** 2
    b_res, p_res = _smooth_walk_var(y_res, r_res, q_res)
    a_sm = a_raw - b_res
    sd_sm = np.sqrt(ACCEL_SD ** 2 + (ACCEL_SD_PER_RAD_S * turning) ** 2 + p_res)

    up_v = g_step / np.maximum(np.linalg.norm(g_step, axis=1, keepdims=True), 1e-9)
    c3 = np.cross(up_v, u3_out)
    lat_raw = ((acc_mid - g_step) * G * c3).sum(axis=1)
    r_lat = np.where(calm_step | hold_step, 0.03 ** 2, 0.25 ** 2 + (ZERO_SD_PER_RAD_S * turning) ** 2)
    lat_a = lat_raw - smooth_walk(lat_raw, r_lat, q_res)
    if return_bias:
        return a_sm, sd_sm, u3_out, lat_a, g_step, b_res
    return a_sm, sd_sm, u3_out, lat_a
