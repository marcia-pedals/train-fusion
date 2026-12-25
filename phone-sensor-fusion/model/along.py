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
           - unsigned axis from the carbody's vibration anisotropy in the gyro frame
             (0.5-1.5 Hz lateral accel sway + 1.0-3.0 Hz longitudinal gyro roll,
             `features/frames.py` `sway_cov_*`, `roll_cov_*`), rotated through curves with
             resting-phone gyro yaw (`dq`);
           - forward sign from the calm-stop departure burst and from braking into calm
             door-chime stops.
  noise  hand accelerations, trusted less the faster the phone is turning (`ACCEL_SD_PER_RAD_S`).

Online (`Live`): runs directly alongside the single forward HMM filter (no shadow blind HMM,
no 24-direction particle filter). Before the axis and sign lock, it emits a stateless
24-direction isotropic ring likelihood factor that still detects departures and braking
magnitudes; once locked, it emits an exact 2-D Gaussian likelihood factor (along-track and
cross-track, with resting-phone centripetal subtraction on curves). Mid-leg along-track
gravity drift is guarded by kinematic speed bounds and a single peak-confirmed fast-cruise
check (`update_cruise`).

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

# Speed changes beyond this (m/s^2) are re-anchor jumps, not train acceleration.
MAX_DV = 1.5

# Turning threshold (rad/s) below which the phone is resting or calmly held (not handled).
CALM_TURNING = 0.25
# Door-chime presence threshold for a 2-second confirmed chime cluster.
CHIME_STRONG = 0.4
# Speed threshold (m/s) for the peak-confirmed fast-cruise gravity check (`update_cruise`).
FAST_V = 12.0

# Stateless isotropic ring directions used for the 2-D likelihood factor before lock.
RING_DIRS = 24
_RING_ANG = np.linspace(0.0, 2.0 * np.pi, RING_DIRS, endpoint=False)
_RING_N = np.c_[np.cos(_RING_ANG), np.sin(_RING_ANG)]  # [24, 2]

# Curves: with a resting phone, gyro yaw rotates `u` and subtracts lateral centripetal force
# `CROSS_GAIN * v * w` (track cant cancels ~15%); sideways acceleration / speed above
# `CROSS_MIN_V` is reported as a yaw rate for the station layer in any phone state.
CROSS_GAIN = 0.85
CROSS_REL_SD = 0.25
CROSS_MIN_V = 10.0
CROSS_MAX_TURN = 0.10


@dataclass
class Along:
    a: np.ndarray  # [T] the reading for the step from frame t to t + 1: speed change, m/s^2
    sd: np.ndarray  # [T] its sd
    used: np.ndarray  # [T] bool: whether the model may use it
    u: np.ndarray  # [T, 2] the train's heading on horizontal()'s basis (unit vectors)
    zero: np.ndarray  # [T, 2] residual zero (kept for interface compatibility)
    gain: np.ndarray  # [T] unit gain where used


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


def _make_basis(up: np.ndarray, ref: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Orthonormal basis `(up, e1, e2)` in 3-D, parallel-transporting `ref` when possible."""
    up = up / max(math.sqrt(float(up @ up)), 1e-12)
    e = None
    if ref is not None:
        cand = ref - float(ref @ up) * up
        cn = math.sqrt(float(cand @ cand))
        if cn > 0.1:
            e = cand / cn
    if e is None:
        cand = _cross3(up, np.array([1.0, 0.0, 0.0]))
        cn = math.sqrt(float(cand @ cand))
        if cn < 0.1:
            cand = _cross3(up, np.array([0.0, 1.0, 0.0]))
            cn = math.sqrt(float(cand @ cand))
        e = cand / cn
    return up, e, _cross3(up, e)


def smooth_walk(y: np.ndarray, r: np.ndarray, q: np.ndarray) -> np.ndarray:
    """[T] a random walk b (steps of variance q[t]) given y[t] = b[t] + noise of variance
    r[t]: its posterior mean given all of y (Kalman filter, then Rauch-Tung-Striebel)."""
    T = len(y)
    if T == 0:
        return np.empty(0)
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


def chime_flags(open_chime: np.ndarray, close_chime: np.ndarray,
                chime_edge: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Causal per-second door-chime flags used by `Live`:
    `(open_ch_2s, close_ch_2s, cc_any, any_chime_20)`."""
    T = len(open_chime)
    oc_hi = open_chime >= CHIME_STRONG
    cc_hi = close_chime >= CHIME_STRONG
    cc_any = close_chime >= chime_edge
    any_chime_20 = (open_chime >= 0.2) | (close_chime >= 0.2)
    open_ch_2s = np.zeros(T, bool)
    close_ch_2s = np.zeros(T, bool)
    if T > 1:
        open_ch_2s[1:] = oc_hi[1:] & oc_hi[:-1]
        close_ch_2s[1:] = cc_hi[1:] & cc_hi[:-1]
    return open_ch_2s, close_ch_2s, cc_any, any_chime_20


def _factor_2d_single(h2: np.ndarray, u_axis: np.ndarray, var_a: float, var_c: float,
                      p_iso: float, c_lat: float, dv_u: np.ndarray, dv_real_idx: np.ndarray,
                      all_dv: bool, eps: float, sd_out2: float) -> np.ndarray:
    """Exact 2-D Gaussian likelihood factor over candidate speed changes `dv_u` once locked."""
    dv = dv_u if all_dv else dv_u[dv_real_idx]
    a_al = -float(h2 @ u_axis)
    a_lat = float(-h2[0] * u_axis[1] + h2[1] * u_axis[0]) + c_lat
    logl = -0.5 * (((a_al - dv) ** 2) / var_a + (a_lat * a_lat) / var_c) - 0.5 * math.log(var_a * var_c)
    vo = p_iso + sd_out2
    logo = -0.5 * float(h2 @ h2) / vo - math.log(vo)
    top = max(float(logl.max()), logo)
    f_use = (1.0 - eps) * np.exp(logl - top) + eps * math.exp(logo - top)
    if all_dv:
        return f_use
    out = np.full(len(dv_u), eps * math.exp(logo - top))
    out[dv_real_idx] = f_use
    return out


def _factor_2d_ring(h2: np.ndarray, var: float, p_iso: float, dv_u: np.ndarray,
                    dv_real_idx: np.ndarray, all_dv: bool, eps: float, sd_out2: float) -> np.ndarray:
    """Stateless 24-direction isotropic ring likelihood factor before axis lock."""
    dv = dv_u if all_dv else dv_u[dv_real_idx]
    yy = float(h2 @ h2)
    yn = _RING_N @ h2
    quad = yy - 2.0 * yn[:, None] * dv[None, :] + (dv * dv)[None, :]
    logl = -0.5 * quad / var - math.log(var)
    vo = p_iso + sd_out2
    logo = -0.5 * yy / vo - math.log(vo)
    top = max(float(logl.max()), logo)
    l_mean = np.exp(logl - top).mean(axis=0)
    lo = math.exp(logo - top)
    f_use = (1.0 - eps) * l_mean + eps * lo
    if all_dv:
        return f_use
    out = np.full(len(dv_u), eps * lo)
    out[dv_real_idx] = f_use
    return out


class Live:
    """Causal pure-IMU vibration-axis + door-chime gravity calibrator."""

    def __init__(self, dv: np.ndarray, first_acc: np.ndarray, outlier: tuple[float, float]):
        self.dv = np.asarray(dv, float)
        self.real_idx = np.flatnonzero(np.abs(self.dv) <= MAX_DV)
        self.eps = float(outlier[0])
        self.sd_out2 = float(outlier[1]) ** 2

        self.g_hat = first_acc.astype(float).copy()
        self.g_pinned = False
        self.P = ZERO_START_SD ** 2
        self.P_lat = ZERO_START_SD ** 2
        self.up, self.e1, self.e2 = _make_basis(self.g_hat)

        self.nem = np.zeros(2)
        self.nem_w = 0.0
        self.u_nem: np.ndarray | None = None
        self.s_score = 0.0
        self.early_vec = np.zeros(2)

        self.in_stop = False
        self.door_open_armed = False
        self.door_open_s = 0
        self.since_stop = 999
        self.dep_burst_s = 0
        self.dep_consec = 0
        self.saw_fast_since_stop = False
        self.seen_first_stop = False
        self.n_chime_stops = 0
        self.calm_stop_acc: list[np.ndarray] = []
        self.recent_acc: list[np.ndarray] = []

        self.prev_stop_g: np.ndarray | None = None
        self.prev_stop_t: int | None = None
        self.leg_turn_sum = 0.0
        self.drift_rate = np.zeros(3)
        self.v_imu = 0.0

        self.y = np.zeros(2)
        self.locked = False
        self.is_stop = False
        self._last_u2: np.ndarray | None = None
        self._last_u3: np.ndarray | None = None
        self._last_a = 0.0

    def copy(self) -> Live:
        c = object.__new__(Live)
        c.dv, c.real_idx = self.dv, self.real_idx
        c.eps, c.sd_out2 = self.eps, self.sd_out2
        c.g_hat = self.g_hat.copy()
        c.g_pinned = self.g_pinned
        c.P = self.P
        c.P_lat = self.P_lat
        c.up = self.up.copy()
        c.e1 = self.e1.copy()
        c.e2 = self.e2.copy()
        c.nem = self.nem.copy()
        c.nem_w = self.nem_w
        c.u_nem = None if self.u_nem is None else self.u_nem.copy()
        c.s_score = self.s_score
        c.early_vec = self.early_vec.copy()
        c.in_stop = self.in_stop
        c.door_open_armed = self.door_open_armed
        c.door_open_s = self.door_open_s
        c.since_stop = self.since_stop
        c.dep_burst_s = self.dep_burst_s
        c.dep_consec = self.dep_consec
        c.saw_fast_since_stop = self.saw_fast_since_stop
        c.seen_first_stop = self.seen_first_stop
        c.n_chime_stops = self.n_chime_stops
        c.calm_stop_acc = [x.copy() for x in self.calm_stop_acc]
        c.recent_acc = [x.copy() for x in self.recent_acc]
        c.prev_stop_g = None if self.prev_stop_g is None else self.prev_stop_g.copy()
        c.prev_stop_t = self.prev_stop_t
        c.leg_turn_sum = self.leg_turn_sum
        c.drift_rate = self.drift_rate.copy()
        c.v_imu = self.v_imu
        c.y = self.y.copy()
        c.locked = self.locked
        c.is_stop = self.is_stop
        c._last_u2 = None if self._last_u2 is None else self._last_u2.copy()
        c._last_u3 = None if self._last_u3 is None else self._last_u3.copy()
        c._last_a = self._last_a
        return c

    @property
    def u(self) -> tuple[np.ndarray, bool]:
        if self._last_u2 is None:
            return np.array([1.0, 0.0]), False
        return self._last_u2, self.locked

    @property
    def u_frame(self) -> np.ndarray:
        """[3] unit heading vector in the gyro frame (nan before axis+sign are known)."""
        if self._last_u3 is None:
            return np.full(3, np.nan)
        return self._last_u3

    @property
    def u_nem_frame(self) -> np.ndarray:
        """[3] unsigned vibration axis in the gyro frame (nan if not yet formed)."""
        if self.u_nem is None:
            return np.full(3, np.nan)
        return self.u_nem[0] * self.e1 + self.u_nem[1] * self.e2

    def reset_for_boarding(self) -> None:
        """Clear pre-boarding axis/sign state while retaining platform gravity `(g_hat, P)`."""
        self.seen_first_stop = True
        self.nem[:] = 0.0
        self.nem_w = 0.0
        self.u_nem = None
        self.s_score = 0.0
        self.early_vec[:] = 0.0
        self.v_imu = 0.0
        self.dep_burst_s = 0
        self.dep_consec = 0
        self.saw_fast_since_stop = False
        self.leg_turn_sum = 0.0

    def step(self, t: int, acc_mid: np.ndarray, acc_cur: np.ndarray,
             sway_cov: np.ndarray, roll_cov: np.ndarray,
             turning: float, turn: float, pstate_cur: int, pstate_prev: int,
             dq: np.ndarray | None, open_ch_2s: bool, close_ch_2s: bool,
             cc_any: bool, any_chime_t: bool, seen_chime_ever: bool,
             v_t: float, p_mov: float, all_dv: bool = True) -> tuple[np.ndarray, float]:
        """Advance one step t -> t + 1 and return `(factor [D], yaw_cross_num)`."""
        if (any_chime_t or seen_chime_ever) and not self.seen_first_stop:
            self.reset_for_boarding()

        sw_3d = math.sqrt(max(float(np.trace(sway_cov)), 0.0))
        not_fast_sway = (pstate_cur != 0) or (sw_3d < 0.020)
        is_chime_stop = False
        if open_ch_2s and not_fast_sway:
            self.door_open_armed = True
            self.door_open_s = 0
            is_chime_stop = True
        elif close_ch_2s and not_fast_sway:
            self.door_open_armed = False
            self.door_open_s = 0
            is_chime_stop = True
        elif self.door_open_armed and cc_any and not_fast_sway and p_mov <= 0.35:
            self.door_open_armed = False
            self.door_open_s = 0
            is_chime_stop = True
        elif self.door_open_armed:
            self.door_open_s += 1
            if pstate_cur == 0:
                stay = (sw_3d < 0.015) and (self.door_open_s < 180)
            elif pstate_cur == 1:
                stay = (sw_3d < 0.045) and (self.door_open_s < 40)
            else:
                stay = self.door_open_s < 28
            if stay and p_mov <= 0.35:
                is_chime_stop = True
            else:
                self.door_open_armed = False

        # 1. Rotate axis accumulators with resting-phone curve yaw
        turn_u = 0.0
        if dq is not None and pstate_prev == 0 and pstate_cur == 0:
            e1_then = _quat_rot1(dq, self.e1)
            tu = math.atan2(float(e1_then @ self.e2), float(e1_then @ self.e1))
            if abs(tu) < CROSS_MAX_TURN:
                turn_u = tu
        if turn_u != 0.0:
            c2, s2 = math.cos(2.0 * turn_u), math.sin(2.0 * turn_u)
            self.nem = np.array([c2 * self.nem[0] - s2 * self.nem[1], s2 * self.nem[0] + c2 * self.nem[1]])
            c1, s1 = math.cos(turn_u), math.sin(turn_u)
            if self.u_nem is not None:
                self.u_nem = np.array([c1 * self.u_nem[0] - s1 * self.u_nem[1], s1 * self.u_nem[0] + c1 * self.u_nem[1]])
            self.early_vec = np.array([c1 * self.early_vec[0] - s1 * self.early_vec[1],
                                       s1 * self.early_vec[0] + c1 * self.early_vec[1]])

        calm = turning < CALM_TURNING

        # Held-phone stop-to-stop drift compensation (off while resting)
        if pstate_cur > 0 and self.g_pinned and (not is_chime_stop):
            self.g_hat = self.g_hat + self.drift_rate

        # 2. Pin gravity on door-chime stops; track platform gravity before first chime
        if is_chime_stop:
            if not self.in_stop:
                self.in_stop = True
                self.calm_stop_acc = []
                if not self.seen_first_stop:
                    self.reset_for_boarding()
                self.n_chime_stops += 1
            r_base = 0.03 if pstate_cur == 0 else 0.07
            r_pin = r_base ** 2 + (ZERO_SD_PER_RAD_S * turning) ** 2
            k_pin = self.P / (self.P + r_pin)
            if calm:
                self.calm_stop_acc.append(acc_cur)
                n_c = len(self.calm_stop_acc)
                if n_c <= 5:
                    self.g_hat = np.mean(self.calm_stop_acc, axis=0)
                    self.P = max(r_pin / min(n_c, 5), 0.015 ** 2)
                else:
                    self.g_hat = 0.8 * self.g_hat + 0.2 * acc_cur
                    self.P = max((1.0 - k_pin) * self.P, 0.015 ** 2)
                self.P_lat = self.P
                self.v_imu = 0.0
                self.g_pinned = True
                self.leg_turn_sum = 0.0
                # Braking into a calm stop points along +u (deceleration pulls forward)
                if n_c == 3 and len(self.recent_acc) >= 5:
                    b_raw = (np.mean(self.recent_acc[-10:-1], axis=0) - self.g_hat) * G
                    b2 = np.array([float(b_raw @ self.e1), float(b_raw @ self.e2)])
                    if math.hypot(b2[0], b2[1]) > 0.2:
                        if pstate_cur == 0 and float(self.early_vec @ b2) < 0.0:
                            self.early_vec = 2.0 * b2
                        else:
                            self.early_vec += b2
                        if self.u_nem is not None:
                            w_b2 = 5.0 if pstate_cur == 0 else 3.0
                            self.s_score += w_b2 * float(b2 @ self.u_nem)
            else:
                self.g_hat = self.g_hat + k_pin * (acc_cur - self.g_hat)
                self.P = max((1.0 - k_pin) * self.P, 0.08 ** 2)
                self.P_lat = self.P
                self.v_imu = 0.0
            self.since_stop = 0
            self.dep_burst_s = 0
            self.dep_consec = 0
            self.saw_fast_since_stop = False
        else:
            if self.in_stop:
                self.in_stop = False
                if len(self.calm_stop_acc) >= 3:
                    cur_stop_g = np.mean(self.calm_stop_acc, axis=0)
                    if self.prev_stop_g is not None and (t - self.prev_stop_t) >= 40 and self.leg_turn_sum < 4.0:
                        obs_rate = (cur_stop_g - self.prev_stop_g) / (t - self.prev_stop_t)
                        if math.sqrt(float(obs_rate @ obs_rate)) * G < 0.006 and pstate_cur > 0:
                            self.drift_rate = 0.65 * self.drift_rate + 0.35 * obs_rate
                    self.prev_stop_g = cur_stop_g
                    self.prev_stop_t = t
                    self.leg_turn_sum = 0.0
                self.recent_acc = []
            if not self.seen_first_stop:
                r_pre = 0.22 ** 2 + (ZERO_SD_PER_RAD_S * turning) ** 2
                k_pre = self.P / (self.P + r_pre)
                self.g_hat = self.g_hat + k_pre * (acc_cur - self.g_hat)
                p_floor = 0.14 ** 2 if calm else 0.18 ** 2
                self.P = max((1.0 - k_pre) * self.P, p_floor)
                self.P_lat = self.P
            self.since_stop += 1
            self.leg_turn_sum += turn
            if calm:
                self.recent_acc.append(acc_cur)
                if len(self.recent_acc) > 15:
                    self.recent_acc.pop(0)

        old_e1 = self.e1
        self.up, self.e1, self.e2 = _make_basis(self.g_hat, ref=old_e1)

        d3_cur = (acc_cur - self.g_hat) * G
        h2_cur = np.array([float(d3_cur @ self.e1), float(d3_cur @ self.e2)])
        d3_mid = (acc_mid - self.g_hat) * G
        h2_mid = np.array([float(d3_mid @ self.e1), float(d3_mid @ self.e2)])

        # 3. Pure-IMU nematic vibration axis + calm-stop departure sign
        sway_moving = False
        dep_started_now = False
        if self.seen_first_stop and (not is_chime_stop) and calm:
            B = np.stack([self.e1, self.e2], axis=0)
            Ca = B @ sway_cov @ B.T
            Cg = B @ roll_cov @ B.T
            ta = float(Ca[0, 0] + Ca[1, 1])
            tg = float(Cg[0, 0] + Cg[1, 1])
            sway_moving = math.sqrt(max(ta, 0.0)) > (0.015 if pstate_cur == 0 else 0.035)
            roll_moving = (pstate_cur == 0) and (math.sqrt(max(tg, 0.0)) > 0.0008)

            if (sway_moving or roll_moving) and p_mov > 0.5 and v_t >= 5.0 and self.since_stop > 6:
                decay = 0.996 if pstate_cur == 0 else 0.985
                self.nem *= decay
                self.nem_w *= decay
                if sway_moving and (self.dep_burst_s == 0 or self.dep_burst_s > 8):
                    qa = np.array([-(Ca[0, 0] - Ca[1, 1]), -2.0 * Ca[0, 1]]) / ta
                    wa = 1.0 if pstate_cur == 0 else 0.7
                    self.nem += wa * qa
                    self.nem_w += wa
                if roll_moving:
                    qg = np.array([(Cg[0, 0] - Cg[1, 1]), 2.0 * Cg[0, 1]]) / tg
                    self.nem += 0.6 * qg
                    self.nem_w += 0.6

            nem_norm = math.hypot(float(self.nem[0]), float(self.nem[1]))
            nem_coh = 0.08 if self.u_nem is not None else 0.15
            if self.nem_w > 4.0 and nem_norm / self.nem_w > nem_coh:
                ang2 = 0.5 * math.atan2(float(self.nem[1]), float(self.nem[0]))
                cand = np.array([math.cos(ang2), math.sin(ang2)])
                if self.u_nem is not None:
                    if float(cand @ self.u_nem) < 0.0:
                        cand = -cand
                elif math.hypot(float(self.early_vec[0]), float(self.early_vec[1])) > 0.3:
                    if float(cand @ self.early_vec) < 0.0:
                        cand = -cand
                    self.s_score += float(cand @ self.early_vec)
                self.u_nem = cand

            if v_t >= FAST_V:
                self.saw_fast_since_stop = True

            # Calm-stop departure burst: accelerating away from a freshly pinned stop pulls -u
            p_sd = math.sqrt(self.P)
            dep_thresh = max(0.35, 3.0 * p_sd)
            if (self.g_pinned and self.P < 0.06 ** 2 and self.leg_turn_sum < 0.4
                    and pstate_cur <= 1 and turning < 0.15
                    and p_mov > 0.10 and (not self.saw_fast_since_stop)
                    and (1 <= self.since_stop <= 90) and self.dep_burst_s <= 12):
                h_mag = math.hypot(float(h2_cur[0]), float(h2_cur[1]))
                if self.dep_burst_s > 0:
                    if h_mag > max(0.25, 2.2 * p_sd):
                        w_dep = 1.0 if pstate_cur == 0 else 0.6
                        self.early_vec += w_dep * (-h2_cur)
                        if self.u_nem is not None:
                            self.s_score += w_dep * float((-h2_cur) @ self.u_nem)
                else:
                    if h_mag > dep_thresh:
                        self.dep_consec += 1
                        if self.dep_consec >= 2:
                            self.dep_burst_s = 1
                            dep_started_now = True
                            w_dep = 1.0 if pstate_cur == 0 else 0.6
                            self.early_vec += w_dep * (-h2_cur)
                            if self.u_nem is not None:
                                self.s_score += w_dep * float((-h2_cur) @ self.u_nem)
                    else:
                        self.dep_consec = 0

        if (not is_chime_stop) and self.dep_burst_s > 0 and not dep_started_now:
            self.dep_burst_s += 1

        if pstate_cur > 0 and (not is_chime_stop) and p_mov > 0.5:
            self.early_vec *= 0.992
            self.s_score *= 0.998
        ev_norm = math.hypot(float(self.early_vec[0]), float(self.early_vec[1]))
        if ev_norm > 6.0:
            self.early_vec *= 6.0 / ev_norm
            ev_norm = 6.0
        self.s_score = float(np.clip(self.s_score, -6.0, 6.0))

        # 4. Combine vibration axis and departure/braking vector into signed heading u
        has_g = self.g_pinned or (self.P < 0.25 ** 2 and self.n_chime_stops >= 1)
        if self.u_nem is not None and abs(self.s_score) > 0.3:
            u_signed = self.u_nem if self.s_score > 0.0 else -self.u_nem
            w_nem_eff = self.nem_w * (1.0 if pstate_cur == 0 else 0.08)
            if ev_norm > 0.5 and float(self.early_vec @ u_signed) > 0.0:
                u_blend = w_nem_eff * u_signed + self.early_vec
                u_axis = u_blend / max(math.hypot(float(u_blend[0]), float(u_blend[1])), 1e-9)
            else:
                u_axis = u_signed
            u_known = True
            locked = has_g
        elif ev_norm > 0.5:
            u_axis = self.early_vec / ev_norm
            u_known = True
            locked = has_g
        else:
            u_axis = np.array([1.0, 0.0])
            u_known = False
            locked = False

        if not (is_chime_stop and calm):
            walk_base = ZERO_WALK if pstate_cur == 0 else ZERO_WALK_HELD
            walk = walk_base ** 2 + (ZERO_WALK_PER_RAD * turn) ** 2
            self.P = min(self.P + walk, ZERO_START_SD ** 2)
            self.P_lat = min(self.P_lat + walk, ZERO_START_SD ** 2)

        a_along = -float(h2_mid @ u_axis)
        u3 = u_axis[0] * self.e1 + u_axis[1] * self.e2
        c_axis = np.array([-u_axis[1], u_axis[0]])
        c3 = c_axis[0] * self.e1 + c_axis[1] * self.e2
        lat_val = float(h2_mid @ c_axis)

        yaw_cross_num = lat_val if (locked and self.P_lat < 0.25 ** 2) else np.nan

        # 5. Cross-track 1-D gravity tracking on straight track (keeps lateral zero honest)
        if u_known and (not is_chime_stop) and turning < 0.40 and abs(turn_u) < 0.003:
            r_lat = 0.32 ** 2 + (ZERO_SD_PER_RAD_S * turning) ** 2
            k_lat = self.P_lat / (self.P_lat + r_lat)
            step_lat = k_lat * float(np.clip(lat_val, -0.4, 0.4))
            self.g_hat = self.g_hat + (step_lat / G) * c3
            if abs(lat_val) <= 0.4:
                self.P_lat = max((1.0 - k_lat) * self.P_lat, 0.03 ** 2)

        # 6. Kinematic speed-bound guard (bleed-restore along-track tilt drift if v_imu leaves [-4/-8, 44])
        if locked and not is_chime_stop:
            self.v_imu += a_along
            over = self.v_imu - 44.0 if self.v_imu > 44.0 else 0.0
            under = self.v_imu + (4.0 if sway_moving else 8.0)
            under = under if under < 0.0 else 0.0
            if over > 0.0 or under < 0.0:
                self.P = max(self.P, 0.35 ** 2)
                excess = over if over > 0.0 else under
                step_g = -float(np.clip(0.015 * excess, -0.08, 0.08))
                self.g_hat = self.g_hat + (step_g / G) * u3
                self.v_imu -= 0.05 * excess

        # 7. 2-D likelihood factor over candidate speed changes
        var_l = ACCEL_SD ** 2 + (ACCEL_SD_PER_RAD_S * turning) ** 2
        p_iso = 0.5 * (self.P + self.P_lat)
        if locked:
            c_lat = CROSS_GAIN * v_t * turn_u if turn_u != 0.0 else 0.0
            var_curve = (CROSS_REL_SD * v_t * turn_u) ** 2 if turn_u != 0.0 else 0.0
            lat_slack = (0.08 if pstate_cur == 0 else 0.25) ** 2
            factor = _factor_2d_single(
                h2_mid, u_axis, var_l + self.P, var_l + self.P_lat + var_curve + lat_slack,
                p_iso, c_lat, self.dv, self.real_idx, all_dv, self.eps, self.sd_out2,
            )
        else:
            factor = _factor_2d_ring(
                h2_mid, var_l + p_iso, p_iso, self.dv, self.real_idx, all_dv, self.eps, self.sd_out2,
            )

        self.y = h2_mid
        self.locked = locked
        self.is_stop = is_chime_stop
        self._last_u2 = u_axis.copy() if u_known else None
        self._last_u3 = u3 if u_known else None
        self._last_a = a_along
        return factor, yaw_cross_num

    def update_cruise(self, al_t: np.ndarray, al_no_acc: np.ndarray | None,
                      b_n: np.ndarray, turning: float, fast_mask: np.ndarray,
                      V: np.ndarray, n_stopped: int) -> None:
        """Peak-confirmed fast-cruise 1-D along-track gravity update.
        Runs only when locked, calm, fast (`P(v >= FAST_V) >= 0.9`), and the non-accel
        emissions show a clear spectral peak near the current speed."""
        if self.is_stop or (not self.locked) or turning >= CALM_TURNING or self._last_u3 is None or al_no_acc is None:
            return
        if float(al_t[fast_mask].sum()) < 0.9 or float(al_no_acc[fast_mask].sum()) < 0.9:
            return
        v_t = float(al_t @ V)
        v_n = float(al_no_acc @ V)
        dv_hmm = v_n - v_t
        if abs(dv_hmm) > MAX_DV:
            return
        sd_t = math.sqrt(max(float(al_t @ (V * V)) - v_t * v_t, 0.0))
        sd_n = math.sqrt(max(float(al_no_acc @ (V * V)) - v_n * v_n, 0.0))
        if sd_t > 2.0 or sd_n > 2.0:
            return
        b_mov = b_n[n_stopped:]
        i_peak = int(np.argmax(b_mov))
        b_max = float(b_mov[i_peak])
        if b_max <= 0.0:
            return
        b_med = float(np.median(b_mov))
        v_peak = float(V[n_stopped + i_peak])
        if not (b_max >= 3.0 * b_med and abs(v_peak - v_t) <= 3.0):
            return
        err = dv_hmm - self._last_a
        r_obs = 0.22 ** 2 + (ZERO_SD_PER_RAD_S * turning) ** 2
        k = self.P / (self.P + r_obs)
        step_g = k * float(np.clip(err, -0.6, 0.6))
        self.g_hat = self.g_hat + (step_g / G) * self._last_u3
        if abs(err) <= 0.6:
            self.P = max((1.0 - k) * self.P, 0.03 ** 2)
            self.g_pinned = True
            if self.P < 0.25 ** 2:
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


def smooth_along(acc: np.ndarray, turning_1s: np.ndarray, turning: np.ndarray,
                 turn: np.ndarray, is_stop: np.ndarray, u3: np.ndarray,
                 v: np.ndarray, v_sd: np.ndarray, p_mov: np.ndarray,
                 ok: np.ndarray | None = None, *,
                 sign_threshold: float = 0.0, per_leg_flip: bool = False,
                 up_override: np.ndarray | None = None
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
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

    Returns `(a_smooth [M], sd_smooth [M], u3_signed [M, 3], lat_a [M])`.
    """
    L = len(acc)
    M = len(u3)
    ok_l = np.ones(L, bool) if ok is None else ok
    calm_stp = is_stop & (turning_1s < CALM_TURNING) & ok_l
    if calm_stp.sum() < 2:
        r_g = np.where(is_stop & ok_l, (0.07 / G) ** 2 + (ZERO_SD_PER_RAD_S * turning_1s / G) ** 2, 1e6)
    else:
        r_g = np.where(calm_stp, (0.03 / G) ** 2 + (0.2 * turning_1s / G) ** 2, 1e6)
    turn_l = turn if len(turn) == L else np.r_[turn, 0.0]
    q_g = (ZERO_WALK / G) ** 2 + (ZERO_WALK_PER_RAD * turn_l / G) ** 2
    g_sm = np.stack([smooth_walk(acc[:, k], r_g, q_g) for k in range(3)], axis=1)

    if M == L:
        acc_mid = np.r_[(acc[:-1] + acc[1:]) * 0.5, acc[-1:]]
        g_step = g_sm
        dv = np.r_[np.diff(v), 0.0]
        p_mov_cur, p_mov_nxt = p_mov, np.r_[p_mov[1:], 0.0]
        sd_cur, sd_nxt = v_sd, np.r_[v_sd[1:], 99.0]
        stp_step, calm_step, ok_step = is_stop, calm_stp, ok_l
    else:
        acc_mid = (acc[:-1] + acc[1:]) * 0.5
        g_step = g_sm[:-1]
        dv = np.diff(v)
        p_mov_cur, p_mov_nxt = p_mov[:-1], p_mov[1:]
        sd_cur, sd_nxt = v_sd[:-1], v_sd[1:]
        stp_step, calm_step, ok_step = is_stop[:-1], calm_stp[:-1], ok_l[:-1]

    u3_out = u3.copy()
    a_raw = -((acc_mid - g_step) * G * u3_out).sum(axis=1)

    sign_m = (p_mov_cur > 0.7) & (turning < CALM_TURNING) & (~stp_step) & (np.abs(dv) <= MAX_DV) & ok_step
    if sign_m.any():
        if float((a_raw[sign_m] * dv[sign_m]).sum()) < sign_threshold:
            u3_out = -u3_out
            a_raw = -a_raw
        if per_leg_flip:
            stop_edges = np.flatnonzero(np.diff(calm_stp.astype(int)) == 1)
            segs = np.r_[0, stop_edges, M]
            for s0, s1 in zip(segs[:-1], segs[1:]):
                sm = sign_m[s0:s1]
                if sm.sum() >= 20:
                    d_seg = dv[s0:s1][sm]
                    a_seg = a_raw[s0:s1][sm]
                    d2 = float((d_seg * d_seg).sum())
                    if d2 > 5.0 and float((a_seg * d_seg).sum()) < -0.5 * d2:
                        u3_out[s0:s1] = -u3_out[s0:s1]
                        a_raw[s0:s1] = -a_raw[s0:s1]

    fast_ok = ((p_mov_cur > 0.85) & (p_mov_nxt > 0.85) & (sd_cur < 2.0) & (sd_nxt < 2.0)
               & (np.abs(dv) <= MAX_DV) & (~stp_step) & (turning < CALM_TURNING) & ok_step)
    if M == L:
        fast_ok[-1] = False
    y_res = np.where(calm_step, 0.0, np.where(fast_ok, a_raw - dv, 0.0))
    r_res = np.where(calm_step, 0.03 ** 2,
                     np.where(fast_ok, 0.25 ** 2 + (ZERO_SD_PER_RAD_S * turning) ** 2, 1e6))
    q_res = ZERO_WALK ** 2 + (ZERO_WALK_PER_RAD * turn) ** 2
    b_res = smooth_walk(y_res, r_res, q_res)
    a_sm = a_raw - b_res
    sd_sm = np.hypot(ACCEL_SD, ACCEL_SD_PER_RAD_S * turning)

    up_v = (g_step / np.maximum(np.linalg.norm(g_step, axis=1, keepdims=True), 1e-9)
            if up_override is None else up_override)
    c3 = np.cross(up_v, u3_out)
    lat_raw = ((acc_mid - g_step) * G * c3).sum(axis=1)
    r_lat = np.where(calm_step, 0.03 ** 2, 0.25 ** 2 + (ZERO_SD_PER_RAD_S * turning) ** 2)
    lat_a = lat_raw - smooth_walk(lat_raw, r_lat, q_res)
    return a_sm, sd_sm, u3_out, lat_a
