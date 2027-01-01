"""10 Hz stop-event filter, fixed-lag smoother, and full-ride smoother.

Detects the six stop-cycle events at 10 Hz resolution (0.1 s bins):
  wheel_stop   (t_arrive)     train comes to a stand (MOVING -> STOPPED)
  open_start   (t_open)       door-open chime begins
  open_end     (t_open_end)   door-open chime ends
  close_start  (t_close)      door-close chime begins
  close_end    (t_close_end)  door-close chime ends
  wheel_start  (t_depart)     train pulls away (STOPPED -> MOVING)

Coupled to the main 1 Hz HMM (`model/infer.py`):
  - Reuses the 1 Hz gyro frame, tracked gravity `g_frame` & travel direction `u_frame`
    (strictly causal `res.live[t-1]` for filter / fixed-lag smoother, falling back to
    horizontal acceleration magnitude `|a_horiz|` before axis lock on Leg 1; smoothed
    `res.along` for the full-ride smoother), causal/smoothed rumble gain offset, and
    high-speed / stopped context from `res.alpha_now[t-1]` (causal) / `res.gamma[t]` (smooth).
  - Exact 38-state phase-structured discrete HMM with a time-invariant transition matrix:
    models braking release (`MOV_BRAKE -> BRAKE_END -> PRE_RECOIL`), the ~2 s pre-open wait,
    closed-door stops & signal holds (`PRE_HOLD`), the ~6 s open chime, the 2-part + gap
    ~8.3 s close chime (6-phase Part 1 -> 2-phase neutral gap -> 4-phase Part 2), door
    reopenings (`CLOSE_* / POST_* -> OPEN_CH_0`), the ~4.5 s post-close interlock wait,
    and the initial traction ramp (`LAUNCH_0 -> LAUNCH_1 -> MOV_ACCEL`).

    python -m model.stop_events [--folds 10] [--lags 1.0,2.0,3.0] [--jobs N]
    python -m model.stop_events --final     # fit on everything, into params/all.json ("stop_events")
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import pickle

import numpy as np

from common import parallel, paths
from features import comb, frames, frames10hz, phone_state
from labels import load as label_load
from labels.frames import CLOSE_CHIME, MOVING, OPEN, OPEN_CHIME, POST, PRE, UNKNOWN, FrameLabels, frame_labels
from model import along, infer as infer1hz, states as states1hz

DT = frames10hz.DT  # 0.1 s
HZ = frames10hz.HZ  # 10

# 38-state phase-structured stop-cycle HMM
(
    MOV_CRUISE, MOV_SLOW, MOV_BRAKE, BRAKE_END, LAUNCH_0, LAUNCH_1, MOV_ACCEL,
    PRE_RECOIL, PRE_0, PRE_1, PRE_2, PRE_HOLD,
    OPEN_CH_0, OPEN_CH_1, OPEN_CH_2, OPEN_CH_3, OPEN_CH_4, OPEN_CH_5,
    OPEN_MIN, OPEN_WAIT,
    CLOSE_1_0, CLOSE_1_1, CLOSE_1_2, CLOSE_1_3, CLOSE_1_4, CLOSE_1_5,
    CLOSE_GAP_0, CLOSE_GAP_1,
    CLOSE_2_0, CLOSE_2_1, CLOSE_2_2, CLOSE_2_3,
    POST_0, POST_1, POST_2, POST_3, POST_WAIT,
    _N_STATES_SENTINEL,
) = range(38)
N_STATES = _N_STATES_SENTINEL  # 37 states

STATE_NAMES = (
    "MOV_CRUISE", "MOV_SLOW", "MOV_BRAKE", "BRAKE_END", "LAUNCH_0", "LAUNCH_1", "MOV_ACCEL",
    "PRE_RECOIL", "PRE_0", "PRE_1", "PRE_2", "PRE_HOLD",
    "OPEN_CH_0", "OPEN_CH_1", "OPEN_CH_2", "OPEN_CH_3", "OPEN_CH_4", "OPEN_CH_5",
    "OPEN_MIN", "OPEN_WAIT",
    "CLOSE_1_0", "CLOSE_1_1", "CLOSE_1_2", "CLOSE_1_3", "CLOSE_1_4", "CLOSE_1_5",
    "CLOSE_GAP_0", "CLOSE_GAP_1",
    "CLOSE_2_0", "CLOSE_2_1", "CLOSE_2_2", "CLOSE_2_3",
    "POST_0", "POST_1", "POST_2", "POST_3", "POST_WAIT",
)
assert len(STATE_NAMES) == N_STATES

# Macro-mode (labels.frames order: 0 MOVING, 1 PRE, 2 OPEN_CHIME, 3 OPEN, 4 CLOSE_CHIME, 5 POST)
STATE_MODE = np.array([
    MOVING, MOVING, MOVING, MOVING, MOVING, MOVING, MOVING,
    PRE, PRE, PRE, PRE, PRE,
    OPEN_CHIME, OPEN_CHIME, OPEN_CHIME, OPEN_CHIME, OPEN_CHIME, OPEN_CHIME,
    OPEN, OPEN,
    CLOSE_CHIME, CLOSE_CHIME, CLOSE_CHIME, CLOSE_CHIME, CLOSE_CHIME, CLOSE_CHIME,
    CLOSE_CHIME, CLOSE_CHIME,
    CLOSE_CHIME, CLOSE_CHIME, CLOSE_CHIME, CLOSE_CHIME,
    POST, POST, POST, POST, POST,
], dtype=np.int8)

IS_MOVING = STATE_MODE == MOVING
IS_STOPPED = ~IS_MOVING
OPEN_CH_STATES = np.arange(OPEN_CH_0, OPEN_CH_5 + 1)
CLOSE_1_STATES = np.arange(CLOSE_1_0, CLOSE_1_5 + 1)
CLOSE_GAP_STATES = np.array([CLOSE_GAP_0, CLOSE_GAP_1])
CLOSE_2_STATES = np.arange(CLOSE_2_0, CLOSE_2_3 + 1)
CLOSE_CH_STATES = np.arange(CLOSE_1_0, CLOSE_2_3 + 1)
PRE_STATES = np.arange(PRE_RECOIL, PRE_HOLD + 1)
POST_STATES = np.arange(POST_0, POST_WAIT + 1)
OPEN_STATES = np.array([OPEN_MIN, OPEN_WAIT])

# High-speed veto (`v >= V_FAST`) applies to PRE/OPEN/POST/MOV_SLOW/LAUNCH/BRAKE_END/CLOSE_GAP;
# active door chimes get only a gentler high-speed penalty (`v >= V_CHIME_FAST`) so a genuine
# chime (+2.5..+4/tick) still breaks through if 1 Hz speed lags, while smooth cruising cannot.
FAST_VETOED = np.zeros(N_STATES, bool)
FAST_VETOED[[MOV_SLOW, BRAKE_END, LAUNCH_0, LAUNCH_1,
             PRE_RECOIL, PRE_0, PRE_1, PRE_2, PRE_HOLD,
             OPEN_MIN, OPEN_WAIT,
             CLOSE_GAP_0, CLOSE_GAP_1,
             POST_0, POST_1, POST_2, POST_3, POST_WAIT]] = True
CHIME_FAST_VETOED = np.zeros(N_STATES, bool)
CHIME_FAST_VETOED[OPEN_CH_STATES] = True
CHIME_FAST_VETOED[CLOSE_1_STATES] = True
CHIME_FAST_VETOED[CLOSE_2_STATES] = True

# Stopped-context gentle penalty applies to CRUISE/SLOW only (NEVER to LAUNCH/ACCEL or BRAKE/BRAKE_END,
# so 1 Hz smoother's ~0.3 s early stop quantization cannot pull 10 Hz wheel_stop early!)
STOP_CTX_PENALIZED = np.array([MOV_CRUISE, MOV_SLOW])

# Event names in stop-cycle order
EVENT_NAMES = ("wheel_stop", "open_start", "open_end", "close_start", "close_end", "wheel_start")

# Feature binning edges for 10 Hz chime likelihood tables (dB)
OPEN_P1_EDGES = np.array([10.0, 13.0, 16.0, 20.0, 25.0, 30.0])
OPEN_P2_EDGES = np.array([7.0, 9.5, 12.0, 15.0, 20.0, 25.0])
CLOSE_P1_EDGES = np.array([10.0, 14.0, 18.0, 24.0, 30.0])
CLOSE_P2_EDGES = np.array([7.5, 10.5, 14.0, 20.0])
CLOSE_FUND_EDGES = np.array([6.0, 10.0, 15.0])

# Emission calibration weights (accounting for 10 Hz autocorrelation)
W_OPEN_CHIME = 0.50
W_CLOSE_CHIME = 0.50
W_ACCEL = 0.35
W_DA = 0.32
W_HMAG = 0.28
W_VIB = 0.14
W_SWAY = 0.14
W_RUMBLE = 0.08
W_FAST_VETO = 0.65
W_CHIME_FAST = 0.14
W_STOP_CTX = 0.28

V_FAST = 3.5  # m/s: 1 Hz speed above which train cannot be standing (zero lag: reached >3 s before stop)
V_CHIME_FAST = 6.0  # m/s: gentler speed penalty on active chimes to block smooth-cruise false positives
ACCEL_TURN_GATE = 0.35  # rad/s: above this (actively walking/handling), ignore accel for stop timing
ACCEL_OUTLIER_EPS = 0.05
ACCEL_OUTLIER_SD = 1.0
LEVEL_OUTLIER_EPS = 0.10
LEVEL_OUTLIER_FLOOR = 0.10

# Acceleration emission groups (fitted from training folds)
ACCEL_GROUPS = ("cruise", "slow", "brake", "brake_end", "launch0", "launch1", "accel", "recoil", "stopped")
STATE_ACCEL_GROUP = np.array([
    0, 1, 2, 3, 4, 5, 6,
    7, 8, 8, 8, 8,
    8, 8, 8, 8, 8, 8,
    8, 8,
    8, 8, 8, 8, 8, 8,
    8, 8,
    8, 8, 8, 8,
    8, 8, 8, 8, 8,
], dtype=np.int8)

# Level (vib / sway / rumble) emission groups
LEVEL_GROUPS = ("moving", "slow", "launch", "recoil", "closed", "open")
STATE_LEVEL_GROUP = np.array([
    0, 1, 0, 3, 2, 2, 0,
    3, 4, 4, 4, 4,
    5, 5, 5, 5, 5, 5,
    5, 5,
    5, 5, 5, 5, 5, 5,
    5, 5,
    5, 5, 5, 5,
    4, 4, 4, 4, 4,
], dtype=np.int8)


@dataclass
class DetectedEvent:
    kind: str       # one of EVENT_NAMES
    t_est: float    # estimated event timestamp (s)
    t_detect: float # causal time at which the event is emitted (s; == t_est for offline smoother)
    prob: float = 1.0


@dataclass
class StopEventsResult:
    alpha: np.ndarray                 # [T10, N_STATES] 0-lag causal filtered posteriors
    gamma_lag: dict[int, np.ndarray]  # lag_ticks -> [T10, N_STATES] fixed-lag causal posteriors
    gamma_smooth: np.ndarray          # [T10, N_STATES] full-ride smoothed posteriors
    path_smooth: np.ndarray           # [T10] full-ride Viterbi states
    events: dict[str, list[DetectedEvent]] = field(default_factory=dict)


def mode_probs(post: np.ndarray) -> np.ndarray:
    """[T10, N_STATES] -> [T10, 6] macro-mode posteriors (labels.frames order)."""
    out = np.zeros((len(post), 6), dtype=np.float64)
    for m in range(6):
        out[:, m] = post[:, STATE_MODE == m].sum(axis=1)
    return out


# ---------------------------------------------------------------------------
# 10 Hz along-track acceleration, pre-lock horizontal norm, & 1 Hz context
# ---------------------------------------------------------------------------

def _turning_10hz(f10: dict[str, np.ndarray]) -> np.ndarray:
    return 10.0 ** f10["gyro_rms"].astype(np.float64)


def _phone_10hz(f10: dict[str, np.ndarray]) -> np.ndarray:
    x = f10["gyro_rms"]
    return np.where(x < phone_state.RESTING_MAX, phone_state.RESTING,
                    np.where(x < phone_state.HELD_MAX, phone_state.HELD, phone_state.HANDLED)).astype(np.int8)


def _da_causal(a: np.ndarray) -> np.ndarray:
    """Strictly causal drift-invariant acceleration step: mean(a[k-1:k+1]) - mean(a[k-6:k-2])."""
    T10 = len(a)
    out = np.full(T10, np.nan, dtype=np.float64)
    if T10 < 7:
        return out
    valid = np.isfinite(a)
    a0 = np.where(valid, a, 0.0)
    cs = np.r_[0.0, np.cumsum(a0)]
    cv = np.r_[0, np.cumsum(valid.astype(np.int32))]
    k = np.arange(6, T10)
    n_rec = cv[k + 1] - cv[k - 1]
    n_pri = cv[k - 2] - cv[k - 6]
    ok = (n_rec == 2) & (n_pri == 4)
    if np.any(ok):
        ko = k[ok]
        out[ko] = (cs[ko + 1] - cs[ko - 1]) * 0.5 - (cs[ko - 2] - cs[ko - 6]) * 0.25
    return out


def project_accel_causal(
    f10: dict[str, np.ndarray], f1: dict, res1: infer1hz.Result
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal 10 Hz along-track accel (m/s^2), pre-lock horizontal norm (m/s^2),
    and gravity variance (m/s^2)^2.

    Tick k (in second t = k // 10) uses ONLY 1 Hz state from completed second t_prev = t - 1.
    When `u_frame` is not yet locked (Leg 1), `a_along` is NaN and `h_mag` provides the
    rotation-invariant horizontal acceleration magnitude relative to `g_frame[t - 1]`.
    """
    T10 = len(f10["acc_live"])
    T = len(res1.v)
    a_out = np.full(T10, np.nan, dtype=np.float64)
    h_out = np.full(T10, np.nan, dtype=np.float64)
    pg_out = np.full(T10, along.ZERO_START_SD ** 2, dtype=np.float64)
    if res1.live is None or res1.live.g_frame is None or T < 2:
        return a_out, h_out, pg_out

    t_sec = np.arange(T10) // HZ
    t_prev = np.clip(t_sec - 1, 0, T - 1)
    live_ok = f1["live_ok"][:T] if "live_ok" in f1 else np.ones(T, bool)
    g_prev = res1.live.g_frame[t_prev]
    u_prev = res1.live.u_frame[t_prev]
    has_g = (t_sec >= 1) & live_ok[t_prev] & np.isfinite(g_prev[:, 0])
    locked = has_g & res1.live.known[t_prev] & np.isfinite(u_prev[:, 0])

    if np.any(has_g):
        if res1.live.p_g is not None:
            pg_out[has_g] = res1.live.p_g[t_prev[has_g]]
        else:
            pg_out[has_g] = 0.08 ** 2

    if np.any(locked):
        da = (f10["acc_live"][locked].astype(np.float64) - g_prev[locked]) * along.G
        a_out[locked] = -np.sum(da * u_prev[locked], axis=1)

    pre_lock = has_g & (~locked) & (pg_out < 0.35 ** 2)
    if np.any(pre_lock):
        gp = g_prev[pre_lock]
        up = gp / np.maximum(np.linalg.norm(gp, axis=1, keepdims=True), 1e-9)
        da = (f10["acc_live"][pre_lock].astype(np.float64) - gp) * along.G
        horiz = da - np.sum(da * up, axis=1, keepdims=True) * up
        h_out[pre_lock] = np.linalg.norm(horiz, axis=1)

    return a_out, h_out, pg_out


def project_accel_smooth(
    f10: dict[str, np.ndarray], res1: infer1hz.Result
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Offline smoothed 10 Hz along-track accel (m/s^2), empty h_mag, and gravity variance."""
    T10 = len(f10["acc_frame"])
    T = len(res1.v)
    a_out = np.full(T10, np.nan, dtype=np.float64)
    h_out = np.full(T10, np.nan, dtype=np.float64)
    pg_out = np.full(T10, 0.04 ** 2, dtype=np.float64)
    if res1.along is None or res1.along.g_frame is None or not np.any(res1.along.used):
        return a_out, h_out, pg_out
    t10 = (np.arange(T10) + 0.5) * DT
    t1 = np.arange(T) + 0.5
    g1 = res1.along.g_frame
    u1 = res1.along.u_frame
    b1 = res1.along.b_res if res1.along.b_res is not None else np.zeros(T)
    if not np.all(np.isfinite(g1)) or not np.all(np.isfinite(u1)):
        return a_out, h_out, pg_out
    g10 = np.column_stack([np.interp(t10, t1, g1[:, i]) for i in range(3)])
    u10 = np.column_stack([np.interp(t10, t1, u1[:, i]) for i in range(3)])
    u10 = u10 / np.maximum(np.linalg.norm(u10, axis=1, keepdims=True), 1e-9)
    b10 = np.interp(t10, t1, b1)
    da = (f10["acc_frame"].astype(np.float64) - g10) * along.G
    a_out[:] = -np.sum(da * u10, axis=1) - b10
    return a_out, h_out, pg_out


def context_1hz_causal(res1: infer1hz.Result, T10: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal 1 Hz context at 10 Hz: `(p_fast, p_fast_chime, p_stop, rumble_off)`.
    Uses `res1.alpha_now[t - 1]` (no 3 s wheel lookahead) and `res1.rumble_offset_live[t - 1]`."""
    T = len(res1.v)
    al = res1.alpha_now if res1.alpha_now is not None else res1.alpha
    p_fast_1 = al[:, states1hz.V >= V_FAST].sum(axis=1)
    p_fast_ch_1 = al[:, states1hz.V >= V_CHIME_FAST].sum(axis=1)
    p_stop_1 = al[:, :states1hz.N_STOPPED].sum(axis=1)
    r_off_1 = res1.rumble_offset_live if res1.rumble_offset_live is not None else np.full(T, np.nan)

    t_sec = np.arange(T10) // HZ
    t_prev = np.clip(t_sec - 1, 0, T - 1)
    p_fast = np.where(t_sec >= 1, p_fast_1[t_prev], 0.0)
    p_fast_ch = np.where(t_sec >= 1, p_fast_ch_1[t_prev], 0.0)
    p_stop = np.where(t_sec >= 1, p_stop_1[t_prev], 0.0)
    r_off = np.where(t_sec >= 1, r_off_1[t_prev], np.nan)
    return p_fast, p_fast_ch, p_stop, r_off


def context_1hz_smooth(res1: infer1hz.Result, T10: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Offline smoothed 1 Hz context at 10 Hz: `(p_fast, p_fast_chime, p_stop, rumble_off)`."""
    T = len(res1.v)
    gm = res1.gamma
    p_fast_1 = gm[:, states1hz.V >= V_FAST].sum(axis=1)
    p_fast_ch_1 = gm[:, states1hz.V >= V_CHIME_FAST].sum(axis=1)
    p_stop_1 = gm[:, :states1hz.N_STOPPED].sum(axis=1)
    t_idx = np.clip(np.arange(T10) // HZ, 0, T - 1)
    r_val = float(res1.rumble_offset) if res1.rumble_offset is not None and np.isfinite(res1.rumble_offset) else np.nan
    return p_fast_1[t_idx], p_fast_ch_1[t_idx], p_stop_1[t_idx], np.full(T10, r_val, dtype=np.float64)


# ---------------------------------------------------------------------------
# Transition matrix (time-invariant 37 x 37)
# ---------------------------------------------------------------------------

def _erlang_rate(mean_s: float, n_phases: int) -> float:
    p = n_phases * DT / max(mean_s, n_phases * DT * 1.05)
    return float(np.clip(p, 1e-4, 0.92))


def transition_matrix(p: dict) -> np.ndarray:
    """[N_STATES, N_STATES] time-invariant 10 Hz transition matrix."""
    A = np.zeros((N_STATES, N_STATES), dtype=np.float64)
    dur = p["dur"]

    def set_row(s: int, exits: list[tuple[int, float]]) -> None:
        tot = sum(prob for _, prob in exits)
        if tot >= 0.999:
            scale = 0.999 / tot
            exits = [(dst, prob * scale) for dst, prob in exits]
            tot = 0.999
        A[s, s] = 1.0 - tot
        for dst, prob in exits:
            A[s, dst] += prob

    # Re-anchor from moving directly into door chimes (boarding from platform / recovery)
    p_re = 1e-7

    # Moving states
    set_row(MOV_CRUISE, [
        (MOV_BRAKE, 0.010),
        (MOV_SLOW, 0.003),
        (MOV_ACCEL, 0.004),
        (OPEN_CH_0, p_re),
        (CLOSE_1_0, p_re),
    ])
    set_row(MOV_SLOW, [
        (MOV_CRUISE, 0.018),
        (MOV_BRAKE, 0.025),
        (MOV_ACCEL, 0.025),
        (BRAKE_END, 0.003),   # gentle stop / signal hold without strong braking
        (PRE_0, 0.001),
        (OPEN_CH_0, p_re),
        (CLOSE_1_0, p_re),
    ])
    set_row(MOV_BRAKE, [
        (BRAKE_END, 0.018),   # brake release begins ~0.2 s before t_arrive
        (MOV_SLOW, 0.012),
        (MOV_CRUISE, 0.006),
        (OPEN_CH_0, p_re),
        (CLOSE_1_0, p_re),
    ])
    # BRAKE_END (~0.20 s inside MOVING, right before t_arrive) -> PRE_RECOIL (at t_arrive)
    p_be = _erlang_rate(dur.get("brake_end_s", 0.20), 1)
    set_row(BRAKE_END, [
        (PRE_RECOIL, p_be),
        (MOV_SLOW, 0.02),     # aborted braking (eased off brakes while still rolling)
        (OPEN_CH_0, 0.001),
    ])
    # Launch ramp: LAUNCH_0 (~0.3 s) -> LAUNCH_1 (~0.6 s) -> MOV_ACCEL
    p_l0 = _erlang_rate(dur.get("launch0_s", 0.30), 1)
    p_l1 = _erlang_rate(dur.get("launch1_s", 0.60), 1)
    set_row(LAUNCH_0, [(LAUNCH_1, p_l0), (MOV_SLOW, 0.002)])
    set_row(LAUNCH_1, [(MOV_ACCEL, p_l1), (MOV_SLOW, 0.005)])
    set_row(MOV_ACCEL, [
        (MOV_CRUISE, 0.015),
        (MOV_SLOW, 0.005),
        (MOV_BRAKE, 0.002),
        (OPEN_CH_0, p_re),
        (CLOSE_1_0, p_re),
    ])

    # PRE: PRE_RECOIL (~0.25 s) -> PRE_0 -> PRE_1 -> PRE_2 (~1.75 s) -> OPEN_CH_0 or PRE_HOLD
    p_rec = _erlang_rate(dur.get("recoil_s", 0.25), 1)
    pre_wait_s = max(0.8, dur.get("pre_s", 2.0) - dur.get("recoil_s", 0.25))
    p_pre = _erlang_rate(pre_wait_s, 3)
    set_row(PRE_RECOIL, [(PRE_0, p_rec), (OPEN_CH_0, 0.002)])
    set_row(PRE_0, [(PRE_1, p_pre), (OPEN_CH_0, 0.004)])
    set_row(PRE_1, [(PRE_2, p_pre), (OPEN_CH_0, 0.020)])
    set_row(PRE_2, [
        (OPEN_CH_0, p_pre * 0.86),
        (PRE_HOLD, p_pre * 0.138),
        (LAUNCH_0, p_pre * 0.002),
    ])
    # PRE_HOLD: signal holds, closed-door stops, delayed door opening
    set_row(PRE_HOLD, [
        (OPEN_CH_0, 0.003),
        (LAUNCH_0, 0.0008),
        (CLOSE_1_0, 1e-6),
    ])

    # OPEN_CHIME: 6-phase Erlang chain (mean ~6.0 s)
    p_oc = _erlang_rate(dur.get("open_chime_s", 6.0), 6)
    for idx_i, st in enumerate(OPEN_CH_STATES):
        if idx_i < len(OPEN_CH_STATES) - 1:
            exits = [(int(OPEN_CH_STATES[idx_i + 1]), p_oc)]
            if idx_i >= 2:  # allow rare shorter chimes (2-5 s)
                exits.append((OPEN_MIN, 0.001))
            set_row(int(st), exits)
        else:
            set_row(int(st), [(OPEN_MIN, p_oc)])

    # OPEN: minimum ~3.0 s phase -> memoryless long wait
    p_omin = _erlang_rate(3.0, 1)
    set_row(OPEN_MIN, [(OPEN_WAIT, p_omin), (CLOSE_1_0, 0.001)])
    set_row(OPEN_WAIT, [
        (CLOSE_1_0, 0.004),
        (OPEN_CH_0, 2e-5),    # rare repeated open chime
        (LAUNCH_0, 1e-7),     # emergency escape only if close chime totally absent
    ])

    # CLOSE_CHIME: 6-phase Part 1 (~5.0 s) -> 2-phase GAP firebreak (~0.7 s) -> 4-phase Part 2 (~2.7 s)
    # CLOSE_1_* has NO direct bypass to CLOSE_2_* so loud Part 1 cannot leak early into CLOSE_2 -> POST_0.
    p_c1 = _erlang_rate(dur.get("close1_s", 5.0), 6)
    p_cg = _erlang_rate(dur.get("close_gap_s", 0.70), 2)
    p_c2 = _erlang_rate(dur.get("close2_s", 2.7), 4)
    p_reopen = 1.5e-4  # door reopening during/after close chime (modes.csv)

    for idx_i, st in enumerate(CLOSE_1_STATES):
        if idx_i < len(CLOSE_1_STATES) - 1:
            exits = [(int(CLOSE_1_STATES[idx_i + 1]), p_c1), (OPEN_CH_0, p_reopen)]
            if idx_i >= 3:
                exits.append((CLOSE_GAP_0, 0.015))
            set_row(int(st), exits)
        else:
            set_row(int(st), [
                (CLOSE_GAP_0, p_c1 * 0.995),
                (POST_0, p_c1 * 0.005),  # rare single-part close chime
                (OPEN_CH_0, p_reopen),
            ])
    set_row(CLOSE_GAP_0, [(CLOSE_GAP_1, p_cg), (CLOSE_2_0, 0.08), (OPEN_CH_0, p_reopen)])
    set_row(CLOSE_GAP_1, [(CLOSE_2_0, p_cg), (POST_0, 0.0005), (OPEN_CH_0, p_reopen)])
    for idx_i, st in enumerate(CLOSE_2_STATES):
        if idx_i < len(CLOSE_2_STATES) - 1:
            exits = [(int(CLOSE_2_STATES[idx_i + 1]), p_c2), (OPEN_CH_0, p_reopen)]
            if idx_i >= 2:
                exits.append((POST_0, 0.003))
            set_row(int(st), exits)
        else:
            set_row(int(st), [(POST_0, p_c2), (OPEN_CH_0, p_reopen)])

    # POST: 4-phase Erlang ramp (~4.4 s interlock floor) -> POST_WAIT -> LAUNCH_0 (or reopen OPEN_CH_0)
    post_ramp_s = min(4.4, max(2.5, dur.get("post_p10_s", 4.4)))
    p_po = _erlang_rate(post_ramp_s, 4)
    set_row(POST_0, [(POST_1, p_po), (OPEN_CH_0, p_reopen)])
    set_row(POST_1, [(POST_2, p_po), (OPEN_CH_0, p_reopen)])
    set_row(POST_2, [(POST_3, p_po), (LAUNCH_0, 0.002), (OPEN_CH_0, p_reopen)])
    set_row(POST_3, [(POST_WAIT, p_po * 0.55), (LAUNCH_0, p_po * 0.45), (OPEN_CH_0, p_reopen)])
    set_row(POST_WAIT, [
        (LAUNCH_0, 0.015),
        (OPEN_CH_0, 3e-4),
        (CLOSE_1_0, 2e-6),
    ])
    return A


def initial_prior() -> np.ndarray:
    pi = np.full(N_STATES, 1e-4, dtype=np.float64)
    pi[MOV_CRUISE] = 0.25
    pi[MOV_SLOW] = 0.05
    pi[PRE_HOLD] = 0.15
    pi[OPEN_WAIT] = 0.35
    pi[OPEN_CH_0] = 0.10
    pi[CLOSE_1_0] = 0.05
    pi[POST_WAIT] = 0.05
    pi /= pi.sum()
    return pi


# ---------------------------------------------------------------------------
# Fitting parameters from training recordings
# ---------------------------------------------------------------------------

def _robust_mu_sd(x: np.ndarray, default_mu: float, default_sd: float,
                  min_n: int = 20, min_sd: float = 0.04) -> tuple[float, float]:
    x = x[np.isfinite(x)]
    if len(x) < min_n:
        return default_mu, default_sd
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    sd = max(1.4826 * mad, min_sd)
    return med, sd


def _fit_hist_llr(in_bins: list[np.ndarray], out_bins: list[np.ndarray],
                  shape: tuple[int, ...], pseudo_in: float = 0.5) -> np.ndarray:
    """Balanced Dirichlet-smoothed histogram LLR: empty cells shrink to 0.0 (not +log(N_out/N_in))."""
    total = int(np.prod(shape))
    n_in = len(in_bins[0])
    n_out = len(out_bins[0])
    pseudo_out = pseudo_in * max(n_out, 1) / max(n_in, 1)
    c_in = np.full(total, pseudo_in, dtype=np.float64)
    c_out = np.full(total, pseudo_out, dtype=np.float64)
    if n_in:
        c_in += np.bincount(np.ravel_multi_index(in_bins, shape), minlength=total)
    if n_out:
        c_out += np.bincount(np.ravel_multi_index(out_bins, shape), minlength=total)
    p_in = c_in / c_in.sum()
    p_out = c_out / c_out.sum()
    return np.clip(np.log(p_in) - np.log(p_out), -8.0, 8.0).reshape(shape)


def _label_10hz_states(rid: str, T10: int, lab: FrameLabels | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Label each 0.1 s bin with `(phase_id, macro_mode, on_train)` from stops/holds/modes/presence."""
    c = (np.arange(T10) + 0.5) * DT
    phase = np.full(T10, -1, dtype=np.int16)
    macro = np.full(T10, UNKNOWN, dtype=np.int8)

    stops = label_load.stops(rid)
    holds = label_load.holds(rid)
    for i, st in enumerate(stops):
        if np.isfinite(st.t_open) and np.isfinite(st.t_open_end):
            m = (c >= st.t_open) & (c < st.t_open_end)
            macro[m] = OPEN_CHIME
            phase[m] = OPEN_CH_0
        if np.isfinite(st.t_open_end):
            end_o = st.t_close if np.isfinite(st.t_close) else (T10 * DT)
            m = (c >= st.t_open_end) & (c < end_o)
            macro[m] = OPEN
            phase[m] = OPEN_WAIT
        if np.isfinite(st.t_close) and np.isfinite(st.t_close_end):
            dur_c = st.t_close_end - st.t_close
            m = (c >= st.t_close) & (c < st.t_close_end)
            macro[m] = CLOSE_CHIME
            if dur_c >= 6.5:
                m1 = (c >= st.t_close) & (c < st.t_close + 4.9)
                mg = (c >= st.t_close + 4.9) & (c < st.t_close + 5.6)
                m2 = (c >= st.t_close + 5.6) & (c < st.t_close_end)
                phase[m1] = CLOSE_1_0
                phase[mg] = CLOSE_GAP_0
                phase[m2] = CLOSE_2_0
            else:
                phase[m] = CLOSE_1_0
        if np.isfinite(st.t_arrive):
            end_p = st.t_open if st.doors and np.isfinite(st.t_open) else st.t_depart
            if np.isfinite(end_p):
                m = (c >= st.t_arrive) & (c < end_p)
                macro[m] = PRE
                phase[m] = PRE_0
                m_rec = (c >= st.t_arrive) & (c < min(st.t_arrive + 0.25, end_p))
                phase[m_rec] = PRE_RECOIL
            # Braking and brake-release transition right before t_arrive
            m_brk = (c >= st.t_arrive - 4.0) & (c < st.t_arrive - 0.25)
            m_be = (c >= st.t_arrive - 0.25) & (c < st.t_arrive)
            macro[m_brk | m_be] = MOVING
            phase[m_brk] = MOV_BRAKE
            phase[m_be] = BRAKE_END
        if np.isfinite(st.t_depart):
            if np.isfinite(st.t_close_end):
                m = (c >= st.t_close_end) & (c < st.t_depart)
                macro[m] = POST
                phase[m] = POST_0
            m_l0 = (c >= st.t_depart) & (c < st.t_depart + 0.30)
            m_l1 = (c >= st.t_depart + 0.30) & (c < st.t_depart + 0.90)
            m_ac = (c >= st.t_depart + 0.90) & (c < st.t_depart + 5.0)
            macro[m_l0 | m_l1 | m_ac] = MOVING
            phase[m_l0] = LAUNCH_0
            phase[m_l1] = LAUNCH_1
            phase[m_ac] = MOV_ACCEL
            if i + 1 < len(stops) and np.isfinite(stops[i + 1].t_arrive):
                t_a_next = stops[i + 1].t_arrive
                if t_a_next - st.t_depart > 15.0:
                    m_cr = (c >= st.t_depart + 5.0) & (c < t_a_next - 4.5)
                    macro[m_cr] = MOVING
                    phase[m_cr] = MOV_CRUISE

    # Label low-speed moving bins (0.5..4.0 m/s) as MOV_SLOW for level fitting
    if lab is not None:
        t_idx = np.clip(np.arange(T10) // HZ, 0, len(lab.v) - 1)
        v10 = lab.v[t_idx]
        conf10 = lab.confident[t_idx]
        slow_m = (phase == MOV_CRUISE) & conf10 & np.isfinite(v10) & (v10 >= 0.5) & (v10 <= 4.0)
        phase[slow_m] = MOV_SLOW

    for h in holds:
        m = (c >= h.t_start) & (c < h.t_end)
        macro[m] = PRE
        phase[m] = PRE_HOLD

    mode_map = {"moving": (MOVING, MOV_CRUISE), "pre": (PRE, PRE_0),
                "open_chime": (OPEN_CHIME, OPEN_CH_0), "open": (OPEN, OPEN_WAIT),
                "close_chime": (CLOSE_CHIME, CLOSE_1_0), "post": (POST, POST_0)}
    for a, b, name in label_load.modes(rid):
        m = (c >= a) & (c < b)
        if name == "unknown":
            macro[m] = UNKNOWN
            phase[m] = -1
        elif name in mode_map:
            macro[m], phase[m] = mode_map[name]

    on_train = np.full(T10, UNKNOWN, dtype=np.int8)
    for a, b, where in label_load.presence(rid):
        m = (c >= a) & (c < b)
        on_train[m] = UNKNOWN if where == "unknown" else int(where == "train")
    off = on_train == 0
    macro[off & (macro != OPEN_CHIME) & (macro != CLOSE_CHIME)] = UNKNOWN
    phase[off & (macro != OPEN_CHIME) & (macro != CLOSE_CHIME)] = -1
    return phase, macro, on_train


def fit(train_rids: list[str], f10_by_rid: dict[str, dict], res1_by_rid: dict[str, infer1hz.Result],
        labels_by_rid: dict[str, FrameLabels] | None = None) -> dict:
    """Fit 10 Hz stop-event HMM parameters from training recordings only."""
    d_pre, d_oc, d_cc, d_post = [], [], [], []
    op_in_b1, op_in_b2 = [], []
    op_out_b1, op_out_b2 = [], []
    cl_bins: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {
        k: [] for k in ("in", "out")
    }
    acc_by_grp: dict[int, list[np.ndarray]] = {g: [] for g in range(len(ACCEL_GROUPS))}
    da_by_grp: dict[int, list[np.ndarray]] = {g: [] for g in range(len(ACCEL_GROUPS))}
    hmag_by_grp: dict[int, list[np.ndarray]] = {g: [] for g in range(len(ACCEL_GROUPS))}
    vib_by_grp: dict[int, list[np.ndarray]] = {g: [] for g in range(len(LEVEL_GROUPS))}
    sway_rest_by_grp: dict[int, list[np.ndarray]] = {g: [] for g in range(len(LEVEL_GROUPS))}
    sway_held_by_grp: dict[int, list[np.ndarray]] = {g: [] for g in range(len(LEVEL_GROUPS))}
    rum_by_grp: dict[int, list[np.ndarray]] = {g: [] for g in range(len(LEVEL_GROUPS))}

    for rid in train_rids:
        for st in label_load.stops(rid):
            if np.isfinite(st.t_arrive) and np.isfinite(st.t_open):
                d = st.t_open - st.t_arrive
                if 0.2 <= d <= 10.0:
                    d_pre.append(d)
            if np.isfinite(st.t_open) and np.isfinite(st.t_open_end):
                d = st.t_open_end - st.t_open
                if 2.0 <= d <= 10.0:
                    d_oc.append(d)
            if np.isfinite(st.t_close) and np.isfinite(st.t_close_end):
                d = st.t_close_end - st.t_close
                if 4.0 <= d <= 12.0:
                    d_cc.append(d)
            if np.isfinite(st.t_close_end) and np.isfinite(st.t_depart):
                d = st.t_depart - st.t_close_end
                if 1.0 <= d <= 40.0:
                    d_post.append(d)

        f10 = f10_by_rid[rid]
        res1 = res1_by_rid[rid]
        lab = labels_by_rid[rid] if labels_by_rid is not None else None
        T10 = len(f10["open_p1"])
        phase, macro, on_train = _label_10hz_states(rid, T10, lab=lab)
        ph10 = _phone_10hz(f10)
        calm = _turning_10hz(f10) < along.CALM_TURNING

        ob1 = np.digitize(f10["open_p1"], OPEN_P1_EDGES)
        ob2 = np.digitize(f10["open_p2"], OPEN_P2_EDGES)
        in_oc = macro == OPEN_CHIME
        out_oc = (on_train == 1) & (macro != UNKNOWN) & (~in_oc)
        op_in_b1.append(ob1[in_oc]); op_in_b2.append(ob2[in_oc])
        op_out_b1.append(ob1[out_oc]); op_out_b2.append(ob2[out_oc])

        cb1 = np.digitize(f10["close_p1"], CLOSE_P1_EDGES)
        cb2 = np.digitize(f10["close_p2"], CLOSE_P2_EDGES)
        cbf = np.digitize(f10["close_fund"], CLOSE_FUND_EDGES)
        m_ci = (phase == CLOSE_1_0) | (phase == CLOSE_2_0)
        m_co = (on_train == 1) & (macro != UNKNOWN) & (macro != CLOSE_CHIME)
        for key, m in (("in", m_ci), ("out", m_co)):
            if np.any(m):
                cl_bins[key].append((cb1[m], cb2[m], cbf[m]))

        a_sm, _, _ = project_accel_smooth(f10, res1)
        da_sm = _da_causal(a_sm)
        ok_a = (on_train == 1) & (phase >= 0) & calm & np.isfinite(a_sm)
        if np.any(ok_a):
            grps = STATE_ACCEL_GROUP[phase[ok_a]]
            vals_a = a_sm[ok_a]
            vals_da = da_sm[ok_a]
            vals_hm = np.abs(vals_a)
            for g in range(len(ACCEL_GROUPS)):
                mg = grps == g
                if np.any(mg):
                    acc_by_grp[g].append(vals_a[mg])
                    da_by_grp[g].append(vals_da[mg])
                    hmag_by_grp[g].append(vals_hm[mg])

        ok_l = (on_train == 1) & (phase >= 0)
        if np.any(ok_l):
            lgrps = STATE_LEVEL_GROUP[phase]
            vib = f10["vib_db"].astype(np.float64)
            sw = f10["sway_db_frame"].astype(np.float64)
            r_off = res1.rumble_offset
            has_r = r_off is not None and np.isfinite(r_off)
            rum = f10["rumble_db"].astype(np.float64) - (float(r_off) if has_r else 0.0)
            for g in range(len(LEVEL_GROUPS)):
                mg = ok_l & (lgrps == g)
                if not np.any(mg):
                    continue
                mr = mg & (ph10 == phone_state.RESTING)
                mh = mg & (ph10 == phone_state.HELD)
                if np.any(mr):
                    vib_by_grp[g].append(vib[mr])
                    sway_rest_by_grp[g].append(sw[mr])
                if np.any(mh):
                    sway_held_by_grp[g].append(sw[mh])
                if has_r:
                    rum_by_grp[g].append(rum[mg])

    op_shape = (len(OPEN_P1_EDGES) + 1, len(OPEN_P2_EDGES) + 1)
    open_llr = _fit_hist_llr(
        [np.concatenate(op_in_b1), np.concatenate(op_in_b2)],
        [np.concatenate(op_out_b1), np.concatenate(op_out_b2)],
        op_shape, pseudo_in=0.5,
    )

    cl_shape = (len(CLOSE_P1_EDGES) + 1, len(CLOSE_P2_EDGES) + 1, len(CLOSE_FUND_EDGES) + 1)
    cl_flat = {}
    for key in ("in", "out"):
        if cl_bins[key]:
            b1 = np.concatenate([x[0] for x in cl_bins[key]])
            b2 = np.concatenate([x[1] for x in cl_bins[key]])
            bf = np.concatenate([x[2] for x in cl_bins[key]])
        else:
            b1 = b2 = bf = np.empty(0, dtype=int)
        cl_flat[key] = [b1, b2, bf]
    close_llr = _fit_hist_llr(cl_flat["in"], cl_flat["out"], cl_shape, pseudo_in=0.5).tolist()

    acc_defaults = {
        "cruise": (0.0, 0.22), "slow": (0.0, 0.35), "brake": (-0.60, 0.25),
        "brake_end": (-0.15, 0.20), "launch0": (0.10, 0.08), "launch1": (0.38, 0.18),
        "accel": (0.72, 0.28), "recoil": (0.07, 0.10), "stopped": (0.0, 0.05),
    }
    da_defaults = {
        "cruise": (0.0, 0.15), "slow": (0.0, 0.25), "brake": (0.0, 0.25),
        "brake_end": (0.25, 0.22), "launch0": (0.08, 0.08), "launch1": (0.22, 0.15),
        "accel": (0.0, 0.25), "recoil": (0.40, 0.22), "stopped": (0.0, 0.06),
    }
    accel_params, da_params, hmag_params = {}, {}, {}
    for g, name in enumerate(ACCEL_GROUPS):
        arr = np.concatenate(acc_by_grp[g]) if acc_by_grp[g] else np.empty(0)
        darr = np.concatenate(da_by_grp[g]) if da_by_grp[g] else np.empty(0)
        harr = np.concatenate(hmag_by_grp[g]) if hmag_by_grp[g] else np.empty(0)
        if name == "cruise" and len(arr):
            # Exclude mid-leg accelerating/braking (covered by MOV_ACCEL/MOV_BRAKE) so smooth
            # coasting doesn't suffer an artificial wide-Gaussian penalty vs stopped states.
            steady = np.isfinite(arr) & (np.abs(arr) <= 0.25)
            arr_fit = arr[steady] if np.sum(steady) >= 50 else arr
            darr_fit = darr[steady] if np.sum(steady) >= 50 else darr
            harr_fit = harr[steady] if np.sum(steady) >= 50 else harr
        else:
            arr_fit, darr_fit, harr_fit = arr, darr, harr
        mu, sd = _robust_mu_sd(arr_fit, *acc_defaults[name], min_sd=0.05)
        if name == "cruise":
            mu, sd = 0.0, max(sd, 0.25)
        elif name == "slow":
            mu, sd = 0.0, max(sd, 0.35)
        accel_params[name] = {"mu": mu, "sd": sd}
        dmu, dsd = _robust_mu_sd(darr_fit, *da_defaults[name], min_sd=0.06)
        if name == "cruise":
            dmu, dsd = 0.0, max(dsd, 0.16)
        elif name in ("slow", "brake", "accel"):
            dmu, dsd = 0.0, max(dsd, 0.25)
        da_params[name] = {"mu": dmu, "sd": dsd}
        hmu, hsd = _robust_mu_sd(harr_fit, abs(acc_defaults[name][0]), max(acc_defaults[name][1], 0.08), min_sd=0.06)
        if name == "cruise":
            hmu, hsd = 0.10, max(hsd, 0.20)
        elif name == "slow":
            hmu, hsd = 0.15, max(hsd, 0.35)
        hmag_params[name] = {"mu": hmu, "sd": hsd}

    def _fit_levels(by_grp: dict[int, list[np.ndarray]], default_sd: float) -> dict[str, dict[str, float]]:
        out = {}
        # Fallback for slow if scarce: use launch's distribution
        launch_idx = LEVEL_GROUPS.index("launch")
        launch_arr = np.concatenate(by_grp[launch_idx]) if by_grp[launch_idx] else np.empty(0)
        for g, name in enumerate(LEVEL_GROUPS):
            arr = np.concatenate(by_grp[g]) if by_grp[g] else np.empty(0)
            if name == "slow" and len(arr) < 50:
                arr = launch_arr
            mu, sd = _robust_mu_sd(arr, 0.0, default_sd, min_sd=1.5)
            out[name] = {"mu": mu, "sd": sd}
        return out

    cc_med = float(np.median(d_cc)) if d_cc else 8.3
    dur = {
        "pre_s": float(np.median(d_pre)) if d_pre else 2.0,
        "brake_end_s": 0.20,
        "recoil_s": 0.25,
        "open_chime_s": float(np.median(d_oc)) if d_oc else 6.0,
        "close1_s": min(5.0, cc_med * 0.60),
        "close_gap_s": 0.70,
        "close2_s": max(2.0, cc_med - min(5.0, cc_med * 0.60) - 0.60),
        "post_p10_s": float(np.percentile(d_post, 10)) if len(d_post) >= 10 else 4.4,
        "launch0_s": 0.30,
        "launch1_s": 0.60,
    }

    return {
        "dur": dur,
        "open_llr": open_llr.tolist(),
        "close_llr": close_llr,
        "accel": accel_params,
        "da": da_params,
        "hmag": hmag_params,
        "vib": _fit_levels(vib_by_grp, 6.0),
        "sway_rest": _fit_levels(sway_rest_by_grp, 6.0),
        "sway_held": _fit_levels(sway_held_by_grp, 6.0),
        "rumble": _fit_levels(rum_by_grp, 4.0),
    }


# ---------------------------------------------------------------------------
# Log-emissions [T10, N_STATES]
# ---------------------------------------------------------------------------

def _robust_gauss_ll(x: np.ndarray, mu: np.ndarray, sd: np.ndarray,
                     eps: float, sd_out: float) -> np.ndarray:
    x2 = x[:, None]
    v = sd * sd
    vo = sd_out * sd_out
    lp_in = -0.5 * ((x2 - mu) ** 2) / v - 0.5 * np.log(v) + math.log(1.0 - eps)
    lp_out = -0.5 * (x2 * x2) / vo - 0.5 * np.log(vo) + math.log(eps)
    mx = np.maximum(lp_in, lp_out)
    return mx + np.log(np.exp(lp_in - mx) + np.exp(lp_out - mx))


def _level_gauss_ll(x: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    z2 = ((x[:, None] - mu[None, :]) / sd[None, :]) ** 2
    return np.log((1.0 - LEVEL_OUTLIER_EPS) * np.exp(-0.5 * z2) + LEVEL_OUTLIER_EPS * LEVEL_OUTLIER_FLOOR)


def log_emissions(
    p: dict,
    f10: dict[str, np.ndarray],
    a_along: np.ndarray,
    h_mag: np.ndarray,
    p_g: np.ndarray,
    p_fast: np.ndarray,
    p_fast_chime: np.ndarray,
    p_stop: np.ndarray,
    rumble_off: np.ndarray,
    use_offline_sway: bool = False,
) -> np.ndarray:
    """[T10, N_STATES] log emission likelihoods per 0.1 s tick."""
    T10 = len(f10["open_p1"])
    ll = np.zeros((T10, N_STATES), dtype=np.float64)

    # 1. Open chime LLR (added to OPEN_CH_* states)
    op_tbl = np.asarray(p["open_llr"], dtype=np.float64)
    ob1 = np.digitize(f10["open_p1"], OPEN_P1_EDGES)
    ob2 = np.digitize(f10["open_p2"], OPEN_P2_EDGES)
    ll[:, OPEN_CH_STATES] += (W_OPEN_CHIME * op_tbl[ob1, ob2])[:, None]

    # 2. Close chime LLR (unified table for Part 1 & Part 2 so Part 2 never bribes early gap-crossing!)
    cb1 = np.digitize(f10["close_p1"], CLOSE_P1_EDGES)
    cb2 = np.digitize(f10["close_p2"], CLOSE_P2_EDGES)
    cbf = np.digitize(f10["close_fund"], CLOSE_FUND_EDGES)
    cl_tbl = np.asarray(p["close_llr"], dtype=np.float64)
    cl_score = (W_CLOSE_CHIME * cl_tbl[cb1, cb2, cbf])[:, None]
    ll[:, CLOSE_1_STATES] += cl_score
    ll[:, CLOSE_GAP_STATES] -= 0.05
    ll[:, CLOSE_2_STATES] += cl_score

    # 3. Along-track acceleration + drift-invariant step da (gated by ACCEL_TURN_GATE!)
    turning = _turning_10hz(f10)
    calm_acc = turning < ACCEL_TURN_GATE
    ok_a = np.isfinite(a_along) & calm_acc
    if np.any(ok_a):
        mu_a = np.array([p["accel"][g]["mu"] for g in ACCEL_GROUPS], dtype=np.float64)
        sd_a = np.array([p["accel"][g]["sd"] for g in ACCEL_GROUPS], dtype=np.float64)
        turn_var = (along.ACCEL_SD_PER_RAD_S * turning[ok_a]) ** 2
        sd_eff = np.sqrt(sd_a[None, :] ** 2 + p_g[ok_a, None] + turn_var[:, None])
        ll_a = W_ACCEL * _robust_gauss_ll(a_along[ok_a], mu_a[None, :], sd_eff,
                                          ACCEL_OUTLIER_EPS, ACCEL_OUTLIER_SD)
        ll[ok_a] += ll_a[:, STATE_ACCEL_GROUP]

        da = _da_causal(a_along)
        ok_da = ok_a & np.isfinite(da) & (turning < along.CALM_TURNING)
        if np.any(ok_da):
            mu_da = np.array([p["da"][g]["mu"] for g in ACCEL_GROUPS], dtype=np.float64)
            sd_da = np.array([p["da"][g]["sd"] for g in ACCEL_GROUPS], dtype=np.float64)
            t_v = (along.ACCEL_SD_PER_RAD_S * turning[ok_da]) ** 2
            sd_da_eff = np.sqrt(sd_da[None, :] ** 2 + 1.5 * t_v[:, None])
            ll_da = W_DA * _robust_gauss_ll(da[ok_da], mu_da[None, :], sd_da_eff,
                                            ACCEL_OUTLIER_EPS, ACCEL_OUTLIER_SD)
            ll[ok_da] += ll_da[:, STATE_ACCEL_GROUP]

    # 3b. Pre-lock horizontal accel magnitude fallback (Leg 1 causal before u locks!)
    ok_h = (~ok_a) & np.isfinite(h_mag) & calm_acc
    if np.any(ok_h) and "hmag" in p:
        mu_h = np.array([p["hmag"][g]["mu"] for g in ACCEL_GROUPS], dtype=np.float64)
        sd_h = np.array([p["hmag"][g]["sd"] for g in ACCEL_GROUPS], dtype=np.float64)
        turn_var = (along.ACCEL_SD_PER_RAD_S * turning[ok_h]) ** 2
        sd_h_eff = np.sqrt(sd_h[None, :] ** 2 + p_g[ok_h, None] + turn_var[:, None])
        ll_h = W_HMAG * _robust_gauss_ll(h_mag[ok_h], mu_h[None, :], sd_h_eff,
                                         ACCEL_OUTLIER_EPS, ACCEL_OUTLIER_SD)
        ll[ok_h] += ll_h[:, STATE_ACCEL_GROUP]

    # 4. Vibration (resting), Sway (resting & held), Rumble (relative to 1 Hz offset)
    ph10 = _phone_10hz(f10)
    m_rest = ph10 == phone_state.RESTING
    m_held = ph10 == phone_state.HELD

    if np.any(m_rest):
        mu_v = np.array([p["vib"][g]["mu"] for g in LEVEL_GROUPS], dtype=np.float64)
        sd_v = np.array([p["vib"][g]["sd"] for g in LEVEL_GROUPS], dtype=np.float64)
        ll[m_rest] += (W_VIB * _level_gauss_ll(f10["vib_db"][m_rest].astype(np.float64), mu_v, sd_v))[:, STATE_LEVEL_GROUP]

    sw = f10["sway_db_frame" if use_offline_sway else "sway_db_live"].astype(np.float64)
    if np.any(m_rest):
        mu_sr = np.array([p["sway_rest"][g]["mu"] for g in LEVEL_GROUPS], dtype=np.float64)
        sd_sr = np.array([p["sway_rest"][g]["sd"] for g in LEVEL_GROUPS], dtype=np.float64)
        ll[m_rest] += (W_SWAY * _level_gauss_ll(sw[m_rest], mu_sr, sd_sr))[:, STATE_LEVEL_GROUP]
    if np.any(m_held):
        mu_sh = np.array([p["sway_held"][g]["mu"] for g in LEVEL_GROUPS], dtype=np.float64)
        sd_sh = np.array([p["sway_held"][g]["sd"] for g in LEVEL_GROUPS], dtype=np.float64)
        ll[m_held] += (W_SWAY * _level_gauss_ll(sw[m_held], mu_sh, sd_sh))[:, STATE_LEVEL_GROUP]

    ok_r = np.isfinite(rumble_off)
    if np.any(ok_r):
        mu_r = np.array([p["rumble"][g]["mu"] for g in LEVEL_GROUPS], dtype=np.float64)
        sd_r = np.array([p["rumble"][g]["sd"] for g in LEVEL_GROUPS], dtype=np.float64)
        rx = f10["rumble_db"][ok_r].astype(np.float64) - rumble_off[ok_r]
        ll[ok_r] += (W_RUMBLE * _level_gauss_ll(rx, mu_r, sd_r))[:, STATE_LEVEL_GROUP]

    # 5. 1 Hz speed context:
    # - Strong high-speed veto (`v >= V_FAST`) on PRE/OPEN/POST/SLOW/LAUNCH/BRAKE_END/CLOSE_GAP
    pf = np.clip(p_fast, 0.0, 0.999)
    ll[:, FAST_VETOED] += (W_FAST_VETO * np.log(1.0 - pf))[:, None]

    # - Gentler high-speed penalty (`v >= V_CHIME_FAST`) on active door chimes so smooth cruising
    #   cannot sneak into OPEN_CH/CLOSE_CH without a chime, while real chimes still break through
    pfc = np.clip(p_fast_chime, 0.0, 0.999)
    ll[:, CHIME_FAST_VETOED] += (W_CHIME_FAST * np.log(1.0 - pfc))[:, None]

    # - Stopped-context gentle penalty on CRUISE/SLOW only (never penalizing LAUNCH/ACCEL!)
    ps = np.clip(p_stop, 0.0, 0.999)
    ll[:, STOP_CTX_PENALIZED] += (W_STOP_CTX * np.log(1.0 - ps))[:, None]
    return ll


# ---------------------------------------------------------------------------
# Exact forward, vectorized fixed-lag backward, full-ride smoother, and Viterbi
# ---------------------------------------------------------------------------

def forward_filter(log_b: np.ndarray, A: np.ndarray, prior: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact causal forward pass: returns `(alpha [T, S], b [T, S])`."""
    T, S = log_b.shape
    b = np.exp(log_b - log_b.max(axis=1, keepdims=True))
    alpha = np.empty((T, S), dtype=np.float64)
    a = prior * b[0]
    s = float(a.sum())
    alpha[0] = a / s if s > 0.0 else np.full(S, 1.0 / S)
    for t in range(1, T):
        a = (alpha[t - 1] @ A) * b[t]
        s = float(a.sum())
        alpha[t] = a / s if s > 0.0 else np.full(S, 1.0 / S)
    return alpha, b


def fixed_lag_smooth(alpha: np.ndarray, b: np.ndarray, A: np.ndarray, lag: int) -> np.ndarray:
    """Exact causal fixed-lag smoothed posteriors `P(s_k | y_{0 : min(k + lag, T - 1)})`."""
    if lag <= 0:
        return alpha.copy()
    T, S = alpha.shape
    beta = np.ones((T, S), dtype=np.float64)
    AT = A.T
    for _ in range(lag):
        y = b[1:] * beta[1:]
        nxt = y @ AT
        s = nxt.sum(axis=1, keepdims=True)
        beta[:-1] = np.where(s > 0.0, nxt / np.maximum(s, 1e-300), 1.0 / S)
        beta[-1] = 1.0
    g = alpha * beta
    s = g.sum(axis=1, keepdims=True)
    return np.where(s > 0.0, g / np.maximum(s, 1e-300), 1.0 / S)


def full_smooth_and_viterbi(log_b: np.ndarray, A: np.ndarray, prior: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact full-ride forward-backward + Viterbi."""
    T, S = log_b.shape
    alpha, b = forward_filter(log_b, A, prior)
    beta = np.ones((T, S), dtype=np.float64)
    for t in range(T - 2, -1, -1):
        bt = A @ (b[t + 1] * beta[t + 1])
        s = float(bt.sum())
        beta[t] = bt / s if s > 0.0 else np.full(S, 1.0 / S)
    gamma = alpha * beta
    gamma /= np.maximum(gamma.sum(axis=1, keepdims=True), 1e-300)

    with np.errstate(divide="ignore"):
        log_A = np.log(A)
        d = np.log(prior) + log_b[0]
        back = np.zeros((T, S), dtype=np.int16)
        for t in range(1, T):
            scores = d[:, None] + log_A
            best_i = np.argmax(scores, axis=0)
            back[t] = best_i
            d = scores[best_i, np.arange(S)] + log_b[t]
    path = np.zeros(T, dtype=np.int16)
    path[-1] = int(np.argmax(d))
    for t in range(T - 2, -1, -1):
        path[t] = back[t + 1, path[t + 1]]
    return gamma, path


# ---------------------------------------------------------------------------
# Event extraction (smoother + causal online tracker)
# ---------------------------------------------------------------------------

def _emit_transition_events(prev_m: int, cur_m: int, t_est: float, t_detect: float,
                            prob: float, out: list[DetectedEvent]) -> None:
    if prev_m == cur_m:
        return
    if prev_m == MOVING and cur_m != MOVING:
        out.append(DetectedEvent("wheel_stop", t_est, t_detect, prob))
    elif prev_m != MOVING and cur_m == MOVING:
        out.append(DetectedEvent("wheel_start", t_est, t_detect, prob))
    if prev_m != OPEN_CHIME and cur_m == OPEN_CHIME:
        out.append(DetectedEvent("open_start", t_est, t_detect, prob))
    elif prev_m == OPEN_CHIME and cur_m != OPEN_CHIME:
        out.append(DetectedEvent("open_end", t_est, t_detect, prob))
    if prev_m != CLOSE_CHIME and cur_m == CLOSE_CHIME:
        out.append(DetectedEvent("close_start", t_est, t_detect, prob))
    elif prev_m == CLOSE_CHIME and cur_m != CLOSE_CHIME:
        out.append(DetectedEvent("close_end", t_est, t_detect, prob))


def extract_events_from_path(path_mode: np.ndarray, dt: float = DT) -> list[DetectedEvent]:
    out: list[DetectedEvent] = []
    if len(path_mode) < 2:
        return out
    changes = np.flatnonzero(path_mode[1:] != path_mode[:-1]) + 1
    for k in changes:
        t = float(k) * dt
        _emit_transition_events(int(path_mode[k - 1]), int(path_mode[k]), t, t, 1.0, out)
    return out


def _crossing_time(p_series: np.ndarray, k_commit: int, dt: float, lookback: int = 8) -> float:
    """Strictly causal linear interpolation of the 0.5 crossing just before `k_commit`.

    When a Schmitt-trigger commits a transition at tick `k_commit` (`p >= enter_thresh`),
    walks back at most `lookback` ticks to find where `p` crossed 0.5, interpolating
    between bin centers `(j - 0.5) * dt` and `(j + 0.5) * dt` (Wait: boundary convention:
    if `p[j-1] < 0.5 <= p[j]`, the boundary is near `j * dt`).
    """
    lo = max(1, k_commit - lookback)
    for j in range(k_commit, lo - 1, -1):
        p0, p1 = float(p_series[j - 1]), float(p_series[j])
        if p0 < 0.5 <= p1:
            frac = (0.5 - p0) / max(p1 - p0, 1e-9)
            return (j - 0.5 + frac) * dt
    return float(k_commit) * dt


def extract_events_causal(post: np.ndarray, lag_ticks: int = 0, dt: float = DT,
                          enter_thresh: float = 0.65, exit_thresh: float = 0.35,
                          offline: bool = False) -> list[DetectedEvent]:
    """Causal online event detector with Schmitt-trigger hysteresis and causal 0.5-crossing interpolation.

    Bin `k` covers `[k * dt, (k + 1) * dt)` and its fixed-lag posterior `gamma_L[k]` becomes
    available at causal wall-clock time `t_detect = (k + lag_ticks + 1) * dt` (or `t_est`
    when `offline=True` for the full-ride smoother). Committing only once the target mode
    reaches `enter_thresh` (while current mode drops below `exit_thresh`) eliminates
    boundary chatter, while linearly interpolating the recent 0.5 crossing preserves exact
    sub-bin timing with zero future lookahead.
    """
    mp = mode_probs(post) if post.shape[1] == N_STATES else post
    T = len(mp)
    out: list[DetectedEvent] = []
    if T == 0:
        return out
    p_stopped_all = 1.0 - mp[:, MOVING]
    cur = int(np.argmax(mp[0]))
    for k in range(1, T):
        p_row = mp[k]
        if float(p_row[cur]) > exit_thresh:
            continue
        if cur == MOVING:
            p_stop = float(p_stopped_all[k])
            if p_stop >= enter_thresh:
                nxt = 1 + int(np.argmax(p_row[1:]))
                t_est = _crossing_time(p_stopped_all, k, dt)
                t_det = t_est if offline else float(k + lag_ticks + 1) * dt
                _emit_transition_events(cur, nxt, t_est, t_det, p_stop, out)
                cur = nxt
                continue
        nxt = int(np.argmax(p_row))
        if nxt != cur and float(p_row[nxt]) >= enter_thresh:
            # For leaving a stopped mode into MOVING, interpolate P(MOVING); else P(nxt)
            t_est = _crossing_time(mp[:, nxt], k, dt)
            t_det = t_est if offline else float(k + lag_ticks + 1) * dt
            _emit_transition_events(cur, nxt, t_est, t_det, float(p_row[nxt]), out)
            cur = nxt
    return out


def extract_1hz_baseline_events(res1: infer1hz.Result) -> tuple[list[DetectedEvent], list[DetectedEvent]]:
    filt_ev = extract_events_causal(res1.mode_p_now, lag_ticks=0, dt=1.0, enter_thresh=0.5)
    smooth_ev = extract_events_from_path(res1.path_mode, dt=1.0)
    return filt_ev, smooth_ev


# ---------------------------------------------------------------------------
# End-to-end inference for one recording
# ---------------------------------------------------------------------------

def infer(
    p: dict,
    f10: dict[str, np.ndarray],
    f1: dict,
    res1: infer1hz.Result,
    lags_s: tuple[float, ...] = (1.0, 2.0, 3.0),
) -> StopEventsResult:
    """Run 10 Hz causal filter, fixed-lag causal smoothers, and full-ride smoother."""
    A = transition_matrix(p)
    prior = initial_prior()
    T10 = len(f10["open_p1"])

    # 1. Strictly causal emissions -> 0-lag filter & fixed-lag smoothers
    a_c, h_c, pg_c = project_accel_causal(f10, f1, res1)
    pf_c, pfc_c, ps_c, ro_c = context_1hz_causal(res1, T10)
    ll_c = log_emissions(p, f10, a_c, h_c, pg_c, pf_c, pfc_c, ps_c, ro_c, use_offline_sway=False)
    alpha, b_c = forward_filter(ll_c, A, prior)

    gamma_lag: dict[int, np.ndarray] = {}
    events: dict[str, list[DetectedEvent]] = {
        "filt": extract_events_causal(alpha, lag_ticks=0, dt=DT),
    }
    for lag_s in lags_s:
        L = int(round(lag_s * HZ))
        gl = fixed_lag_smooth(alpha, b_c, A, L)
        gamma_lag[L] = gl
        events[f"lag{lag_s:g}s"] = extract_events_causal(gl, lag_ticks=L, dt=DT)

    # 2. Offline smoothed emissions -> full-ride marginal smoother + Viterbi
    a_s, h_s, pg_s = project_accel_smooth(f10, res1)
    pf_s, pfc_s, ps_s, ro_s = context_1hz_smooth(res1, T10)
    ll_s = log_emissions(p, f10, a_s, h_s, pg_s, pf_s, pfc_s, ps_s, ro_s, use_offline_sway=True)
    gamma_s, path_s = full_smooth_and_viterbi(ll_s, A, prior)
    # Extract smooth events from marginal mode posteriors (avoids Viterbi phase-collapse bias
    # on Erlang sub-state chains and gives sub-0.1 s linear 0.5-crossing interpolation).
    events["smooth"] = extract_events_causal(gamma_s, lag_ticks=0, dt=DT, offline=True)

    return StopEventsResult(alpha=alpha, gamma_lag=gamma_lag, gamma_smooth=gamma_s,
                            path_smooth=path_s, events=events)


# ---------------------------------------------------------------------------
# Evaluation against labelled stops, holds, modes.csv, and manual wheel taps
# ---------------------------------------------------------------------------

MATCH_TOL_S = 5.0
UNLABELLED_STOP_PAD_S = 15.0


def _ground_truth_events(rid: str, lab: FrameLabels) -> tuple[dict[str, list[tuple[float, str]]], dict[str, list[tuple[float, float]]]]:
    stops = label_load.stops(rid)
    holds = label_load.holds(rid)
    modes_ov = label_load.modes(rid)
    T = len(lab.phone)

    def ph_at(t: float) -> str:
        i = int(np.clip(round(t), 0, T - 1))
        return phone_state.STATES[int(lab.phone[i])]

    gt: dict[str, list[tuple[float, str]]] = {k: [] for k in EVENT_NAMES}
    ignore: dict[str, list[tuple[float, float]]] = {k: [] for k in EVENT_NAMES}

    if stops:
        t_ride0 = float(stops[0].times.min()) - MATCH_TOL_S
        t_ride1 = float(stops[-1].times.max()) + MATCH_TOL_S
        for k in EVENT_NAMES:
            ignore[k].append((-1e9, t_ride0))
            ignore[k].append((t_ride1, 1e9))

    for i, st in enumerate(stops):
        if np.isfinite(st.t_arrive):
            gt["wheel_stop"].append((float(st.t_arrive), ph_at(st.t_arrive)))
        elif i > 0:
            t_ref = float(st.times.min())
            ignore["wheel_stop"].append((t_ref - UNLABELLED_STOP_PAD_S, t_ref + 5.0))
        if np.isfinite(st.t_open):
            gt["open_start"].append((float(st.t_open), ph_at(st.t_open)))
        if np.isfinite(st.t_open_end):
            gt["open_end"].append((float(st.t_open_end), ph_at(st.t_open_end)))
        if np.isfinite(st.t_close):
            gt["close_start"].append((float(st.t_close), ph_at(st.t_close)))
        if np.isfinite(st.t_close_end):
            gt["close_end"].append((float(st.t_close_end), ph_at(st.t_close_end)))
        if np.isfinite(st.t_depart):
            gt["wheel_start"].append((float(st.t_depart), ph_at(st.t_depart)))
        elif i + 1 < len(stops):
            t_ref = float(st.times.max())
            ignore["wheel_start"].append((t_ref - 5.0, t_ref + UNLABELLED_STOP_PAD_S))

    for h in holds:
        gt["wheel_stop"].append((float(h.t_start), ph_at(h.t_start)))
        gt["wheel_start"].append((float(h.t_end), ph_at(h.t_end)))

    for a, b, name in modes_ov:
        if name == "unknown":
            for k in EVENT_NAMES:
                ignore[k].append((a - 2.0, b + 2.0))
        elif name == "open_chime":
            gt["open_start"].append((float(a), ph_at(a)))
            gt["open_end"].append((float(b), ph_at(b)))
        elif name == "close_chime":
            gt["close_start"].append((float(a), ph_at(a)))
            gt["close_end"].append((float(b), ph_at(b)))

    for k in EVENT_NAMES:
        pts = sorted(gt[k], key=lambda x: x[0])
        dedup: list[tuple[float, str]] = []
        for t, ph in pts:
            if not dedup or t - dedup[-1][0] > 1.0:
                dedup.append((t, ph))
        gt[k] = dedup

    return gt, ignore


def _in_any_span(t: float, spans: list[tuple[float, float]]) -> bool:
    return any(a <= t <= b for a, b in spans)


def evaluate_events(
    rid: str,
    lab: FrameLabels,
    preds_by_method: dict[str, list[DetectedEvent]],
) -> dict[str, dict[str, dict]]:
    gt, ignore = _ground_truth_events(rid, lab)
    stops = label_load.stops(rid)
    holds = label_load.holds(rid)
    modes_ov = label_load.modes(rid)
    # Track special subsets: manual taps, holds, door reopenings
    man_gt = {
        "wheel_stop": [float(st.t_arrive_manual) for st in stops if np.isfinite(st.t_arrive_manual)],
        "wheel_start": [float(st.t_depart_manual) for st in stops if np.isfinite(st.t_depart_manual)],
    }
    hold_gt = {
        "wheel_stop": [float(h.t_start) for h in holds],
        "wheel_start": [float(h.t_end) for h in holds],
    }
    reopen_gt = {
        "open_start": [float(a) for a, _, n in modes_ov if n == "open_chime"],
        "close_start": [float(a) for a, _, n in modes_ov if n == "close_chime"],
    }

    results: dict[str, dict[str, dict]] = {}
    for method, evs in preds_by_method.items():
        by_kind: dict[str, list[DetectedEvent]] = {k: [] for k in EVENT_NAMES}
        for e in evs:
            by_kind[e.kind].append(e)
        m_out: dict[str, dict] = {}
        for kind in EVENT_NAMES:
            gts = gt[kind]
            prs = by_kind[kind]
            pairs = []
            for gi, (tg, _) in enumerate(gts):
                for pi, ev in enumerate(prs):
                    d = abs(ev.t_est - tg)
                    if d <= MATCH_TOL_S:
                        pairs.append((d, gi, pi))
            pairs.sort()
            used_g, used_p = set(), set()
            errs, lats, phones = [], [], []
            for _, gi, pi in pairs:
                if gi in used_g or pi in used_p:
                    continue
                used_g.add(gi)
                used_p.add(pi)
                tg, ph = gts[gi]
                ev = prs[pi]
                errs.append(ev.t_est - tg)
                lats.append(ev.t_detect - tg)
                phones.append(ph)
            n_miss = len(gts) - len(used_g)
            n_fp = sum(1 for pi, ev in enumerate(prs)
                       if pi not in used_p and not _in_any_span(ev.t_est, ignore[kind]))
            m_out[kind] = {
                "n_gt": len(gts),
                "n_hit": len(used_g),
                "n_miss": n_miss,
                "n_fp": n_fp,
                "errs": errs,
                "lats": lats,
                "phones": phones,
            }
        # Manual tap diffs (pred - manual)
        m_out["_manual"] = {}
        for kind in ("wheel_stop", "wheel_start"):
            diffs = []
            for tm in man_gt[kind]:
                near = min((e.t_est - tm for e in by_kind[kind] if abs(e.t_est - tm) <= MATCH_TOL_S),
                           key=abs, default=None)
                if near is not None:
                    diffs.append(near)
            m_out["_manual"][kind] = (len(man_gt[kind]), diffs)
        # Signal holds recall
        m_out["_holds"] = {
            kind: (len(hold_gt[kind]),
                   sum(1 for th in hold_gt[kind] if any(abs(e.t_est - th) <= MATCH_TOL_S for e in by_kind[kind])))
            for kind in ("wheel_stop", "wheel_start")
        }
        # Door reopenings recall
        m_out["_reopen"] = {
            kind: (len(reopen_gt[kind]),
                   sum(1 for tr in reopen_gt[kind] if any(abs(e.t_est - tr) <= MATCH_TOL_S for e in by_kind[kind])))
            for kind in ("open_start", "close_start")
        }
        results[method] = m_out
    return results


# ---------------------------------------------------------------------------
# 10-fold CV runner
# ---------------------------------------------------------------------------

def _run_one_1hz(args: tuple[str, Path]) -> tuple[str, infer1hz.Result]:
    from common.recording import Recording
    from model import patterns, pf
    rid, pp = args
    p1 = json.loads(pp.read_text())
    f1 = frames.load(rid, check=False, exclude=("tone_spec", "accel_spec"))
    comb.preload_steady(f1, rid)
    pats = patterns.for_time(float(Recording(rid).unix(0.0)), p_skip_known=pf.PF_P_SKIP_KNOWN)
    res1 = infer1hz.infer(p1, f1, localise=True, patterns=pats)
    return rid, slim_1hz(res1)


DEFAULT_LAGS_S = (1.0, 2.0, 3.0)


def slim_1hz(res1: infer1hz.Result) -> infer1hz.Result:
    """Drop heavy unused fields from a 1 Hz Result so IPC/caching stays lightweight."""
    lv = None
    if res1.live is not None:
        lv = along.LiveTrace(
            factor=None, u=res1.live.u, known=res1.live.known, y=res1.live.y,
            u_frame=res1.live.u_frame, g_frame=res1.live.g_frame, p_g=res1.live.p_g,
        )
    return infer1hz.Result(
        v=res1.v, v_sd=res1.v_sd, v_filt=res1.v_filt,
        mode_p=res1.mode_p, path_mode=res1.path_mode, path_v=res1.path_v,
        path_regime=res1.path_regime, phone=res1.phone, loglik=res1.loglik,
        gamma=res1.gamma, alpha=res1.alpha, alpha_now=res1.alpha_now,
        along=res1.along, live=lv,
        rumble_offset=res1.rumble_offset, rumble_offset_live=res1.rumble_offset_live,
    )


def export_events_dict(
    res1: infer1hz.Result, res10: StopEventsResult, lags_s: tuple[float, ...] = DEFAULT_LAGS_S
) -> dict[str, list[dict]]:
    """Serialize detected stop events for all frequencies/lags into ride_view meta.json format."""
    ev1_f, ev1_s = extract_1hz_baseline_events(res1)
    by_method: dict[str, list[DetectedEvent]] = {
        "1hz_filt": ev1_f,
        "1hz_smooth": ev1_s,
        "10hz_filt": res10.events["filt"],
    }
    for s in lags_s:
        by_method[f"10hz_lag{s:g}s"] = res10.events[f"lag{s:g}s"]
    by_method["10hz_smooth"] = res10.events["smooth"]
    return {
        m: [{"k": e.kind, "t": round(float(e.t_est), 2), "td": round(float(e.t_detect), 2)} for e in evs]
        for m, evs in by_method.items()
    }


def _infer_one_stop_events(args: tuple[str, dict, infer1hz.Result, tuple[float, ...], Path | None]) -> dict:
    from model import ride_view
    rid, p10, res1, lags_s, run = args
    f10 = frames10hz.load(rid, check=False)
    f1 = frames.load(rid, check=False, exclude=("tone_spec", "accel_spec"))
    lab = frame_labels(rid)
    ev1_f, ev1_s = extract_1hz_baseline_events(res1)
    res10 = infer(p10, f10, f1, res1, lags_s=lags_s)
    if run is not None:
        ride_view.write_stop_events(rid, export_events_dict(res1, res10, lags_s=lags_s), run)
    preds = {
        "1hz_filt": ev1_f,
        "1hz_smooth": ev1_s,
        "10hz_filt": res10.events["filt"],
        "10hz_smooth": res10.events["smooth"],
    }
    for s in lags_s:
        preds[f"10hz_lag{s:g}s"] = res10.events[f"lag{s:g}s"]
    return evaluate_events(rid, lab, preds)


def run_cv_for_run(
    ids: list[str],
    folds: list[list[str]],
    res1_by_rid: dict[str, infer1hz.Result],
    run: Path | None,
    jobs: int,
    lags_s: tuple[float, ...] = DEFAULT_LAGS_S,
    by_phone: bool = False,
) -> list[dict]:
    """Fit 10 Hz stop-event HMM per CV fold, infer each held-out ride in parallel, optionally
    attach `stop_events` to each ride's `<run>/rides/<id>/meta.json`, and print the CV summary."""
    f10_by_rid = {rid: frames10hz.load(rid, check=False) for rid in ids}
    L = {rid: frame_labels(rid) for rid in ids}
    params_by_rid: dict[str, dict] = {}
    for test_ids in folds:
        test_set = set(test_ids)
        train_ids = [r for r in ids if r not in test_set]
        p10 = fit(train_ids, f10_by_rid, res1_by_rid, labels_by_rid=L)
        for rid in test_ids:
            params_by_rid[rid] = p10
    del f10_by_rid, L

    tasks = [(rid, params_by_rid[rid], res1_by_rid[rid], lags_s, run) for rid in ids]
    if jobs == 1 or len(ids) == 1:
        all_evals = [_infer_one_stop_events(t) for t in tasks]
    else:
        with parallel.pool(min(jobs, len(ids))) as ex:
            all_evals = list(ex.map(_infer_one_stop_events, tasks))

    methods = ["1hz_filt", "1hz_smooth", "10hz_filt"] + [f"10hz_lag{s:g}s" for s in lags_s] + ["10hz_smooth"]
    print_summary(all_evals, methods, by_phone=by_phone)
    return all_evals


def _load_or_fit_1hz(ids: list[str], folds: list[list[str]], jobs: int,
                     use_cache: bool = True) -> dict[str, infer1hz.Result]:
    import pipeline as main_pipe

    cache_path = paths.derived("stop_events", f"cv1hz_f{len(folds)}_{len(ids)}.pkl")
    if use_cache and cache_path.exists():
        with cache_path.open("rb") as fh:
            cached = pickle.load(fh)
        if set(cached.keys()) == set(ids):
            print(f"loaded cached 1 Hz CV inference ({len(ids)} rides) from {cache_path.name}", flush=True)
            return cached

    L = {rid: frame_labels(rid) for rid in ids}
    is_loo = len(folds) == len(ids) and all(len(fl) == 1 for fl in folds)
    param_paths: dict[str, Path] = {}
    missing_folds = []
    for k, fl in enumerate(folds):
        pp = paths.CV_PARAMS / (f"without-{fl[0]}.json" if is_loo else f"fold-{k}.json")
        if not pp.exists():
            missing_folds.append(k)
        for rid in fl:
            param_paths[rid] = pp

    if missing_folds:
        from model import fit as fit1hz
        print(f"fitting {len(missing_folds)} missing 1 Hz fold(s)...", flush=True)
        F_all = {}
        for rid in ids:
            f = frames.load(rid, check=False, exclude=("tone_spec", "accel_spec"))
            comb.preload_steady(f, rid)
            F_all[rid] = f
        F_list = [F_all[i] for i in ids]
        L_list = [L[i] for i in ids]
        pre_comb = fit1hz.precompute_comb(F_list, L_list)
        main_pipe._fit_folds(ids, folds, F_all, L, pre_comb, jobs)

    print(f"running 1 Hz CV inference on {len(ids)} rides ({jobs} workers)...", flush=True)
    tasks = [(rid, param_paths[rid]) for rid in ids]
    out: dict[str, infer1hz.Result] = {}
    if jobs == 1:
        for item in tasks:
            r, res = _run_one_1hz(item)
            out[r] = res
    else:
        with parallel.pool(min(jobs, len(ids))) as ex:
            for r, res in ex.map(_run_one_1hz, tasks):
                out[r] = res
    if use_cache:
        with cache_path.open("wb") as fh:
            pickle.dump(out, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return out


def fit_final(ids: list[str], p1_path: Path, jobs: int) -> dict:
    """The parameters fitted on every recording in `ids`, for the app: what `params/all.json`
    keeps under "stop_events". `p1_path`: the 1 Hz model (fitted on the same recordings) whose
    gyro frame, speed context and rumble offset they are fitted on top of."""
    frames10hz.build_all(ids, False, jobs)
    tasks = [(rid, p1_path) for rid in ids]
    if jobs == 1 or len(ids) == 1:
        res1_by_rid = dict(map(_run_one_1hz, tasks))
    else:
        with parallel.pool(min(jobs, len(ids))) as ex:
            res1_by_rid = dict(ex.map(_run_one_1hz, tasks))
    return fit(ids, {rid: frames10hz.load(rid, check=False) for rid in ids}, res1_by_rid,
               labels_by_rid={rid: frame_labels(rid) for rid in ids})


def print_summary(all_evals: list[dict[str, dict[str, dict]]], methods: list[str],
                  by_phone: bool = False) -> None:
    print("\n" + "=" * 116)
    print(f"{'method':14s} {'event':12s} {'hit/gt':>9s} {'rec':>6s} {'FP':>4s} "
          f"{'bias':>7s} {'|err|med':>8s} {'p90':>6s} {'p95':>6s} {'<=0.25s':>7s} {'<=0.55s':>7s} "
          f"{'lat med':>8s} {'lat p90':>8s}")
    print("-" * 116)
    for kind in EVENT_NAMES:
        for method in methods:
            n_gt = sum(e[method][kind]["n_gt"] for e in all_evals)
            n_hit = sum(e[method][kind]["n_hit"] for e in all_evals)
            n_fp = sum(e[method][kind]["n_fp"] for e in all_evals)
            errs = np.array([v for e in all_evals for v in e[method][kind]["errs"]], dtype=np.float64)
            lats = np.array([v for e in all_evals for v in e[method][kind]["lats"]], dtype=np.float64)
            rec = n_hit / n_gt if n_gt else 0.0
            if len(errs):
                ae = np.abs(errs)
                print(f"{method:14s} {kind:12s} {n_hit:4d}/{n_gt:<4d} {rec:6.1%} {n_fp:4d} "
                      f"{np.median(errs):+6.2f}s {np.median(ae):7.2f}s {np.percentile(ae, 90):5.2f}s "
                      f"{np.percentile(ae, 95):5.2f}s {np.mean(ae <= 0.25):7.1%} {np.mean(ae <= 0.55):7.1%} "
                      f"{np.median(lats):+7.2f}s {np.percentile(lats, 90):+7.2f}s")
            else:
                print(f"{method:14s} {kind:12s} {n_hit:4d}/{n_gt:<4d} {rec:6.1%} {n_fp:4d}")
        print("-" * 116)

    if by_phone:
        print("\nWheel-stop / wheel-start |err| median (p90) by phone state:")
        for kind in ("wheel_stop", "wheel_start"):
            print(f"  {kind}:")
            for method in methods:
                parts = []
                for ph in phone_state.STATES:
                    vals = np.abs([
                        v for e in all_evals
                        for v, p_s in zip(e[method][kind]["errs"], e[method][kind]["phones"])
                        if p_s == ph
                    ])
                    if len(vals):
                        parts.append(f"{ph} (n={len(vals):3d}): {np.median(vals):.2f}s (p90 {np.percentile(vals, 90):.2f}s)")
                print(f"    {method:14s}  " + " | ".join(parts))

        print("\nEdge cases & sensor-independent manual wheel taps:")
        for method in methods:
            h_ws_t = sum(e[method]["_holds"]["wheel_stop"][0] for e in all_evals)
            h_ws_h = sum(e[method]["_holds"]["wheel_stop"][1] for e in all_evals)
            h_wd_t = sum(e[method]["_holds"]["wheel_start"][0] for e in all_evals)
            h_wd_h = sum(e[method]["_holds"]["wheel_start"][1] for e in all_evals)
            ro_o_t = sum(e[method]["_reopen"]["open_start"][0] for e in all_evals)
            ro_o_h = sum(e[method]["_reopen"]["open_start"][1] for e in all_evals)
            ro_c_t = sum(e[method]["_reopen"]["close_start"][0] for e in all_evals)
            ro_c_h = sum(e[method]["_reopen"]["close_start"][1] for e in all_evals)
            ma = np.array([v for e in all_evals for v in e[method]["_manual"]["wheel_stop"][1]], float)
            md = np.array([v for e in all_evals for v in e[method]["_manual"]["wheel_start"][1]], float)
            ma_s = f"{np.median(ma):+.2f}s (IQR {np.percentile(ma, 75)-np.percentile(ma, 25):.2f}s)" if len(ma) else "n/a"
            md_s = f"{np.median(md):+.2f}s (IQR {np.percentile(md, 75)-np.percentile(md, 25):.2f}s)" if len(md) else "n/a"
            print(f"  {method:14s} holds ws={h_ws_h}/{h_ws_t} wd={h_wd_h}/{h_wd_t} | "
                  f"reopen open={ro_o_h}/{ro_o_t} close={ro_c_h}/{ro_c_t} | "
                  f"manual-tap pred-man arr={ma_s} dep={md_s}")


def main() -> None:
    import pipeline as main_pipe

    ap = argparse.ArgumentParser(description="10-fold CV evaluation of 10 Hz stop-event filter & smoother")
    ap.add_argument("--folds", type=int, default=main_pipe.DEFAULT_FOLDS)
    ap.add_argument("--lags", type=str, default="1.0,2.0,3.0", help="Comma-separated fixed-lag smoother lags in seconds")
    ap.add_argument("--jobs", type=int, default=parallel.default_jobs())
    ap.add_argument("--recompute-10hz", action="store_true")
    ap.add_argument("--recompute-1hz", action="store_true")
    ap.add_argument("--final", action="store_true",
                    help="fit on every labelled recording into params/all.json, leaving its 1 Hz model as it is")
    args = ap.parse_args()

    lags_s = tuple(float(x) for x in args.lags.split(",") if x.strip())
    ids = paths.labelled_ids()
    frames.build_all(ids, False, args.jobs)
    comb.build_steady_all(ids, False, args.jobs)
    frames10hz.build_all(ids, args.recompute_10hz, args.jobs)

    if args.final:
        if not ids:
            raise SystemExit("no labelled recordings here: `just sync-recordings` gets the labels")
        path = paths.PARAMS / "all.json"
        p1 = json.loads(path.read_text())
        p1["stop_events"] = fit_final(ids, path, args.jobs)
        main_pipe.save_json(path, p1)
        print("wrote stop_events to", path)
        return

    L = {rid: frame_labels(rid) for rid in ids}
    folds = main_pipe.assign_folds(ids, L, args.folds)
    res1_by_rid = _load_or_fit_1hz(ids, folds, args.jobs, use_cache=not args.recompute_1hz)

    print(f"running {len(folds)}-fold CV for 10 Hz stop-event HMM ({args.jobs} workers)...", flush=True)
    run_cv_for_run(ids, folds, res1_by_rid, run=None, jobs=args.jobs, lags_s=lags_s, by_phone=True)


if __name__ == "__main__":
    main()
