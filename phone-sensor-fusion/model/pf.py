"""1 Hz Rao-Blackwellized particle-filter localiser (online + offline hindsight).

Unifies Layer 1 (exact mode, regime, speed HMM in `model/infer.py`) and Layer 2
(continuous track position, car offset inside the consist, and GTFS stop patterns) around
a single `[C, K]` cluster-particle cloud (`_PFCloud`):

Online (`OnlinePF`, driven directly by `model/infer.py` when `localise=True`, or via
`localise_online` for accel-free ablation variants):
- Exact online Layer 1 HMM (`along.Live` + `RumbleLive` + all emissions, with strict
  `WHEEL_LAG` dual-horizon causality), coupled bidirectionally at 1 Hz with the particle
  filter via exact joint marginalization:
      P(i, v) proportional to w_pre[i] * p_v_pre[v] * p(yaw_t | s_phone_i, v)
  so resting gyro yaw both localises particles and (once locked onto a tight cluster)
  directly refines Layer 1's filtered speed belief.
- Strictly causal 1 Hz resting gyro yaw (`causal_yaw_rate`, zero trailing lookahead).
- Rao-Blackwellized GTFS stop patterns (`log_w_pat[C, K, M]`).
- Initializes 52 `(station, direction)` clusters on the first confirmed door chime,
  stratified across car offset `delta in [-85, +85] m`.
- Coarse-to-fine curvature-smoothed yaw emissions driven by per-cluster particle spread,
  plus bounded 1 Hz compass heading guarded against static backwards compasses.
- Exact deterministic stop expansion merging identical `(station, dir)` targets, cluster
  pruning, dynamic particle budget reallocation (capped at `K_MAX_CLUSTER`), and
  per-cluster systematic ESS resampling with Common Random Numbers (CRN).
- 1-leg causal stop-time rewind (`REWIND_DELAY_S` into arriving door-chime stops):
  re-projects Layer 1 strictly causally up to that second (respecting `WHEEL_LAG` and
  refreshing causal rumble offset) and replays just the last leg from the previous stop's
  particle checkpoint.

Offline hindsight (`localise_hindsight`):
- Consumes Layer 1's offline-smoothed speeds, modes, heading, and cross-track yaw.
- Extracts at most one candidate stop per smoothed standing or confirmed 2-s door-chime
  interval, tagged with whether a confirmed door chime occurred.
- Reuses the same `[C, K]` `_PFCloud` engine (without per-particle `scale_p`, at fixed
  `K_OFFLINE` particles per cluster) with deterministic sequence expansion over next-station
  and false-stop options at every stop (zero genetic drift between competing paths, exact
  `P(path | all data)`), returning a `stations.Localisation` plus continuous 1 Hz `s_smooth`
  and posterior `delta_smooth`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import TYPE_CHECKING

import numpy as np
from scipy import ndimage

from common.dsp import quat_conj, quat_mul, quat_rotate
from features import motion, phone_state
from labels.frames import CLOSE_CHIME, MOVING, OPEN_CHIME
from maps import track as trackmod
from model import along, emissions, patterns as patmod, states, stations

if TYPE_CHECKING:
    from model.infer import Result

# ---- Shared particle filter hyperparameters ----
N_TOTAL = 2080             # online particle budget (52 clusters x 40 particles)
K_INIT = 40                # initial online particles per (station, direction) cluster
K_MAX_CLUSTER = 200        # max online particles per cluster once pruned
K_OFFLINE = 32             # fixed offline particles per surviving stop-sequence cluster
OFFLINE_MAX_CLUSTERS = 64  # cap on surviving stop-sequence clusters offline
CLUSTER_PRUNE_NATS = 14.0  # prune cluster if W_c < max(W) - this
ONLINE_CHILD_PRUNE_NATS = 9.0  # drop <1e-4 ghost hops from an already-peaked parent at online stops
ESS_RATIO = 0.5            # resample within cluster if ESS < ESS_RATIO * K
PF_P_SKIP_KNOWN = 0.01     # skip probability inside known GTFS stop patterns

# Car offset within a 7-car (~175 m) Caltrain consist
DELTA_MAX_M = 85.0
DELTA_RESAMPLE_JITTER_M = 3.0
DELTA_HANDLED_WALK_SD_M = 1.5

# Position & online leg odometry-scale dynamics while moving
POS_STEP_NOISE_M = 0.30    # per sqrt(m) travelled
SCALE_SD = 0.025           # stationary sd of slowly wandering online leg odometry scale
SCALE_TAU_S = 90.0         # correlation time of odometry scale (s)
VSD_POS_FACTOR = 0.5       # extra position noise proportional to Layer 1's v_sd * dt

# Door-chime and silent station stop model
MIN_LEG_M = 200.0          # must move past visited station by this much before scoring a new stop
PASS_MARGIN_M = 400.0      # metres past a station before applying p_skip while moving
SPOT_SNAP_SD_M = 15.0      # platform spotting jitter when snapping u_train to a station stop
STOP_CORE_WEIGHT = 0.7
STOP_CORE_MIN_SD_M = 45.0
STOP_CORE_REL_SD = 0.012
STOP_TAIL_MIN_B_M = 120.0
STOP_TAIL_REL_B = 0.05
P_CHIME_OFF_STATION = 1e-8 # likelihood ratio of a confirmed door chime occurring away from any station
P_UNEXPLAINED_STOP = 1e-9  # deep floor so a large leg error still cleanly beats a far-ahead ghost skip
P_UNSERVED_STOP = 1e-4     # penalty for stopping at a station not in a known pattern
SILENT_STOP_MIN_S = 25     # online silent stand duration before checking silent station stop
SILENT_STOP_TOL_M = 200.0
P_SILENT_STOP = 0.95       # online prior that a >=25 s stand right on an unpassed platform is a real stop
OFFLINE_P_SILENT_REAL = 0.05  # offline prior that a >=10 s chimeless stand is a real stop (vs signal hold)
TERMINUS_OVERSHOOT_M = 300.0
REWIND_DELAY_S = 4         # seconds into arriving door-chime stop before running 1-leg causal rewind

# Coarse-to-fine yaw smoothing based on per-cluster particle spread
SIGMA_LEVELS_M = (0.0, 25.0, 50.0, 100.0, 200.0, 400.0)
YAW_SPREAD_SCALE = 1.5     # maps cluster std * sqrt(K_init / K) -> curvature smoothing sigma (m)
YAW_SD = stations.YAW_SD
YAW_CROSS_SD = stations.YAW_CROSS_SD
YAW_OUTLIER = stations.YAW_OUTLIER
YAW_OUTLIER_SD = 0.05      # rad/s: wide Gaussian outlier floor
YAW_WEIGHT = stations.YAW_WEIGHT
YAW_CROSS_WEIGHT = 0.1     # held-phone lateral accel yaw gets half the weight of resting gyro yaw
YAW_FEEDBACK_MIN_CURV = 1.5e-4  # 1/m: skip yaw speed feedback on essentially straight track
MIN_YAW_CROSS_V = along.CROSS_MIN_V

# Bounded 1 Hz compass heading (mirrors stations.py's bad-compass guard)
MIN_MAG_ACCURACY = stations.MIN_MAG_ACCURACY
HEADING_SD = stations.HEADING_SD
HEADING_P_BAD = stations.HEADING_P_BAD
HEADING_VS_ANY = float(stations.HEADING_VS_ANY)
HEADING_EMA_MAX_N = 60.0   # rolling window (s) for heading residual EMA

OPEN_CHIME_ST = states.idx(OPEN_CHIME)
CLOSE_CHIME_ST = states.idx(CLOSE_CHIME)
DOOR_D0, DOOR_D1, DOOR_D2 = emissions.DOOR_STATES
V_GRID = np.r_[0.0, states.V_MOVING]  # [153] unique speeds (0 + 152 moving)
STATE_TO_VGRID = np.r_[np.zeros(states.N_STOPPED, dtype=np.int32),
                       np.tile(np.arange(1, states.N_V + 1, dtype=np.int32), states.N_R)]
_DIR_SIGN = np.array([1.0, -1.0], dtype=np.float64)


class CurvaturePyramid:
    """Precomputed Gaussian-smoothed curvature (mean, std) at multiple spatial scales
    plus track compass heading for both SOUTH (dir 0) and NORTH (dir 1) tracks."""

    def __init__(self, tr: trackmod.Line, levels: tuple[float, ...] = SIGMA_LEVELS_M):
        self.levels = np.asarray(levels, dtype=np.float64)
        self.s0 = np.empty(2, dtype=np.float64)
        self.inv_step = np.empty(2, dtype=np.float64)
        self.n_s = np.empty(2, dtype=np.intp)
        self.k_mean: list[np.ndarray] = []
        self.k_std: list[np.ndarray] = []
        self.h_sin: list[np.ndarray] = []
        self.h_cos: list[np.ndarray] = []
        for d, direction in enumerate((trackmod.SOUTH, trackmod.NORTH)):
            prof = tr.profile(direction)
            info = prof._uniform_s
            assert info is not None, "profile must be uniformly sampled"
            s0, inv = info
            step = 1.0 / inv
            self.s0[d] = s0
            self.inv_step[d] = inv
            self.n_s[d] = len(prof.curvature)
            h_rad = np.radians((prof.heading.astype(np.float64) + (0.0 if direction > 0 else 180.0)) % 360.0)
            self.h_sin.append(np.sin(h_rad))
            self.h_cos.append(np.cos(h_rad))
            curv = direction * prof.curvature.astype(np.float64)
            curv2 = curv * curv
            km = np.empty((len(self.levels), len(curv)), dtype=np.float64)
            ks = np.empty((len(self.levels), len(curv)), dtype=np.float64)
            for li, sig_m in enumerate(self.levels):
                if sig_m <= 0.0:
                    km[li] = curv
                    ks[li] = 0.0
                else:
                    sig_px = sig_m / step
                    m = ndimage.gaussian_filter1d(curv, sig_px, mode="nearest")
                    m2 = ndimage.gaussian_filter1d(curv2, sig_px, mode="nearest")
                    km[li] = m
                    ks[li] = np.sqrt(np.maximum(m2 - m * m, 0.0))
            self.k_mean.append(km)
            self.k_std.append(ks)

    def heading_deg(self, d_p: np.ndarray, s_m: np.ndarray) -> np.ndarray:
        """Vectorized track compass heading (degrees true) at `(d_p[i], s_m[i])`."""
        out = np.empty(len(s_m), dtype=np.float64)
        for d in (0, 1):
            mask = (d_p == d)
            if not mask.any():
                continue
            n_max = self.n_s[d] - 1
            u = np.clip((s_m[mask] - self.s0[d]) * self.inv_step[d], 0.0, float(n_max))
            i0 = np.minimum(u.astype(np.intp), n_max - 1)
            f = u - i0
            hs, hc = self.h_sin[d], self.h_cos[d]
            out[mask] = np.degrees(np.arctan2(hs[i0] + f * (hs[i0 + 1] - hs[i0]),
                                              hc[i0] + f * (hc[i0 + 1] - hc[i0]))) % 360.0
        return out

    def query(self, d_p: np.ndarray, s_m: np.ndarray, sigma_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized bilinear lookup in `(s_m, sigma_m)` for each particle."""
        P = len(s_m)
        out_m = np.empty(P, dtype=np.float64)
        out_s = np.empty(P, dtype=np.float64)
        lv = self.levels
        n_lv = len(lv)
        sig_c = np.clip(sigma_m, lv[0], lv[-1])
        li_hi = np.clip(np.searchsorted(lv, sig_c, side="right"), 1, n_lv - 1)
        li_lo = li_hi - 1
        w_hi = (sig_c - lv[li_lo]) / np.maximum(lv[li_hi] - lv[li_lo], 1e-9)
        w_lo = 1.0 - w_hi

        for d in (0, 1):
            mask = (d_p == d)
            if not mask.any():
                continue
            n_max = self.n_s[d] - 1
            u = np.clip((s_m[mask] - self.s0[d]) * self.inv_step[d], 0.0, float(n_max))
            i0 = np.minimum(u.astype(np.intp), n_max - 1)
            i1 = i0 + 1
            f = u - i0
            f1 = 1.0 - f
            lo, hi = li_lo[mask], li_hi[mask]
            wl, wh = w_lo[mask], w_hi[mask]
            km, ks = self.k_mean[d], self.k_std[d]
            out_m[mask] = (wl * (f1 * km[lo, i0] + f * km[lo, i1])
                           + wh * (f1 * km[hi, i0] + f * km[hi, i1]))
            out_s[mask] = (wl * (f1 * ks[lo, i0] + f * ks[lo, i1])
                           + wh * (f1 * ks[hi, i0] + f * ks[hi, i1]))
        return out_m, out_s


_PYRAMID_CACHE: dict[int, CurvaturePyramid] = {}


def get_pyramid(tr: trackmod.Line) -> CurvaturePyramid:
    key = id(tr)
    pyr = _PYRAMID_CACHE.get(key)
    if pyr is None:
        pyr = CurvaturePyramid(tr)
        _PYRAMID_CACHE[key] = pyr
    return pyr


def _systematic_pick(w: np.ndarray, u_sys: np.ndarray) -> np.ndarray:
    """Systematic resampling indices given normalized 1-D weights `w` and stratified `u_sys`."""
    cdf = np.cumsum(w)
    cdf[-1] = 1.0
    return np.minimum(np.searchsorted(cdf, u_sys), len(w) - 1)


def _lse(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    with np.errstate(divide="ignore"):
        out = np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True)) + m
    return np.squeeze(out, axis=axis)


def _stop_match_loglik(err_m: np.ndarray, leg_m: np.ndarray, log_l_avg: float) -> np.ndarray:
    """Dimensionless log-likelihood ratio of arriving at a station with position error
    `err_m` after a leg of length `leg_m` (Gaussian core + Laplace tail + unexplained floor,
    multiplied by L_avg)."""
    sd = np.maximum(STOP_CORE_MIN_SD_M, STOP_CORE_REL_SD * leg_m)
    b = np.maximum(STOP_TAIL_MIN_B_M, STOP_TAIL_REL_B * leg_m)
    core = (math.log(STOP_CORE_WEIGHT) - 0.5 * (err_m / sd) ** 2
            - np.log(sd * math.sqrt(2.0 * math.pi)))
    tail = (math.log1p(-STOP_CORE_WEIGHT) - np.abs(err_m) / b
            - np.log(2.0 * b))
    ll_lr = np.logaddexp(core, tail) + log_l_avg
    return np.logaddexp(ll_lr, math.log(P_UNEXPLAINED_STOP))


def _yaw_loglik(y_obs: float, pred: np.ndarray, sd_eff: np.ndarray, weight: float) -> np.ndarray:
    """Properly normalized robust Gaussian+outlier yaw log-likelihood, weighted by `weight`."""
    inv_s2pi = 1.0 / math.sqrt(2.0 * math.pi)
    core = (1.0 - YAW_OUTLIER) * np.exp(-0.5 * ((y_obs - pred) / sd_eff) ** 2) * (inv_s2pi / sd_eff)
    out = YAW_OUTLIER * math.exp(-0.5 * (y_obs / YAW_OUTLIER_SD) ** 2) * (inv_s2pi / YAW_OUTLIER_SD)
    return weight * np.log(core + out)


def causal_yaw_rate(f: dict, phone: np.ndarray, T: int) -> np.ndarray:
    """[T] strictly causal resting gyro yaw rate (rad/s, positive = left turn) using only
    frames `<= k`: drops the leading 2 s after putting the phone down and rejects frames
    with pickup rotation (`turn >= 0.08` rad)."""
    yaw_gyro = np.full(T, np.nan, dtype=np.float64)
    if T <= 2 or "live_q" not in f or "acc_live" not in f:
        return yaw_gyro
    lq = np.asarray(f["live_q"][:T], dtype=np.float64)
    acc = np.asarray(f["acc_live"][:T], dtype=np.float64)
    ok = np.asarray(f["live_ok"][:T], dtype=bool) if "live_ok" in f else np.ones(T, dtype=bool)
    dq = quat_mul(lq[1:], quat_conj(lq[:-1]))
    dq_pos = np.where(dq[:, 3:4] < 0.0, -dq, dq)
    vn = np.linalg.norm(dq_pos[:, :3], axis=1)
    ang = 2.0 * np.arctan2(vn, dq_pos[:, 3])
    rotvec = dq_pos[:, :3] * np.where(vn > 1e-12, ang / np.maximum(vn, 1e-12), 2.0)[:, None]
    acc_mid = 0.5 * (acc[:-1] + acc[1:])
    up_mid = -acc_mid / np.maximum(np.linalg.norm(acc_mid, axis=1, keepdims=True), 1e-9)
    y_step = (rotvec * up_mid).sum(axis=1)
    turn = along.turned(lq)
    rest_b = (phone[:T] == phone_state.RESTING)
    causal_rest = ok[1:] & ok[:-1] & rest_b[1:] & rest_b[:-1] & (turn[:-1] < 0.08)
    causal_rest[1:] &= rest_b[:-2]
    causal_rest[0] = False
    yaw_gyro[1:] = np.where(causal_rest, y_step, np.nan)
    return yaw_gyro


@dataclass
class _TrackTables:
    """Precomputed station ordering and GTFS stop-pattern skip tables for a track line."""
    pats: tuple[patmod.StopPattern, ...]
    n_st: int
    M: int
    u_stand: np.ndarray        # [2, n_st]
    st_of: np.ndarray          # [2, n_st]
    ord_of: np.ndarray         # [2, n_st]
    pat_dir: np.ndarray        # [M]
    pat_priors: np.ndarray     # [M]
    pat_serves_ord: np.ndarray # [M, n_st] bool
    pat_last_ord: np.ndarray   # [M]
    per_ord_skip: np.ndarray   # [M, n_st]
    cum_skip: np.ndarray       # [M, n_st]
    cs_om1: np.ndarray         # [M, n_st] cum_skip[:, max(o - 1, 0)]
    unserved_pen: np.ndarray   # [M, n_st]
    o_grid: np.ndarray         # [n_st]
    log_l_avg: float


def _build_track_tables(
    tr: trackmod.Line,
    pats: tuple[patmod.StopPattern, ...] | list[patmod.StopPattern] | None,
    p_skip_known: float | None = PF_P_SKIP_KNOWN,
) -> _TrackTables:
    n_st = len(tr.stations)
    pats_tuple = patmod.unknown_only(n_st, p_skip=stations.P_SKIP) if pats is None else tuple(pats)
    M = len(pats_tuple)

    u_stand = np.empty((2, n_st), dtype=np.float64)
    st_of = np.empty((2, n_st), dtype=np.int32)
    ord_of = np.empty((2, n_st), dtype=np.int32)
    u_stand[0] = tr.stand(trackmod.SOUTH)
    st_of[0] = np.arange(n_st, dtype=np.int32)
    ord_of[0] = np.arange(n_st, dtype=np.int32)
    u_stand[1] = -tr.stand(trackmod.NORTH)[::-1]
    st_of[1] = np.arange(n_st - 1, -1, -1, dtype=np.int32)
    ord_of[1] = np.arange(n_st - 1, -1, -1, dtype=np.int32)

    pat_dir = np.array([pat.direction for pat in pats_tuple], dtype=np.int32)
    pat_priors = np.array([pat.prior for pat in pats_tuple], dtype=np.float64)
    pat_priors /= pat_priors.sum()
    pat_serves_ord = np.zeros((M, n_st), dtype=bool)
    pat_last_ord = np.zeros(M, dtype=np.int32)
    pat_log_skip = np.zeros(M, dtype=np.float64)
    for m_i, pat in enumerate(pats_tuple):
        d = pat.direction
        ords = [int(ord_of[d, s]) for s in pat.stops]
        pat_serves_ord[m_i, ords] = True
        pat_last_ord[m_i] = max(ords)
        ps = pat.p_skip
        if p_skip_known is not None and not pat.is_unknown:
            ps = min(ps, p_skip_known)
        pat_log_skip[m_i] = math.log(ps) if ps > 0 else -1e9
    per_ord_skip = np.where(pat_serves_ord, pat_log_skip[:, None], 0.0)
    cum_skip = np.cumsum(per_ord_skip, axis=1)
    o_grid = np.arange(n_st, dtype=np.int32)
    cs_om1 = cum_skip[:, np.maximum(o_grid - 1, 0)]
    unserved_pen = np.where(pat_serves_ord, 0.0, math.log(P_UNSERVED_STOP))
    log_l_avg = math.log(float(tr.length_m / max(n_st - 1, 1)))

    return _TrackTables(
        pats=pats_tuple, n_st=n_st, M=M, u_stand=u_stand, st_of=st_of, ord_of=ord_of,
        pat_dir=pat_dir, pat_priors=pat_priors, pat_serves_ord=pat_serves_ord,
        pat_last_ord=pat_last_ord, per_ord_skip=per_ord_skip, cum_skip=cum_skip,
        cs_om1=cs_om1, unserved_pen=unserved_pen, o_grid=o_grid, log_l_avg=log_l_avg,
    )


@dataclass
class OnlineLocalisation:
    """Strictly causal 1 Hz localisation output from `OnlinePF`."""
    now_p: np.ndarray           # [T, n_stations, 2] P(last visited station, dir) per second
    pattern_p: np.ndarray       # [T, M] P(stop pattern) per second
    t_stop: np.ndarray          # [J] frames of causal stops snapped by PF
    leg_m: np.ndarray           # [J-1] filtered distances between those stops
    s_mean: np.ndarray          # [T] posterior mean track s_m (train center), nan before start
    s_sd: np.ndarray            # [T] posterior sd of track s_m
    delta_mean: np.ndarray      # [T] posterior mean car offset (m)
    delta_sd: np.ndarray        # [T] posterior sd of car offset (m)
    patterns: tuple[patmod.StopPattern, ...]
    t_start: int | None


@dataclass
class HindsightResult:
    """Offline hindsight localisation output from `localise_hindsight`."""
    loc: stations.Localisation
    is_chime_stop: np.ndarray   # [J] bool: whether candidate stop j had a confirmed door chime
    s_smooth: np.ndarray        # [T] continuous 1 Hz smoothed track s_m (train center, MAP path)
    delta_smooth: float         # posterior mean car offset (m)
    delta_smooth_sd: float      # posterior sd of car offset (m)
    n_seq_final: int            # number of surviving sequence hypotheses at end of ride
    elapsed_s: float


class _PFCloud:
    """Shared `[C, K]` Rao-Blackwellized cluster-particle cloud used by both online PF
    (`OnlinePF`) and offline hindsight (`localise_hindsight`)."""

    def __init__(
        self,
        tr: trackmod.Line,
        tbl: _TrackTables,
        *,
        k_init: int,
        k_max: int,
        n_total: int,
        scale_sd: float,
        track_history: bool,
        seed: int = 0,
    ):
        self.pyr = get_pyramid(tr)
        self.tbl = tbl
        self.k_init = k_init
        self.k_max = k_max
        self.n_total = n_total
        self.scale_sd = scale_sd
        self.track_history = track_history
        self.rng = np.random.default_rng(seed)
        self.scale_phi = math.exp(-states.DT / SCALE_TAU_S) if scale_sd > 0.0 else 0.0
        self.scale_innov = (scale_sd * math.sqrt(max(1.0 - self.scale_phi ** 2, 0.0))
                            if scale_sd > 0.0 else 0.0)
        self.log_off = math.log(P_CHIME_OFF_STATION)

        self.active = False
        self.C = 0
        self.K = k_init
        self.seq_d = np.empty(0, dtype=np.int32)
        self.seq_hist: list[tuple[int, ...]] | None = [] if track_history else None
        self.vis_ord = np.empty(0, dtype=np.int32)
        self.seq_logw = np.empty(0, dtype=np.float64)
        self.u_train = np.empty((0, 0), dtype=np.float64)
        self.delta_p = np.empty((0, 0), dtype=np.float64)
        self.scale_p = np.empty((0, 0), dtype=np.float64)
        self.pass_ord = np.empty((0, 0), dtype=np.int32)
        self.log_w_pat = np.empty((0, 0, tbl.M), dtype=np.float64)
        self.log_w_rel = np.empty((0, 0), dtype=np.float64)
        self.h_ema_z2 = np.empty((0, 0), dtype=np.float64)
        self.h_cnt = np.empty((0, 0), dtype=np.float64)
        self.h_applied = np.empty((0, 0), dtype=np.float64)

    def init_clusters(self):
        """Initialize 52 `(station, direction)` clusters stratified in car offset `delta`."""
        tbl = self.tbl
        init_list = []
        for d in (0, 1):
            for st in range(tbl.n_st):
                o = int(tbl.ord_of[d, st])
                lwp = np.full(tbl.M, -np.inf, dtype=np.float64)
                for m_i, pat in enumerate(tbl.pats):
                    if pat.direction == d and tbl.pat_serves_ord[m_i, o]:
                        lwp[m_i] = math.log(tbl.pat_priors[m_i]) - math.log(len(pat.stops))
                wc = float(_lse(lwp, axis=0))
                if not math.isfinite(wc):
                    continue
                lwp -= wc
                init_list.append((d, st, o, wc, lwp))

        C = len(init_list)
        K = max(1, min(self.k_init, self.n_total // max(C, 1)))
        self.C, self.K = C, K
        self.seq_d = np.array([x[0] for x in init_list], dtype=np.int32)
        self.seq_hist = [(int(x[1]),) for x in init_list] if self.track_history else None
        self.vis_ord = np.array([x[2] for x in init_list], dtype=np.int32)
        self.seq_logw = np.array([x[3] for x in init_list], dtype=np.float64)
        self.seq_logw -= float(_lse(self.seq_logw, axis=0))

        delta_grid = np.linspace(-DELTA_MAX_M, DELTA_MAX_M, K)
        sc0 = (np.clip(1.0 + self.rng.normal(0.0, self.scale_sd, K), 0.9, 1.1)
               if self.scale_sd > 0.0 else np.ones(K, dtype=np.float64))
        self.u_train = np.broadcast_to(tbl.u_stand[self.seq_d, self.vis_ord][:, None], (C, K)).copy()
        self.delta_p = np.broadcast_to(delta_grid[None, :], (C, K)).copy()
        self.scale_p = np.broadcast_to(sc0[None, :], (C, K)).copy()
        self.pass_ord = np.broadcast_to(self.vis_ord[:, None], (C, K)).copy()
        self.log_w_pat = np.stack([np.broadcast_to(x[4][None, :], (K, tbl.M)) for x in init_list], axis=0).copy()
        self.log_w_rel = np.full((C, K), -math.log(K), dtype=np.float64)
        self.h_ema_z2 = np.zeros((C, K), dtype=np.float64)
        self.h_cnt = np.zeros((C, K), dtype=np.float64)
        self.h_applied = np.zeros((C, K), dtype=np.float64)
        self.active = True

    def snapshot(self) -> tuple:
        if not self.active:
            return (False,)
        return (
            True, self.C, self.K,
            self.seq_d.copy(), self.vis_ord.copy(), self.seq_logw.copy(),
            self.u_train.copy(), self.delta_p.copy(), self.scale_p.copy(), self.pass_ord.copy(),
            self.log_w_pat.copy(), self.log_w_rel.copy(),
            self.h_ema_z2.copy(), self.h_cnt.copy(), self.h_applied.copy(),
        )

    def restore(self, snap: tuple):
        if not snap[0]:
            self.active = False
            return
        (self.active, self.C, self.K,
         self.seq_d, self.vis_ord, self.seq_logw,
         self.u_train, self.delta_p, self.scale_p, self.pass_ord,
         self.log_w_pat, self.log_w_rel,
         self.h_ema_z2, self.h_cnt, self.h_applied) = (
            True, snap[1], snap[2], *(a.copy() for a in snap[3:])
        )

    def has_moved_min_leg(self) -> bool:
        if not self.active:
            return False
        u_vis = self.tbl.u_stand[self.seq_d, self.vis_ord][:, None]
        return bool(np.any((self.u_train - u_vis) > MIN_LEG_M))

    def _reweight(self, dl: np.ndarray):
        """Fold per-particle log-likelihood increments `dl [C, K]` into `seq_logw` and `log_w_rel`."""
        log_inc = _lse(self.log_w_rel + dl, axis=1)
        self.seq_logw += log_inc
        self.log_w_rel = self.log_w_rel + dl - log_inc[:, None]

    def propagate(self, v_prev: float, v_cur: float, v_cur_sd: float, p_mov: float, handled: bool):
        """Advance `scale_p`, `u_train`, and `delta_p` using Common Random Numbers across clusters."""
        K = self.K
        ds_nom = 0.5 * (v_prev + v_cur) * states.DT if p_mov >= 0.5 else 0.0
        if self.scale_sd > 0.0:
            sc_eps = self.rng.normal(0.0, self.scale_innov, K)
            self.scale_p = np.clip(1.0 + self.scale_phi * (self.scale_p - 1.0) + sc_eps[None, :], 0.85, 1.15)
        if ds_nom > 0.0:
            pos_sd = math.hypot(POS_STEP_NOISE_M * math.sqrt(ds_nom), VSD_POS_FACTOR * v_cur_sd * states.DT)
            pos_eps = self.rng.normal(0.0, pos_sd, K)
            self.u_train = self.u_train + ds_nom * self.scale_p + pos_eps[None, :]
        if handled:
            walk_eps = self.rng.normal(0.0, DELTA_HANDLED_WALK_SD_M, K)
            self.delta_p = np.clip(self.delta_p + walk_eps[None, :], -DELTA_MAX_M, DELTA_MAX_M)

    def score_yaw(
        self,
        y_obs: float,
        y_sd: float,
        y_wt: float,
        v_cur: float,
        *,
        al_step: np.ndarray | None = None,
        is_cross: bool = False,
        do_yaw_fb: bool = False,
    ) -> np.ndarray | None:
        """Coarse-to-fine curvature-smoothed yaw update. When `al_step` is given (online),
        marginalizes exactly over active Layer 1 speeds and optionally returns an updated
        `al_post` via locked-cluster yaw->speed feedback."""
        C, K = self.C, self.K
        s_phone = _DIR_SIGN[self.seq_d][:, None] * (self.u_train + self.delta_p)
        w_rel = np.exp(self.log_w_rel)
        mean_c = np.sum(w_rel * s_phone, axis=1)
        std_c = np.sqrt(np.maximum(np.sum(w_rel * (s_phone - mean_c[:, None]) ** 2, axis=1), 0.0))
        sigma_c = np.clip(YAW_SPREAD_SCALE * std_c * math.sqrt(self.k_init / max(K, 1)),
                          0.0, SIGMA_LEVELS_M[-1])
        km, ks = self.pyr.query(np.repeat(self.seq_d, K), s_phone.ravel(), np.repeat(sigma_c, K))
        km, ks = km.reshape(C, K), ks.reshape(C, K)

        if al_step is None:
            sd_eff = np.hypot(y_sd, ks * v_cur)
            self._reweight(_yaw_loglik(y_obs, km * v_cur, sd_eff, y_wt))
            return None

        N_ST, N_V = states.N_STOPPED, states.N_V
        p_v_pre = np.empty(len(V_GRID), dtype=np.float64)
        p_v_pre[0] = float(al_step[:N_ST].sum())
        p_v_pre[1:] = al_step[N_ST:].reshape(states.N_R, N_V).sum(axis=0)
        act_v = np.flatnonzero(p_v_pre > 1e-6)
        v_act = V_GRID[act_v]
        log_pv_act = np.log(p_v_pre[act_v])
        v_eff = (v_act * v_act) / v_cur if is_cross else v_act
        sd_i = np.hypot(y_sd, ks * v_cur)[:, :, None]
        ll_iv = _yaw_loglik(y_obs, km[:, :, None] * v_eff[None, None, :], sd_i, y_wt)
        ll_y = _lse(ll_iv + log_pv_act[None, None, :], axis=2)

        al_out = al_step
        sp = np.exp(self.seq_logw - float(_lse(self.seq_logw, axis=0)))
        top_c = int(np.argmax(sp))
        if (do_yaw_fb and (not is_cross)
                and float(sp[top_c]) > 0.9 and float(std_c[top_c]) < 100.0
                and float(w_rel[top_c] @ np.abs(km[top_c])) > YAW_FEEDBACK_MIN_CURV):
            log_L_act = _lse(ll_iv[top_c] + self.log_w_rel[top_c, :, None], axis=0)
            log_L_act -= float(log_L_act.max())
            fac_v = np.zeros(len(V_GRID), dtype=np.float64)
            fac_v[act_v] = np.exp(log_L_act)
            a_post = al_step * fac_v[STATE_TO_VGRID]
            s_post = float(a_post.sum())
            if s_post > 0.0:
                al_out = a_post / s_post

        self._reweight(ll_y)
        return al_out

    def score_heading(self, h_obs: float):
        """Bounded 1 Hz compass heading update guarded against static bad compasses."""
        C, K = self.C, self.K
        s_phone = _DIR_SIGN[self.seq_d][:, None] * (self.u_train + self.delta_p)
        h_pred = self.pyr.heading_deg(np.repeat(self.seq_d, K), s_phone.ravel()).reshape(C, K)
        diff = (h_obs - h_pred + 180.0) % 360.0 - 180.0
        z2 = (diff / HEADING_SD) ** 2
        self.h_cnt = self.h_cnt + 1.0
        alpha_h = 1.0 / np.minimum(self.h_cnt, HEADING_EMA_MAX_N)
        self.h_ema_z2 = (1.0 - alpha_h) * self.h_ema_z2 + alpha_h * z2
        like_h = np.exp(-0.5 * self.h_ema_z2)
        L_head = np.log((1.0 - HEADING_P_BAD) * like_h * math.exp(HEADING_VS_ANY) + HEADING_P_BAD)
        dl_h = L_head - self.h_applied
        self.h_applied = L_head
        self._reweight(dl_h)

    def score_passing_and_terminus(self):
        """Apply pattern skip penalties when crossing stations and penalize terminus overshoot."""
        tbl = self.tbl
        C, K = self.C, self.K
        while True:
            nxt = self.pass_ord + 1
            u_nxt = tbl.u_stand[self.seq_d[:, None], np.minimum(nxt, tbl.n_st - 1)]
            crossed = (nxt < tbl.n_st) & (self.u_train > u_nxt + PASS_MARGIN_M)
            if not crossed.any():
                break
            ci, ki = np.nonzero(crossed)
            co = nxt[ci, ki]
            self.pass_ord[ci, ki] = co
            skip_pen = tbl.per_ord_skip[:, co].T
            overshot = co[:, None] > tbl.pat_last_ord[None, :]
            new_lwp = self.log_w_pat[ci, ki] + skip_pen + np.where(overshot, -20.0, 0.0)
            lse_p = _lse(new_lwp, axis=1)
            finite = np.isfinite(lse_p)
            dl_p = np.zeros((C, K), dtype=np.float64)
            dl_p[ci, ki] = np.where(finite, lse_p, -1e9)
            if finite.any():
                self.log_w_pat[ci[finite], ki[finite]] = new_lwp[finite] - lse_p[finite, None]
            self._reweight(dl_p)

        u_last_pat = tbl.u_stand[self.seq_d][:, tbl.pat_last_ord]
        past_end = ((tbl.pat_dir[None, :] == self.seq_d[:, None])[:, None, :]
                    & (self.u_train[:, :, None] > u_last_pat[:, None, :] + TERMINUS_OVERSHOOT_M))
        if past_end.any():
            ci, ki = np.nonzero(past_end.any(axis=2))
            new_lwp = self.log_w_pat[ci, ki] + np.where(past_end[ci, ki], -0.5, 0.0)
            lse_e = _lse(new_lwp, axis=1)
            finite = np.isfinite(lse_e)
            dl_e = np.zeros((C, K), dtype=np.float64)
            dl_e[ci, ki] = np.where(finite, lse_e, -1e9)
            if finite.any():
                self.log_w_pat[ci[finite], ki[finite]] = new_lwp[finite] - lse_e[finite, None]
            self._reweight(dl_e)

    def _score_stop_options(
        self,
        is_chime: bool,
        *,
        online_silent: bool,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Compute `(ll_opts [C, K, n_st + 1], cand_pat_delta [C, K, M, n_st])` for all
        next-station options (`0..n_st-1`) plus off-station/no-stop (`n_st`)."""
        tbl = self.tbl
        C, K = self.C, self.K
        valid_o = tbl.o_grid[None, :] > self.vis_ord[:, None]
        u_st_c = tbl.u_stand[self.seq_d]
        u_vis_c = tbl.u_stand[self.seq_d, self.vis_ord]
        leg_c = np.maximum(u_st_c - u_vis_c[:, None], 100.0)
        err_c = self.u_train[:, :, None] - u_st_c[:, None, :]

        if not self.track_history:
            moved = (self.u_train - u_vis_c[:, None]) > MIN_LEG_M
            if not moved.any():
                return None
        else:
            moved = np.ones((C, K), dtype=bool)

        cs_pc = tbl.cum_skip[:, self.pass_ord].transpose(1, 2, 0)
        delta_skip = tbl.cs_om1[None, None, :, :] - cs_pc[:, :, :, None]
        if not is_chime:
            delta_skip = np.minimum(delta_skip, 0.0)
        cand_pat_delta = delta_skip + tbl.unserved_pen[None, None, :, :]
        ll_pat = _lse(self.log_w_pat[:, :, :, None] + cand_pat_delta, axis=2)

        if online_silent:
            near = (valid_o[:, None, :] & moved[:, :, None]
                    & (np.abs(err_c) <= SILENT_STOP_TOL_M)
                    & (self.pass_ord[:, :, None] < tbl.o_grid[None, None, :]))
            ll_st = np.where(near, math.log(P_SILENT_STOP) + ll_pat, -np.inf)
            ll_off = np.where(near.any(axis=2, keepdims=True), math.log(1.0 - P_SILENT_STOP), 0.0)
        else:
            ll_dist = np.where(
                valid_o[:, None, :] & moved[:, :, None],
                _stop_match_loglik(err_c, leg_c[:, None, :], tbl.log_l_avg),
                -np.inf,
            )
            ll_real_prior = 0.0 if is_chime else math.log(OFFLINE_P_SILENT_REAL)
            ll_st = np.where(valid_o[:, None, :] & moved[:, :, None], ll_real_prior + ll_dist + ll_pat, -np.inf)
            if not is_chime:
                ll_st = np.where(self.pass_ord[:, :, None] < tbl.o_grid[None, None, :], ll_st, -np.inf)
            ll_false = self.log_off if is_chime else math.log(1.0 - OFFLINE_P_SILENT_REAL)
            ll_off = np.where(moved[:, :, None], ll_false, 0.0)

        return np.concatenate([ll_st, ll_off], axis=2), cand_pat_delta

    _CLUSTER_ATTRS = ("seq_d", "vis_ord", "seq_logw", "u_train", "delta_p", "scale_p",
                      "pass_ord", "log_w_pat", "log_w_rel", "h_ema_z2", "h_cnt", "h_applied")
    _PARTICLE_ATTRS = ("u_train", "delta_p", "scale_p", "pass_ord", "log_w_pat",
                       "h_ema_z2", "h_cnt", "h_applied")

    def _gather_expanded_clusters(
        self,
        groups: list[tuple[float, int, int, tuple[int, ...] | None, list[tuple[int, int]]]],
        ll_opts: np.ndarray,
        cand_pat_delta: np.ndarray,
        K_new: int,
    ):
        """Resample each surviving expanded cluster group into `[C_new, K_new]` arrays."""
        tbl = self.tbl
        C_new, K, n_st, M = len(groups), self.K, tbl.n_st, tbl.M
        u_sys = (np.arange(K_new, dtype=np.float64) + self.rng.random()) / K_new
        jitter = self.rng.normal(0.0, DELTA_RESAMPLE_JITTER_M, K_new)
        snap_eps = self.rng.normal(0.0, SPOT_SNAP_SD_M, K_new)

        n_d = np.empty(C_new, dtype=np.int32)
        n_vo = np.empty(C_new, dtype=np.int32)
        n_sw = np.empty(C_new, dtype=np.float64)
        n_hist: list[tuple[int, ...]] | None = [] if self.track_history else None
        out = {a: np.empty((C_new, K_new, M) if a == "log_w_pat" else (C_new, K_new),
                           dtype=getattr(self, a).dtype) for a in self._PARTICLE_ATTRS}

        for ni, (tot_sw, d_c, tgt_o, hist_c, members) in enumerate(groups):
            n_d[ni], n_vo[ni], n_sw[ni] = d_c, tgt_o, tot_sw
            if n_hist is not None:
                n_hist.append(hist_c)
            if len(members) == 1:
                pc, opt = members[0]
                lw_c = self.log_w_rel[pc] + ll_opts[pc, :, opt]
                w_c = np.exp(lw_c - float(_lse(lw_c, axis=0)))
                pick = _systematic_pick(w_c / w_c.sum(), u_sys)
                for a in ("delta_p", "scale_p", "h_ema_z2", "h_cnt", "h_applied"):
                    out[a][ni] = getattr(self, a)[pc, pick]
                out["delta_p"][ni] = np.clip(out["delta_p"][ni] + jitter, -DELTA_MAX_M, DELTA_MAX_M)
                if opt < n_st:
                    out["u_train"][ni] = tbl.u_stand[d_c, opt] + snap_eps
                    out["pass_ord"][ni] = opt
                    lwp_up = self.log_w_pat[pc, pick] + cand_pat_delta[pc, pick, :, opt]
                    out["log_w_pat"][ni] = lwp_up - _lse(lwp_up, axis=1)[:, None]
                else:
                    out["u_train"][ni] = self.u_train[pc, pick]
                    out["pass_ord"][ni] = self.pass_ord[pc, pick]
                    out["log_w_pat"][ni] = self.log_w_pat[pc, pick]
            else:
                n_m = len(members)
                pool_lw = np.empty(n_m * K, dtype=np.float64)
                pool = {a: np.empty((n_m * K, M) if a == "log_w_pat" else (n_m * K,),
                                    dtype=getattr(self, a).dtype) for a in self._PARTICLE_ATTRS}
                for mi, (pc, opt) in enumerate(members):
                    sl = slice(mi * K, (mi + 1) * K)
                    pool_lw[sl] = self.seq_logw[pc] + self.log_w_rel[pc] + ll_opts[pc, :, opt]
                    for a in ("delta_p", "scale_p", "h_ema_z2", "h_cnt", "h_applied"):
                        pool[a][sl] = getattr(self, a)[pc]
                    if opt < n_st:
                        pool["u_train"][sl] = tbl.u_stand[d_c, opt]
                        pool["pass_ord"][sl] = opt
                        lwp_up = self.log_w_pat[pc] + cand_pat_delta[pc, :, :, opt]
                        pool["log_w_pat"][sl] = lwp_up - _lse(lwp_up, axis=1)[:, None]
                    else:
                        pool["u_train"][sl] = self.u_train[pc]
                        pool["pass_ord"][sl] = self.pass_ord[pc]
                        pool["log_w_pat"][sl] = self.log_w_pat[pc]
                w_pool = np.exp(pool_lw - float(_lse(pool_lw, axis=0)))
                pick = _systematic_pick(w_pool / w_pool.sum(), u_sys)
                for a in self._PARTICLE_ATTRS:
                    out[a][ni] = pool[a][pick]
                if any(m[1] < n_st for m in members):
                    out["u_train"][ni] += snap_eps
                out["delta_p"][ni] = np.clip(out["delta_p"][ni] + jitter, -DELTA_MAX_M, DELTA_MAX_M)

        self.C, self.K = C_new, K_new
        self.seq_d, self.vis_ord, self.seq_hist = n_d, n_vo, n_hist
        self.seq_logw = n_sw - float(_lse(n_sw, axis=0))
        self.log_w_rel = np.full((C_new, K_new), -math.log(K_new), dtype=np.float64)
        for a, arr in out.items():
            setattr(self, a, arr)

    def expand_stop(self, is_chime: bool, *, online_silent: bool = False):
        """Deterministic exact stop expansion: online merges identical `(dir, vis_ord)`
        clusters; offline keeps distinct stop-sequence histories up to `OFFLINE_MAX_CLUSTERS`."""
        scored = self._score_stop_options(is_chime, online_silent=online_silent)
        if scored is None:
            return
        ll_opts, cand_pat_delta = scored
        log_inc = _lse(self.log_w_rel[:, :, None] + ll_opts, axis=1)
        cand_sw = self.seq_logw[:, None] + log_inc
        max_sw = float(np.max(cand_sw))
        if not math.isfinite(max_sw):
            return
        thresh = max_sw - CLUSTER_PRUNE_NATS
        n_st = self.tbl.n_st

        if self.track_history:
            flat_sw = cand_sw.ravel()
            keep_flat = np.flatnonzero(np.isfinite(flat_sw) & (flat_sw >= thresh))
            if not len(keep_flat):
                keep_flat = np.array([int(np.argmax(flat_sw))])
            keep_flat = keep_flat[np.argsort(-flat_sw[keep_flat])[:OFFLINE_MAX_CLUSTERS]]
            stride = n_st + 1
            groups = []
            for fi in keep_flat:
                pc, opt = int(fi // stride), int(fi % stride)
                d_c = int(self.seq_d[pc])
                tgt_o = opt if opt < n_st else int(self.vis_ord[pc])
                st_tok = int(self.tbl.st_of[d_c, opt]) if opt < n_st else -1
                groups.append((float(flat_sw[fi]), d_c, tgt_o, self.seq_hist[pc] + (st_tok,), [(pc, opt)]))
            self._gather_expanded_clusters(groups, ll_opts, cand_pat_delta, self.K)
        else:
            parent_best = np.max(log_inc, axis=1)
            by_key: dict[tuple[int, int], list[tuple[int, int, float]]] = {}
            for ci in range(self.C):
                d_c = int(self.seq_d[ci])
                p_thresh = float(parent_best[ci]) - ONLINE_CHILD_PRUNE_NATS
                for opt in range(n_st + 1):
                    sw = float(cand_sw[ci, opt])
                    if not math.isfinite(sw) or sw < thresh or float(log_inc[ci, opt]) < p_thresh:
                        continue
                    tgt_o = opt if opt < n_st else int(self.vis_ord[ci])
                    by_key.setdefault((d_c, tgt_o), []).append((ci, opt, sw))
            merged = sorted(
                ((float(_lse(np.array([m[2] for m in ms]), axis=0)), d_c, tgt_o, None, [(m[0], m[1]) for m in ms])
                 for (d_c, tgt_o), ms in by_key.items()),
                key=lambda x: -x[0],
            )
            top_sw = merged[0][0]
            groups = [g for g in merged if g[0] >= top_sw - CLUSTER_PRUNE_NATS][:52]
            K_new = min(self.k_max, max(1, self.n_total // len(groups)))
            self._gather_expanded_clusters(groups, ll_opts, cand_pat_delta, K_new)

    def normalize_and_resample(self, *, do_resample: bool = True, allow_resize: bool = True):
        """Normalize cluster weights, prune dead clusters, optionally reallocate particle
        budget `K`, and run per-cluster systematic ESS resampling."""
        sw_max = float(np.max(self.seq_logw))
        if not math.isfinite(sw_max):
            self.seq_logw[:] = -math.log(max(self.C, 1))
        else:
            self.seq_logw -= float(_lse(self.seq_logw, axis=0))
        if not do_resample:
            return

        max_sw = float(np.max(self.seq_logw))
        alive = np.isfinite(self.seq_logw) & (self.seq_logw >= max_sw - CLUSTER_PRUNE_NATS)
        if not alive.any():
            alive[int(np.argmax(self.seq_logw))] = True
        if not alive.all():
            aidx = np.flatnonzero(alive)
            self.C = len(aidx)
            if self.seq_hist is not None:
                self.seq_hist = [self.seq_hist[i] for i in aidx]
            for a in self._CLUSTER_ATTRS:
                setattr(self, a, getattr(self, a)[aidx])
            self.seq_logw -= float(_lse(self.seq_logw, axis=0))

        K = self.K
        K_tgt = min(self.k_max, max(1, self.n_total // self.C)) if allow_resize else K
        w_rel = np.exp(self.log_w_rel)
        if K_tgt != K:
            u_sys = (np.arange(K_tgt, dtype=np.float64) + self.rng.random()) / K_tgt
            jitter = self.rng.normal(0.0, DELTA_RESAMPLE_JITTER_M, K_tgt)
            picks = np.array([_systematic_pick(w_rel[ci], u_sys) for ci in range(self.C)], dtype=np.intp)
            rows = np.arange(self.C)[:, None]
            for a in self._PARTICLE_ATTRS:
                setattr(self, a, getattr(self, a)[rows, picks])
            self.delta_p = np.clip(self.delta_p + jitter[None, :], -DELTA_MAX_M, DELTA_MAX_M)
            self.K = K_tgt
            self.log_w_rel = np.full((self.C, K_tgt), -math.log(K_tgt), dtype=np.float64)
            return

        ess = 1.0 / np.maximum(np.sum(w_rel * w_rel, axis=1), 1e-30)
        low_ess = np.flatnonzero(ess < ESS_RATIO * K)
        if len(low_ess):
            u_sys = (np.arange(K, dtype=np.float64) + self.rng.random()) / K
            jitter = self.rng.normal(0.0, DELTA_RESAMPLE_JITTER_M, K)
            for ci in low_ess:
                pick = _systematic_pick(w_rel[ci], u_sys)
                for a in self._PARTICLE_ATTRS:
                    arr = getattr(self, a)
                    arr[ci] = arr[ci, pick]
                self.delta_p[ci] = np.clip(self.delta_p[ci] + jitter, -DELTA_MAX_M, DELTA_MAX_M)
                self.log_w_rel[ci] = -math.log(K)


class OnlinePF:
    """Stateful 1 Hz Rao-Blackwellized particle filter coupled with Layer 1's forward HMM.
    Owns both the `_PFCloud` and the causal boarding / door-cycle / silent-stop state."""

    def __init__(
        self,
        f: dict,
        phone: np.ndarray,
        T: int,
        pats: tuple[patmod.StopPattern, ...] | list[patmod.StopPattern] | None = None,
        *,
        use_yaw: bool = True,
        use_gyro_yaw: bool = True,
        use_heading: bool = True,
        yaw_feedback: bool = True,
        n_total: int = N_TOTAL,
        k_init: int = K_INIT,
        seed: int = 0,
        scale_sd: float = SCALE_SD,
        p_skip_known: float | None = PF_P_SKIP_KNOWN,
    ):
        self.tr = trackmod.load()
        self.tbl = _build_track_tables(self.tr, pats, p_skip_known)
        self.n_st = self.tbl.n_st
        self.M = self.tbl.M
        self.pats = self.tbl.pats
        self.T = T
        self.use_yaw = use_yaw
        self.use_heading = use_heading
        self.yaw_feedback = yaw_feedback

        self.cloud = _PFCloud(
            self.tr, self.tbl, k_init=k_init, k_max=K_MAX_CLUSTER, n_total=n_total,
            scale_sd=scale_sd, track_history=False, seed=seed,
        )
        self.phone_list = phone[:T].tolist()
        self.yaw_gyro = causal_yaw_rate(f, phone, T) if (use_yaw and use_gyro_yaw) else np.full(T, np.nan, dtype=np.float64)
        self.has_att = use_heading and ("att_q" in f) and ("live_q" in f)
        self.att_q = f["att_q"][:T].astype(np.float64) if self.has_att else None
        self.lq = f["live_q"][:T].astype(np.float64) if self.has_att else None
        self.mag_acc = np.asarray(f["mag_accuracy"])[:T] if (self.has_att and "mag_accuracy" in f) else None

        # Causal boarding & door-cycle / silent-stop state machine
        self.t_chime0 = stations.start(f)
        self.t_start: int | None = None
        self.t_stops: list[int] = []
        self.in_door_cycle = False
        self.stand_s_cnt = 0
        self.had_door_this_stand = False

    @property
    def active(self) -> bool:
        return self.cloud.active

    @property
    def rng(self) -> np.random.Generator:
        return self.cloud.rng

    def snapshot(self) -> tuple:
        return (self.cloud.snapshot(), self.in_door_cycle, self.stand_s_cnt, self.had_door_this_stand)

    def restore(self, snap: tuple):
        cloud_snap, self.in_door_cycle, self.stand_s_cnt, self.had_door_this_stand = snap
        self.cloud.restore(cloud_snap)

    def observe_frame0(self, al0: np.ndarray, *, record_stops: bool = True) -> bool:
        """Initialize stop-trigger state at frame 0; activate particles if boarding starts at t=0."""
        p_door0 = float(al0[DOOR_D0]) + float(al0[DOOR_D1]) + float(al0[DOOR_D2])
        self.in_door_cycle = p_door0 > 0.5
        self.stand_s_cnt = 0
        self.had_door_this_stand = self.in_door_cycle
        self.cloud.active = False
        if self.t_chime0 is not None and self.t_chime0 == 0 and p_door0 > 0.5:
            self.cloud.init_clusters()
            if record_stops:
                self.t_start = 0
                self.t_stops.append(0)
            return True
        return False

    def maybe_activate(self, t_idx: int, al_post: np.ndarray, *, record_stops: bool = True) -> bool:
        """Activate particles once the first confirmed boarding door chime is reached."""
        if self.cloud.active or self.t_chime0 is None or t_idx < self.t_chime0:
            return False
        p_door = float(al_post[DOOR_D0]) + float(al_post[DOOR_D1]) + float(al_post[DOOR_D2])
        if p_door > 0.5:
            self.in_door_cycle = True
            self.had_door_this_stand = True
            self.cloud.init_clusters()
            if record_stops:
                self.t_start = t_idx
                self.t_stops.append(t_idx)
            return True
        return False

    def step_cloud(
        self,
        t_step: int,
        v_prev: float,
        al_step: np.ndarray,
        yc_obs_num: float,
        u3_obs: np.ndarray | None,
        *,
        do_door_snap: bool,
        do_silent_snap: bool,
        do_yaw_fb: bool,
        do_resample: bool = True,
    ) -> np.ndarray:
        """Advance the particle cloud for step `t_step -> t_step + 1` and return `al_post`."""
        V = states.V
        v_cur = float(al_step @ V)
        v_cur_sd = math.sqrt(max(float(al_step @ (V * V)) - v_cur * v_cur, 0.0))
        p_mov_cur = float(al_step[states.N_STOPPED:].sum())

        self.cloud.propagate(v_prev, v_cur, v_cur_sd, p_mov_cur,
                             handled=(self.phone_list[t_step + 1] == phone_state.HANDLED))

        y_obs, y_sd, y_wt, is_cross = math.nan, math.nan, YAW_WEIGHT, False
        if self.use_yaw:
            if math.isfinite(float(self.yaw_gyro[t_step + 1])):
                y_obs, y_sd, y_wt = float(self.yaw_gyro[t_step + 1]), YAW_SD, YAW_WEIGHT
            elif math.isfinite(yc_obs_num) and v_cur > MIN_YAW_CROSS_V:
                y_obs, y_sd, y_wt, is_cross = float(yc_obs_num) / v_cur, YAW_CROSS_SD, YAW_CROSS_WEIGHT, True

        al_out = al_step
        if math.isfinite(y_obs):
            al_out = self.cloud.score_yaw(
                y_obs, y_sd, y_wt, v_cur,
                al_step=al_step, is_cross=is_cross, do_yaw_fb=do_yaw_fb,
            )

        if (self.has_att and u3_obs is not None and math.isfinite(float(u3_obs[0]))
                and (self.mag_acc is None or int(self.mag_acc[t_step]) >= MIN_MAG_ACCURACY)):
            world = quat_rotate(
                self.att_q[t_step:t_step + 1],
                quat_rotate(quat_conj(self.lq[t_step:t_step + 1]), u3_obs[None, :]),
            )
            h_obs = float((math.degrees(math.atan2(-world[0, 1], world[0, 0])) + trackmod.DECLINATION_DEG) % 360.0)
            self.cloud.score_heading(h_obs)

        if do_door_snap:
            self.cloud.expand_stop(is_chime=True)
        elif do_silent_snap:
            self.cloud.expand_stop(is_chime=False, online_silent=True)

        self.cloud.score_passing_and_terminus()
        self.cloud.normalize_and_resample(do_resample=do_resample, allow_resize=True)
        return al_out

    def advance(
        self,
        t_step: int,
        v_prev: float,
        al_step: np.ndarray,
        yc_obs_num: float,
        u3_obs: np.ndarray | None,
        *,
        do_yaw_fb: bool | None = None,
        do_resample: bool = True,
        record_stops: bool = True,
    ) -> tuple[np.ndarray, bool]:
        """Update door-cycle / silent-stop triggers and step the cloud when active.
        Returns `(al_post, had_moved_door)`."""
        if not self.cloud.active:
            return al_step, False

        p_ch = float(al_step[OPEN_CHIME_ST]) + float(al_step[CLOSE_CHIME_ST])
        door_rising = (not self.in_door_cycle) and (p_ch > 0.5)
        if p_ch > 0.5:
            self.in_door_cycle = True
            self.had_door_this_stand = True
        elif (float(al_step[DOOR_D0]) + float(al_step[DOOR_D1]) + float(al_step[DOOR_D2])) < 0.2:
            self.in_door_cycle = False

        if float(al_step[states.N_STOPPED:].sum()) < 0.5:
            self.stand_s_cnt += 1
        else:
            self.stand_s_cnt = 0
            self.had_door_this_stand = False
        do_silent = (self.stand_s_cnt == SILENT_STOP_MIN_S) and (not self.had_door_this_stand)

        moved = self.cloud.has_moved_min_leg()
        had_moved_door = door_rising and moved
        if record_stops and (door_rising or do_silent) and moved:
            self.t_stops.append(t_step + 1)

        al_post = self.step_cloud(
            t_step, v_prev, al_step, yc_obs_num, u3_obs,
            do_door_snap=door_rising,
            do_silent_snap=do_silent,
            do_yaw_fb=self.yaw_feedback if do_yaw_fb is None else do_yaw_fb,
            do_resample=do_resample,
        )
        return al_post, had_moved_door

    def record_frame(
        self,
        t_idx: int,
        now_p: np.ndarray,
        pattern_p: np.ndarray,
        s_mean: np.ndarray,
        s_sd: np.ndarray,
        delta_mean: np.ndarray,
        delta_sd: np.ndarray,
    ):
        """Write current 1 Hz marginal beliefs into output buffers at `t_idx`."""
        cl = self.cloud
        if not cl.active:
            pattern_p[t_idx] = self.tbl.pat_priors
            return
        sp = np.exp(cl.seq_logw - float(_lse(cl.seq_logw, axis=0)))
        sp /= sp.sum()
        st_cur = self.tbl.st_of[cl.seq_d, cl.vis_ord]
        np.add.at(now_p[t_idx], (st_cur, cl.seq_d), sp)
        w_ck = sp[:, None] * np.exp(cl.log_w_rel)
        pp = np.einsum("ck,ckm->m", w_ck, np.exp(cl.log_w_pat))
        ps = float(pp.sum())
        pattern_p[t_idx] = pp / ps if ps > 0.0 else self.tbl.pat_priors
        dm = float(np.sum(w_ck * cl.delta_p))
        delta_mean[t_idx] = dm
        delta_sd[t_idx] = math.sqrt(max(float(np.sum(w_ck * (cl.delta_p - dm) ** 2)), 0.0))
        s_tr = _DIR_SIGN[cl.seq_d][:, None] * cl.u_train
        sm = float(np.sum(w_ck * s_tr))
        s_mean[t_idx] = sm
        s_sd[t_idx] = math.sqrt(max(float(np.sum(w_ck * (s_tr - sm) ** 2)), 0.0))


def localise_online(
    res: Result,
    f: dict,
    pats: tuple[patmod.StopPattern, ...] | list[patmod.StopPattern] | None = None,
    *,
    use_yaw: bool = True,
    use_heading: bool = True,
    seed: int = 0,
    p_skip_known: float | None = PF_P_SKIP_KNOWN,
) -> OnlineLocalisation:
    """Standalone causal 1 Hz PF pass over a Layer 1 `Result` (used when `infer.infer` was
    run without coupled accel localisation, e.g. accel-free ablation variants)."""
    T = len(res.v)
    al_seq = res.alpha_now if res.alpha_now is not None else res.alpha
    pf_obj = OnlinePF(f, res.phone, T, pats, use_yaw=use_yaw, use_heading=use_heading,
                      yaw_feedback=False, seed=seed, p_skip_known=p_skip_known)
    now_p = np.zeros((T, pf_obj.n_st, 2), dtype=np.float64)
    pattern_p = np.zeros((T, pf_obj.M), dtype=np.float64)
    s_mean = np.full(T, np.nan, dtype=np.float64)
    s_sd = np.full(T, np.nan, dtype=np.float64)
    delta_mean = np.full(T, np.nan, dtype=np.float64)
    delta_sd = np.full(T, np.nan, dtype=np.float64)

    if T > 0:
        pf_obj.observe_frame0(al_seq[0])
        pf_obj.record_frame(0, now_p, pattern_p, s_mean, s_sd, delta_mean, delta_sd)

    v_prev = float(al_seq[0] @ states.V) if T > 0 else 0.0
    for t in range(T - 1):
        al_next = al_seq[t + 1]
        if pf_obj.active:
            pf_obj.advance(t, v_prev, al_next, math.nan, None, do_yaw_fb=False)
        else:
            pf_obj.maybe_activate(t + 1, al_next)
        pf_obj.record_frame(t + 1, now_p, pattern_p, s_mean, s_sd, delta_mean, delta_sd)
        v_prev = float(al_next @ states.V)

    ts_arr = np.array(pf_obj.t_stops, dtype=int)
    dist = np.r_[0.0, np.cumsum((al_seq @ states.V) * states.DT)]
    lm_arr = np.diff(dist[ts_arr]) if len(ts_arr) > 1 else np.empty(0, dtype=np.float64)
    return OnlineLocalisation(
        now_p=now_p, pattern_p=pattern_p, t_stop=ts_arr, leg_m=lm_arr,
        s_mean=s_mean, s_sd=s_sd, delta_mean=delta_mean, delta_sd=delta_sd,
        patterns=pf_obj.pats, t_start=pf_obj.t_start,
    )


def _hindsight_stops(res: Result, f: dict) -> tuple[np.ndarray, np.ndarray]:
    """Extract offline candidate stops `(t_stop [J], is_chime [J])` from Layer 1's smoothed
    modes and door-chime flags. Each contiguous smoothed standing or 2-s door-chime interval
    produces at most one candidate stop, tagged with whether a confirmed chime occurred."""
    T = len(res.v)
    t0 = stations.start(f)
    if t0 is None or T == 0:
        return np.empty(0, dtype=int), np.empty(0, dtype=bool)

    stand = res.mode_p[:, MOVING] < 0.5
    p_chime = res.mode_p[:, OPEN_CHIME] + res.mode_p[:, CLOSE_CHIME]
    oc2, cc2 = along.chime_flags(f["open_chime"][:T], f["close_chime"][:T])
    raw_ch2 = oc2 | cc2

    on = np.r_[False, stand | raw_ch2, False]
    edges = np.flatnonzero(on[1:] != on[:-1])
    raw_iv = [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]
    ivs: list[tuple[int, int]] = []
    for a, b in raw_iv:
        if ivs and (a - ivs[-1][1]) < 5 and float(res.v[ivs[-1][1]:a].sum()) < 50.0:
            ivs[-1] = (ivs[-1][0], b)
        else:
            ivs.append((a, b))

    b0 = t0 + 1
    for a, b in ivs:
        if a - 5 <= t0 <= b + 5:
            b0 = b
            break

    t_stops: list[int] = [int(t0)]
    is_chimes: list[bool] = [True]
    prev_b = b0
    for a, b in ivs:
        if b <= b0:
            continue
        moved_m = float(res.v[prev_b:a].sum()) if a > prev_b else 0.0
        lo = max(prev_b, a - 3)
        hi = min(T, b + 3)
        has_chime = bool((p_chime[lo:hi].max() > 0.5) or raw_ch2[lo:hi].any()) if hi > lo else False
        if has_chime and moved_m >= 100.0:
            ch_idx = np.flatnonzero(p_chime[lo:hi] > 0.5)
            t_j = int(lo + ch_idx[0]) if len(ch_idx) else int((a + b) // 2)
            t_stops.append(t_j)
            is_chimes.append(True)
            prev_b = b
        elif (not has_chime) and (b - a) >= 10 and moved_m >= 150.0:
            t_j = int(a + min(10, (b - a) // 2))
            t_stops.append(t_j)
            is_chimes.append(False)
            prev_b = b

    return np.array(t_stops, dtype=int), np.array(is_chimes, dtype=bool)


def localise_hindsight(
    res: Result,
    f: dict,
    pats: tuple[patmod.StopPattern, ...] | list[patmod.StopPattern] | None = None,
    *,
    use_yaw: bool = True,
    use_heading: bool = True,
    seed: int = 0,
    p_skip_known: float | None = PF_P_SKIP_KNOWN,
) -> HindsightResult:
    """Offline hindsight localisation using sequence-clustered Rao-Blackwellized `_PFCloud`."""
    t_wall0 = time.perf_counter()
    tr = trackmod.load()
    tbl = _build_track_tables(tr, pats, p_skip_known)
    T = len(res.v)

    t_stop, is_chime_stop = _hindsight_stops(res, f)
    J = len(t_stop)
    if J == 0:
        empty_loc = stations.Localisation(
            t_stop=t_stop, leg_m=np.empty(0),
            filt=np.empty((0, tbl.n_st, 2)), smooth=np.empty((0, tbl.n_st, 2)),
            p_real_filt=np.empty(0), p_real=np.empty(0),
            now_filt=np.empty((0, tbl.n_st, 2)),
            path=np.empty(0, dtype=int), path_dir=-1, path_p=float("nan"),
            patterns=tbl.pats, pattern_p_filt=np.empty((0, tbl.M)), pattern_p=None,
        )
        return HindsightResult(
            loc=empty_loc, is_chime_stop=is_chime_stop,
            s_smooth=np.full(T, np.nan), delta_smooth=0.0, delta_smooth_sd=DELTA_MAX_M,
            n_seq_final=0, elapsed_s=time.perf_counter() - t_wall0,
        )

    leg_m_arr = np.diff(res.distance[t_stop])
    v_sm = np.asarray(res.v, dtype=np.float64)
    v_sd_sm = np.asarray(res.v_sd, dtype=np.float64)
    p_mov_sm = np.asarray(res.mode_p[:, MOVING], dtype=np.float64)
    phone = res.phone
    yaw_gyro = (motion.yaw_rate(f, (phone == phone_state.RESTING).astype(float), causal=False)
                if use_yaw else np.full(T, np.nan))
    yaw_cross = (np.asarray(res.yaw_cross, dtype=np.float64)
                 if (use_yaw and res.yaw_cross is not None) else np.full(T, np.nan))

    hdg_deg = np.full(T, np.nan, dtype=np.float64)
    if use_heading and ("att_q" in f) and ("frame_q" in f) and (res.along is not None):
        hdg_deg = motion.compass_frame(f["att_q"][:T], f["frame_q"][:T], res.along.u_frame[:T])
        if "mag_accuracy" in f:
            hdg_deg = np.where(np.asarray(f["mag_accuracy"])[:T] >= MIN_MAG_ACCURACY, hdg_deg, np.nan)

    cloud = _PFCloud(
        tr, tbl, k_init=K_OFFLINE, k_max=K_OFFLINE, n_total=K_OFFLINE * OFFLINE_MAX_CLUSTERS,
        scale_sd=0.0, track_history=True, seed=seed,
    )
    cloud.init_clusters()

    def _propagate_span(t_a: int, t_b: int):
        for t in range(t_a, t_b):
            v_prev = float(v_sm[t])
            v_cur = float(v_sm[t + 1]) if t + 1 < T else v_prev
            cloud.propagate(v_prev, v_cur, float(v_sd_sm[t]), float(p_mov_sm[t]),
                            handled=(phone[t] == phone_state.HANDLED))

            y_obs, y_sd, y_wt, v_y = math.nan, math.nan, YAW_WEIGHT, v_cur
            if use_yaw and t + 1 < T:
                if math.isfinite(float(yaw_gyro[t + 1])):
                    y_obs, y_sd, y_wt, v_y = float(yaw_gyro[t + 1]), YAW_SD, YAW_WEIGHT, v_cur
                elif math.isfinite(float(yaw_cross[t])) and v_prev > MIN_YAW_CROSS_V:
                    y_obs, y_sd, y_wt, v_y = float(yaw_cross[t]), YAW_CROSS_SD, YAW_CROSS_WEIGHT, v_prev
            if math.isfinite(y_obs):
                cloud.score_yaw(y_obs, y_sd, y_wt, v_y)

            if use_heading and math.isfinite(float(hdg_deg[t])):
                cloud.score_heading(float(hdg_deg[t]))

            cloud.score_passing_and_terminus()
            cloud.normalize_and_resample(do_resample=True, allow_resize=False)

    for j in range(1, J):
        _propagate_span(int(t_stop[j - 1]), int(t_stop[j]))
        cloud.expand_stop(is_chime=bool(is_chime_stop[j]))

    if int(t_stop[-1]) < T - 1:
        _propagate_span(int(t_stop[-1]), T - 1)

    cloud.seq_logw -= float(_lse(cloud.seq_logw, axis=0))
    seq_p = np.exp(cloud.seq_logw)
    seq_p /= seq_p.sum()

    best_c = int(np.argmax(seq_p))
    path = np.array(cloud.seq_hist[best_c], dtype=int)
    path_dir = int(cloud.seq_d[best_c])
    path_p = float(seq_p[best_c])

    smooth = np.zeros((J, tbl.n_st, 2), dtype=np.float64)
    p_real = np.zeros(J, dtype=np.float64)
    for ci in range(cloud.C):
        pc_w = float(seq_p[ci])
        d_c = int(cloud.seq_d[ci])
        for j, st_j in enumerate(cloud.seq_hist[ci]):
            if st_j >= 0:
                smooth[j, st_j, d_c] += pc_w
                p_real[j] += pc_w
    for j in range(J):
        if p_real[j] > 0.0:
            smooth[j] /= p_real[j]

    w_ck = seq_p[:, None] * np.exp(cloud.log_w_rel)
    pattern_p = np.einsum("ck,ckm->m", w_ck, np.exp(cloud.log_w_pat))
    ps_tot = float(pattern_p.sum())
    if ps_tot > 0.0:
        pattern_p /= ps_tot
    dm = float(np.sum(w_ck * cloud.delta_p))
    dsd = math.sqrt(max(float(np.sum(w_ck * (cloud.delta_p - dm) ** 2)), 0.0))

    s_smooth = np.full(T, np.nan, dtype=np.float64)
    real_idx = np.flatnonzero(path >= 0)
    if len(real_idx):
        sign = 1.0 if path_dir == 0 else -1.0
        st_pos = tr.stand(trackmod.SOUTH if path_dir == 0 else trackmod.NORTH)
        cum_d = np.r_[0.0, np.cumsum(v_sm * states.DT)]
        t_first = int(t_stop[real_idx[0]])
        s_first = float(st_pos[path[real_idx[0]]])
        s_smooth[:t_first + 1] = s_first - sign * (cum_d[t_first] - cum_d[:t_first + 1])
        for r0, r1 in zip(real_idx[:-1], real_idx[1:]):
            ta, tb = int(t_stop[r0]), int(t_stop[r1])
            sa, sb = float(st_pos[path[r0]]), float(st_pos[path[r1]])
            dm_leg = cum_d[tb] - cum_d[ta]
            if dm_leg > 1.0:
                frac = (cum_d[ta:tb + 1] - cum_d[ta]) / dm_leg
                s_smooth[ta:tb + 1] = sa + frac * (sb - sa)
            else:
                s_smooth[ta:tb + 1] = sa
        t_last = int(t_stop[real_idx[-1]])
        s_last = float(st_pos[path[real_idx[-1]]])
        s_smooth[t_last:] = s_last + sign * (cum_d[t_last:T] - cum_d[t_last])

    loc = stations.Localisation(
        t_stop=t_stop, leg_m=leg_m_arr,
        filt=smooth, smooth=smooth,
        p_real_filt=p_real, p_real=p_real,
        now_filt=smooth * p_real[:, None, None],
        path=path, path_dir=path_dir, path_p=path_p,
        patterns=tbl.pats, pattern_p_filt=None, pattern_p=pattern_p,
    )
    return HindsightResult(
        loc=loc, is_chime_stop=is_chime_stop,
        s_smooth=s_smooth, delta_smooth=dm, delta_smooth_sd=dsd,
        n_seq_final=cloud.C, elapsed_s=time.perf_counter() - t_wall0,
    )
