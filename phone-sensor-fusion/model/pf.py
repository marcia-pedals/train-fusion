"""1 Hz Rao-Blackwellized particle-filter localiser (online + offline hindsight).

Unifies Layer 1 (exact mode, regime, speed HMM in `model/infer.py`) and Layer 2
(continuous track position, car offset inside the consist, and GTFS stop patterns):

Online (`OnlinePF`, driven directly by `model/infer.py` when `localise=True`, or via
`localise_online` for accel-free ablation variants):
- Exact online Layer 1 HMM (`along.Live` + `RumbleLive` + all emissions, with strict
  `WHEEL_LAG` dual-horizon causality), coupled bidirectionally at 1 Hz with the particle
  filter via exact joint marginalization:
      P(i, v) proportional to w_pre[i] * p_v_pre[v] * p(yaw_t | s_phone_i, v)
  so resting gyro yaw both localises particles and (once locked onto a tight cluster)
  directly refines Layer 1's filtered speed belief.
- Strictly causal 1 Hz resting gyro yaw (`causal_yaw_rate`, zero trailing lookahead).
- Rao-Blackwellized GTFS stop patterns (`log_w_pat[P, M]` per particle).
- Initializes 52 `(station, direction)` clusters on the first confirmed door chime,
  stratified across car offset `delta in [-85, +85] m`.
- Coarse-to-fine curvature-smoothed yaw emissions driven by per-cluster particle spread,
  plus bounded 1 Hz compass heading guarded against static backwards compasses.
- Stratified per-cluster systematic resampling with Common Random Numbers (CRN),
  cluster pruning, and dynamic particle budget reallocation (capped at `K_MAX_CLUSTER`).
- 1-leg causal stop-time rewind (`REWIND_DELAY_S` into arriving door-chime stops):
  re-projects Layer 1 strictly causally up to that second (respecting `WHEEL_LAG` and
  refreshing causal rumble offset) and replays just the last leg from the previous stop's
  particle checkpoint.

Offline hindsight (`localise_hindsight`):
- Consumes Layer 1's offline-smoothed speeds, modes, heading, and cross-track yaw.
- Extracts at most one candidate stop per smoothed standing or confirmed 2-s door-chime
  interval, tagged with whether a confirmed door chime occurred.
- Tracks every surviving discrete stop sequence as its own `[C, K]` cluster with
  deterministic exact expansion over next-station and false-stop options at every stop
  (zero genetic drift between competing paths, exact `P(path | all data)`), returning a
  `stations.Localisation` plus continuous 1 Hz `s_smooth` and posterior `delta_smooth`.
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
from model import along, patterns as patmod, states, stations

if TYPE_CHECKING:
    from model.infer import Result

# ---- Online particle filter hyperparameters ----
N_TOTAL = 2080             # initial particle budget (52 clusters x 40 particles)
K_INIT = 40                # initial particles per (station, direction) cluster
K_MAX_CLUSTER = 200        # max particles per cluster once pruned
CLUSTER_PRUNE_NATS = 14.0  # prune cluster if W_c < max(W) - this
ESS_RATIO = 0.5            # resample within cluster if ESS < ESS_RATIO * K_c
PF_P_SKIP_KNOWN = 0.01     # skip probability inside known GTFS stop patterns

# Car offset within a 7-car (~175 m) Caltrain consist
DELTA_MAX_M = 85.0
DELTA_RESAMPLE_JITTER_M = 3.0
DELTA_HANDLED_WALK_SD_M = 1.5

# Position & leg odometry-scale dynamics while moving
POS_STEP_NOISE_M = 0.30    # per sqrt(m) travelled
SCALE_SD = 0.025           # stationary sd of slowly wandering leg odometry scale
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
SILENT_STOP_MIN_S = 25     # silent stand duration before checking silent station stop
SILENT_STOP_TOL_M = 200.0
P_SILENT_STOP = 0.95       # prior that a >=25 s stand right on an unpassed platform is a real silent stop
TERMINUS_OVERSHOOT_M = 300.0
RESEED_DROP_NATS = -8.0    # if every cluster drops worse than this at a door chime before lock, re-seed
REWIND_DELAY_S = 4         # seconds into arriving door-chime stop before running 1-leg causal rewind

# Coarse-to-fine yaw smoothing based on per-cluster particle spread
SIGMA_LEVELS_M = (0.0, 25.0, 50.0, 100.0, 200.0, 400.0)
YAW_SPREAD_SCALE = 1.5     # maps cluster std * sqrt(K_init / K_c) -> curvature smoothing sigma (m)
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
HEADING_RAMP_S = 10.0      # seconds of valid heading to reach full weight (1.0 effective obs)
HEADING_EMA_MAX_N = 60.0   # rolling window (s) for heading residual EMA

# Offline hindsight PF hyperparameters
OFFLINE_K_INIT = 40
OFFLINE_K_MAX = 120
OFFLINE_N_TOTAL = 2080
OFFLINE_MAX_CLUSTERS = 64
OFFLINE_PRUNE_NATS = 18.0
OFFLINE_POS_STEP_NOISE_M = 0.20
OFFLINE_SCALE_SD = 0.015
OFFLINE_STOP_CORE_MIN_SD_M = 30.0
OFFLINE_STOP_CORE_REL_SD = 0.008
OFFLINE_P_SILENT_REAL = 0.05  # prior that a >=10 s chimeless stand is a real stop (vs signal hold)

OPEN_CHIME_ST = states.idx(OPEN_CHIME)
CLOSE_CHIME_ST = states.idx(CLOSE_CHIME)
V_GRID = np.r_[0.0, states.V_MOVING]  # [153] unique speeds (0 + 152 moving)
STATE_TO_VGRID = np.r_[np.zeros(states.N_STOPPED, dtype=np.int32),
                       np.tile(np.arange(1, states.N_V + 1, dtype=np.int32), states.N_R)]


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
            hs = self.h_sin[d]
            hc = self.h_cos[d]
            e = hs[i0] + f * (hs[i0 + 1] - hs[i0])
            n = hc[i0] + f * (hc[i0 + 1] - hc[i0])
            out[mask] = np.degrees(np.arctan2(e, n)) % 360.0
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
            lo = li_lo[mask]
            hi = li_hi[mask]
            wl = w_lo[mask]
            wh = w_hi[mask]
            km = self.k_mean[d]
            ks = self.k_std[d]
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


def _lse(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    with np.errstate(divide="ignore"):
        out = np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True)) + m
    return np.squeeze(out, axis=axis)


def _stop_match_loglik(
    err_m: np.ndarray,
    leg_m: np.ndarray,
    log_l_avg: float,
    core_min_sd: float = STOP_CORE_MIN_SD_M,
    core_rel_sd: float = STOP_CORE_REL_SD,
) -> np.ndarray:
    """Dimensionless log-likelihood ratio of arriving at a station with position error
    `err_m` after a leg of length `leg_m` (Gaussian core + Laplace tail + unexplained floor,
    multiplied by L_avg)."""
    sd = np.maximum(core_min_sd, core_rel_sd * leg_m)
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


def _build_track_and_pattern_tables(
    tr: trackmod.Line,
    pats: tuple[patmod.StopPattern, ...] | list[patmod.StopPattern] | None,
    p_skip_known: float | None = PF_P_SKIP_KNOWN,
):
    n_st = len(tr.stations)
    if pats is None:
        pats_tuple = patmod.unknown_only(n_st, p_skip=stations.P_SKIP)
    else:
        pats_tuple = tuple(pats)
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
    log_l_avg = math.log(float(tr.length_m / max(n_st - 1, 1)))

    return (pats_tuple, u_stand, st_of, ord_of, pat_dir, pat_priors,
            pat_serves_ord, pat_last_ord, per_ord_skip, cum_skip, log_l_avg)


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


class OnlinePF:
    """Stateful 1 Hz Rao-Blackwellized particle filter coupled with Layer 1's forward HMM."""

    def __init__(
        self,
        f: dict,
        phone: np.ndarray,
        T: int,
        pats: tuple[patmod.StopPattern, ...] | list[patmod.StopPattern] | None = None,
        *,
        use_yaw: bool = True,
        use_heading: bool = True,
        yaw_feedback: bool = True,
        n_total: int = N_TOTAL,
        k_init: int = K_INIT,
        seed: int = 0,
        scale_sd: float = SCALE_SD,
        p_skip_known: float | None = PF_P_SKIP_KNOWN,
    ):
        self.tr = trackmod.load()
        self.pyr = get_pyramid(self.tr)
        self.n_st = len(self.tr.stations)
        self.T = T
        self.use_yaw = use_yaw
        self.use_heading = use_heading
        self.yaw_feedback = yaw_feedback
        self.n_total = n_total
        self.k_init = k_init
        self.scale_sd = scale_sd
        self.rng = np.random.default_rng(seed)

        (self.pats, self.u_stand, self.st_of, self.ord_of, self.pat_dir, self.pat_priors,
         self.pat_serves_ord, self.pat_last_ord, self.per_ord_skip, self.cum_skip,
         self.log_l_avg) = _build_track_and_pattern_tables(self.tr, pats, p_skip_known)
        self.M = len(self.pats)
        self.dir_sign_tbl = np.array([1.0, -1.0], dtype=np.float64)
        self.log_off_station = math.log(P_CHIME_OFF_STATION)
        self.log_unserved = math.log(P_UNSERVED_STOP)

        self.phone_list = phone[:T].tolist()
        self.yaw_gyro = causal_yaw_rate(f, phone, T) if use_yaw else np.full(T, np.nan, dtype=np.float64)
        self.has_att = use_heading and ("att_q" in f) and ("live_q" in f)
        self.att_q = f["att_q"][:T].astype(np.float64) if self.has_att else None
        self.lq = f["live_q"][:T].astype(np.float64) if self.has_att else None
        self.mag_acc = np.asarray(f["mag_accuracy"])[:T] if (self.has_att and "mag_accuracy" in f) else None

        self.scale_phi = math.exp(-states.DT / SCALE_TAU_S) if scale_sd > 0 else 0.0
        self.scale_innov = scale_sd * math.sqrt(max(1.0 - self.scale_phi * self.scale_phi, 0.0)) if scale_sd > 0 else 0.0

        self.active = False
        self.P = 0
        self.d_p = np.empty(0, dtype=np.int32)
        self.u_train = np.empty(0, dtype=np.float64)
        self.delta_p = np.empty(0, dtype=np.float64)
        self.scale_p = np.empty(0, dtype=np.float64)
        self.vis_ord = np.empty(0, dtype=np.int32)
        self.pass_ord = np.empty(0, dtype=np.int32)
        self.log_w_pat = np.empty((0, self.M), dtype=np.float64)
        self.log_w = np.empty(0, dtype=np.float64)
        self.clust_id = np.empty(0, dtype=np.int32)
        self.slot_in_c = np.empty(0, dtype=np.int32)
        self.h_ema_z2 = np.empty(0, dtype=np.float64)
        self.h_cnt = np.empty(0, dtype=np.float64)
        self.h_applied = np.empty(0, dtype=np.float64)

    def init_particles(self):
        """Initialize 52 `(station, direction)` clusters stratified in car offset `delta`."""
        clusters = []
        for d in (0, 1):
            for st in range(self.n_st):
                o = int(self.ord_of[d, st])
                lwp = np.full(self.M, -np.inf, dtype=np.float64)
                for m_i, pat in enumerate(self.pats):
                    if pat.direction == d and self.pat_serves_ord[m_i, o]:
                        lwp[m_i] = math.log(self.pat_priors[m_i]) - math.log(len(pat.stops))
                wc = float(_lse(lwp, axis=0))
                if not math.isfinite(wc):
                    continue
                lwp -= wc
                clusters.append((d, st, o, wc, lwp))

        C = len(clusters)
        K_c = max(1, min(self.k_init, self.n_total // max(C, 1)))
        P = C * K_c
        self.P = P
        self.d_p = np.empty(P, dtype=np.int32)
        self.u_train = np.empty(P, dtype=np.float64)
        self.delta_p = np.empty(P, dtype=np.float64)
        self.scale_p = np.ones(P, dtype=np.float64)
        self.vis_ord = np.empty(P, dtype=np.int32)
        self.pass_ord = np.empty(P, dtype=np.int32)
        self.log_w_pat = np.empty((P, self.M), dtype=np.float64)
        self.log_w = np.empty(P, dtype=np.float64)
        self.clust_id = np.empty(P, dtype=np.int32)
        self.slot_in_c = np.empty(P, dtype=np.int32)
        self.h_ema_z2 = np.zeros(P, dtype=np.float64)
        self.h_cnt = np.zeros(P, dtype=np.float64)
        self.h_applied = np.zeros(P, dtype=np.float64)

        delta_grid = np.linspace(-DELTA_MAX_M, DELTA_MAX_M, K_c)
        sc0_shared = np.clip(1.0 + self.rng.normal(0.0, self.scale_sd, K_c), 0.9, 1.1) if self.scale_sd > 0 else np.ones(K_c)
        slots_tpl = np.arange(K_c, dtype=np.int32)

        for ci, (d, st, o, wc, lwp) in enumerate(clusters):
            s0_i = ci * K_c
            s1_i = s0_i + K_c
            self.d_p[s0_i:s1_i] = d
            self.u_train[s0_i:s1_i] = self.u_stand[d, o]
            self.delta_p[s0_i:s1_i] = delta_grid
            self.scale_p[s0_i:s1_i] = sc0_shared
            self.vis_ord[s0_i:s1_i] = o
            self.pass_ord[s0_i:s1_i] = o
            self.log_w_pat[s0_i:s1_i] = lwp[None, :]
            self.log_w[s0_i:s1_i] = wc - math.log(K_c)
            self.clust_id[s0_i:s1_i] = st * 2 + d
            self.slot_in_c[s0_i:s1_i] = slots_tpl

        self.log_w -= float(_lse(self.log_w, axis=0))
        self.active = True

    def snapshot(self) -> tuple:
        return (
            self.active, self.P,
            self.d_p.copy(), self.u_train.copy(), self.delta_p.copy(), self.scale_p.copy(),
            self.vis_ord.copy(), self.pass_ord.copy(), self.log_w_pat.copy(), self.log_w.copy(),
            self.clust_id.copy(), self.slot_in_c.copy(),
            self.h_ema_z2.copy(), self.h_cnt.copy(), self.h_applied.copy(),
        )

    def restore(self, snap: tuple):
        (self.active, self.P, self.d_p, self.u_train, self.delta_p, self.scale_p,
         self.vis_ord, self.pass_ord, self.log_w_pat, self.log_w, self.clust_id, self.slot_in_c,
         self.h_ema_z2, self.h_cnt, self.h_applied) = (
            snap[0], snap[1],
            snap[2].copy(), snap[3].copy(), snap[4].copy(), snap[5].copy(),
            snap[6].copy(), snap[7].copy(), snap[8].copy(), snap[9].copy(),
            snap[10].copy(), snap[11].copy(), snap[12].copy(), snap[13].copy(), snap[14].copy(),
        )

    def has_moved_min_leg(self) -> bool:
        return self.active and bool(np.any((self.u_train - self.u_stand[self.d_p, self.vis_ord]) > MIN_LEG_M))

    def step(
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
    ) -> tuple[np.ndarray, bool]:
        """Advance and update the particle cloud for step `t_step -> t_step + 1`.
        Returns `(al_post, did_reseed)`."""
        N_ST = states.N_STOPPED
        N_V = states.N_V
        V = states.V
        V2 = V * V
        al_out = al_step
        did_reseed = False

        v_cur = float(al_step @ V)
        v_cur_sd = math.sqrt(max(float(al_step @ V2) - v_cur * v_cur, 0.0))
        p_mov_cur = float(al_step[N_ST:].sum())

        # a. Advance u_train, scale_p, delta_p (CRN across clusters)
        max_slot = int(self.slot_in_c.max()) + 1
        ds_nom = 0.5 * (v_prev + v_cur) * states.DT if p_mov_cur >= 0.5 else 0.0

        if self.scale_sd > 0:
            sc_eps = self.rng.normal(0.0, self.scale_innov, max_slot)[self.slot_in_c]
            self.scale_p = np.clip(1.0 + self.scale_phi * (self.scale_p - 1.0) + sc_eps, 0.85, 1.15)
        if ds_nom > 0.0:
            ds = ds_nom * self.scale_p
            pos_sd = math.hypot(POS_STEP_NOISE_M * math.sqrt(ds_nom), VSD_POS_FACTOR * v_cur_sd * states.DT)
            pos_eps = self.rng.normal(0.0, pos_sd, max_slot)[self.slot_in_c]
            self.u_train = self.u_train + ds + pos_eps
        if self.phone_list[t_step + 1] == phone_state.HANDLED:
            walk_eps = self.rng.normal(0.0, DELTA_HANDLED_WALK_SD_M, max_slot)[self.slot_in_c]
            self.delta_p = np.clip(self.delta_p + walk_eps, -DELTA_MAX_M, DELTA_MAX_M)

        # b. Coarse-to-fine yaw emission (+ resting locked speed feedback to Layer 1)
        y_obs = math.nan
        y_sd = math.nan
        y_wt = YAW_WEIGHT
        is_cross = False
        if self.use_yaw:
            if math.isfinite(float(self.yaw_gyro[t_step + 1])):
                y_obs = float(self.yaw_gyro[t_step + 1])
                y_sd = YAW_SD
                y_wt = YAW_WEIGHT
            elif math.isfinite(yc_obs_num) and v_cur > MIN_YAW_CROSS_V:
                y_obs = float(yc_obs_num) / v_cur
                y_sd = YAW_CROSS_SD
                y_wt = YAW_CROSS_WEIGHT
                is_cross = True

        if math.isfinite(y_obs):
            s_phone = self.dir_sign_tbl[self.d_p] * (self.u_train + self.delta_p)
            w_pre = np.exp(self.log_w - float(_lse(self.log_w, axis=0)))
            w_pre /= w_pre.sum()
            uniq_c, inv_c = np.unique(self.clust_id, return_inverse=True)
            n_c = len(uniq_c)
            cnt_c = np.bincount(inv_c, minlength=n_c).astype(np.float64)
            w_sum_c = np.bincount(inv_c, weights=w_pre, minlength=n_c)
            w_safe = np.maximum(w_sum_c, 1e-30)
            mean_c = np.bincount(inv_c, weights=w_pre * s_phone, minlength=n_c) / w_safe
            var_c = np.bincount(inv_c, weights=w_pre * ((s_phone - mean_c[inv_c]) ** 2), minlength=n_c) / w_safe
            std_c = np.sqrt(np.maximum(var_c, 0.0))
            sigma_c = np.clip(YAW_SPREAD_SCALE * std_c * np.sqrt(self.k_init / np.maximum(cnt_c, 1.0)),
                              0.0, SIGMA_LEVELS_M[-1])
            sigma_p = sigma_c[inv_c]
            k_mean, k_std = self.pyr.query(self.d_p, s_phone, sigma_p)

            sd_i = np.hypot(y_sd, k_std * v_cur)[:, None]
            p_v_pre = np.empty(len(V_GRID), dtype=np.float64)
            p_v_pre[0] = float(al_step[:N_ST].sum())
            p_v_pre[1:] = al_step[N_ST:].reshape(states.N_R, N_V).sum(axis=0)
            act_v = np.flatnonzero(p_v_pre > 1e-6)
            v_act = V_GRID[act_v]
            log_pv_act = np.log(p_v_pre[act_v])
            v_eff = (v_act * v_act) / v_cur if is_cross else v_act
            ll_iv = _yaw_loglik(y_obs, k_mean[:, None] * v_eff[None, :], sd_i, y_wt)
            self.log_w += _lse(ll_iv + log_pv_act[None, :], axis=1)

            top_c = int(np.argmax(w_sum_c))
            if (do_yaw_fb and (not is_cross)
                    and float(w_sum_c[top_c]) > 0.9 and float(std_c[top_c]) < 100.0
                    and float(w_pre @ np.abs(k_mean)) > YAW_FEEDBACK_MIN_CURV):
                with np.errstate(divide="ignore"):
                    log_w_pre = np.log(np.maximum(w_pre, 1e-300))
                log_L_act = _lse(ll_iv + log_w_pre[:, None], axis=0)
                log_L_act -= float(log_L_act.max())
                fac_v = np.zeros(len(V_GRID), dtype=np.float64)
                fac_v[act_v] = np.exp(log_L_act)
                a_post = al_step * fac_v[STATE_TO_VGRID]
                s_post = float(a_post.sum())
                if s_post > 0.0:
                    al_out = a_post / s_post

        # c. Bounded 1 Hz compass heading update
        if (self.has_att and u3_obs is not None and math.isfinite(float(u3_obs[0]))
                and (self.mag_acc is None or int(self.mag_acc[t_step]) >= MIN_MAG_ACCURACY)):
            world = quat_rotate(
                self.att_q[t_step:t_step + 1],
                quat_rotate(quat_conj(self.lq[t_step:t_step + 1]), u3_obs[None, :]),
            )
            h_obs = float((math.degrees(math.atan2(-world[0, 1], world[0, 0])) + trackmod.DECLINATION_DEG) % 360.0)
            s_phone_h = self.dir_sign_tbl[self.d_p] * (self.u_train + self.delta_p)
            h_pred = self.pyr.heading_deg(self.d_p, s_phone_h)
            diff = (h_obs - h_pred + 180.0) % 360.0 - 180.0
            z2 = (diff / HEADING_SD) ** 2
            self.h_cnt = self.h_cnt + 1.0
            alpha_h = 1.0 / np.minimum(self.h_cnt, HEADING_EMA_MAX_N)
            self.h_ema_z2 = (1.0 - alpha_h) * self.h_ema_z2 + alpha_h * z2
            w_eff = np.minimum(self.h_cnt / HEADING_RAMP_S, 1.0)
            like_h = np.exp(-0.5 * self.h_ema_z2)
            L_head = w_eff * np.log((1.0 - HEADING_P_BAD) * like_h * math.exp(HEADING_VS_ANY) + HEADING_P_BAD)
            self.log_w += (L_head - self.h_applied)
            self.h_applied = L_head

        # d. Door-chime station stop snap
        if do_door_snap:
            moved_enough = (self.u_train - self.u_stand[self.d_p, self.vis_ord]) > MIN_LEG_M
            ci = np.flatnonzero(moved_enough)
            if len(ci):
                dc = self.d_p[ci]
                uc = self.u_train[ci]
                vc = self.vis_ord[ci]
                pc = self.pass_ord[ci]
                lwpc = self.log_w_pat[ci]
                Pc = len(ci)

                o_grid = np.arange(self.n_st, dtype=np.int32)[None, :]
                valid_o = o_grid > vc[:, None]
                u_st_c = self.u_stand[dc]
                u_vis_c = self.u_stand[dc, vc][:, None]
                leg_c = np.maximum(u_st_c - u_vis_c, 100.0)
                err_c = uc[:, None] - u_st_c
                ll_dist = np.where(valid_o, _stop_match_loglik(err_c, leg_c, self.log_l_avg), -np.inf)

                o_m1 = np.maximum(np.arange(self.n_st, dtype=np.int32) - 1, 0)
                cs_om1 = self.cum_skip[:, o_m1]
                cs_pc = self.cum_skip[:, pc].T
                delta_skip = cs_om1[None, :, :] - cs_pc[:, :, None]
                unserved_pen = np.where(self.pat_serves_ord, 0.0, self.log_unserved)[None, :, :]
                cand_pat_delta = delta_skip + unserved_pen
                ll_pat = _lse(lwpc[:, :, None] + cand_pat_delta, axis=1)
                ll_st = np.where(valid_o, ll_dist + ll_pat, -np.inf)
                ll_off = np.full((Pc, 1), self.log_off_station, dtype=np.float64)
                opts = np.concatenate([ll_st, ll_off], axis=1)
                ll_door_tot = _lse(opts, axis=1)

                uniq_pre, inv_pre = np.unique(self.clust_id, return_inverse=True)
                w_pre_d = np.exp(self.log_w - float(_lse(self.log_w, axis=0)))
                w_pre_d /= w_pre_d.sum()
                cw_pre_max = float(np.bincount(inv_pre, weights=w_pre_d, minlength=len(uniq_pre)).max())
                if len(ci) == self.P and cw_pre_max < 0.9 and float(np.max(ll_door_tot)) < RESEED_DROP_NATS:
                    self.init_particles()
                    did_reseed = True
                else:
                    self.log_w[ci] += ll_door_tot
                    opt_p = np.exp(opts - ll_door_tot[:, None])
                    opt_cdf = np.cumsum(opt_p, axis=1)
                    opt_cdf[:, -1] = 1.0
                    u_st_slots = (np.arange(max_slot) + self.rng.random()) / max_slot
                    u_st_draw = u_st_slots[self.slot_in_c[ci]]
                    chosen = np.minimum((opt_cdf < u_st_draw[:, None]).sum(axis=1), self.n_st)
                    is_real = chosen < self.n_st
                    if is_real.any():
                        rp = ci[is_real]
                        rpos = np.flatnonzero(is_real)
                        ro = chosen[is_real]
                        new_lwp = self.log_w_pat[rp] + cand_pat_delta[rpos, :, ro]
                        new_lwp -= _lse(new_lwp, axis=1)[:, None]
                        self.log_w_pat[rp] = new_lwp
                        self.vis_ord[rp] = ro
                        self.pass_ord[rp] = ro
                        self.clust_id[rp] = self.st_of[self.d_p[rp], ro] * 2 + self.d_p[rp]
                        snap_eps = self.rng.normal(0.0, SPOT_SNAP_SD_M, max_slot)[self.slot_in_c[rp]]
                        self.u_train[rp] = self.u_stand[self.d_p[rp], ro] + snap_eps

        # e. Silent station stop check (probabilistic split: real silent stop vs signal hold)
        if do_silent_snap and not did_reseed:
            si = np.flatnonzero((self.u_train - self.u_stand[self.d_p, self.vis_ord]) > MIN_LEG_M)
            if len(si):
                dc = self.d_p[si]
                uc = self.u_train[si]
                vc = self.vis_ord[si]
                dist_all = np.abs(uc[:, None] - self.u_stand[dc])
                dist_all = np.where(np.arange(self.n_st)[None, :] > vc[:, None], dist_all, np.inf)
                best_o = np.argmin(dist_all, axis=1)
                best_err = dist_all[np.arange(len(si)), best_o]
                near = (best_err <= SILENT_STOP_TOL_M) & (self.pass_ord[si] < best_o)
                if near.any():
                    np_i = si[near]
                    no = best_o[near]
                    om1 = np.maximum(no - 1, 0)
                    d_skip = np.minimum(self.cum_skip[:, om1].T - self.cum_skip[:, self.pass_ord[np_i]].T, 0.0)
                    unserv = np.where(self.pat_serves_ord[:, no].T, 0.0, self.log_unserved)
                    new_lwp = self.log_w_pat[np_i] + d_skip + unserv
                    lse_s = _lse(new_lwp, axis=1)
                    ok_s = np.isfinite(lse_s)
                    if ok_s.any():
                        np_i = np_i[ok_s]
                        no = no[ok_s]
                        lse_ok = lse_s[ok_s]
                        lwp_ok = new_lwp[ok_s]
                        log_stop = math.log(P_SILENT_STOP) + lse_ok
                        log_hold = math.log(1.0 - P_SILENT_STOP)
                        log_tot = np.logaddexp(log_stop, log_hold)
                        p_stop = np.exp(log_stop - log_tot)
                        self.log_w[np_i] += log_tot
                        u_sil_slots = (np.arange(max_slot) + self.rng.random()) / max_slot
                        take_stop = u_sil_slots[self.slot_in_c[np_i]] < p_stop
                        if take_stop.any():
                            sp = np_i[take_stop]
                            so = no[take_stop]
                            self.log_w_pat[sp] = lwp_ok[take_stop] - lse_ok[take_stop, None]
                            self.vis_ord[sp] = so
                            self.pass_ord[sp] = so
                            self.clust_id[sp] = self.st_of[self.d_p[sp], so] * 2 + self.d_p[sp]
                            snap_eps = self.rng.normal(0.0, SPOT_SNAP_SD_M, max_slot)[self.slot_in_c[sp]]
                            self.u_train[sp] = self.u_stand[self.d_p[sp], so] + snap_eps

        # f. Station passing & terminus overshoot
        if not did_reseed:
            while True:
                nxt = self.pass_ord + 1
                crossed = (nxt < self.n_st) & (self.u_train > self.u_stand[self.d_p, np.minimum(nxt, self.n_st - 1)] + PASS_MARGIN_M)
                if not crossed.any():
                    break
                ci = np.flatnonzero(crossed)
                co = nxt[ci]
                self.pass_ord[ci] = co
                skip_pen = self.per_ord_skip[:, co].T
                overshot = co[:, None] > self.pat_last_ord[None, :]
                new_lwp = self.log_w_pat[ci] + skip_pen + np.where(overshot, -20.0, 0.0)
                lse_p = _lse(new_lwp, axis=1)
                finite = np.isfinite(lse_p)
                self.log_w[ci] = np.where(finite, self.log_w[ci] + lse_p, -np.inf)
                if finite.any():
                    self.log_w_pat[ci[finite]] = new_lwp[finite] - lse_p[finite, None]

            u_last_pat = self.u_stand[self.d_p][:, self.pat_last_ord]
            past_end = (self.pat_dir[None, :] == self.d_p[:, None]) & (self.u_train[:, None] > u_last_pat + TERMINUS_OVERSHOOT_M)
            if past_end.any():
                any_past = np.flatnonzero(past_end.any(axis=1))
                new_lwp = self.log_w_pat[any_past] + np.where(past_end[any_past], -0.5, 0.0)
                lse_e = _lse(new_lwp, axis=1)
                finite = np.isfinite(lse_e)
                self.log_w[any_past] = np.where(finite, self.log_w[any_past] + lse_e, -np.inf)
                if finite.any():
                    self.log_w_pat[any_past[finite]] = new_lwp[finite] - lse_e[finite, None]

        # Normalize weights
        lw_max = float(np.max(self.log_w))
        if not math.isfinite(lw_max):
            self.log_w[:] = -math.log(self.P)
        else:
            self.log_w -= float(_lse(self.log_w, axis=0))

        # g. Stratified per-cluster resampling + cluster pruning & budget reallocation
        if do_resample:
            uniq_c, inv_c = np.unique(self.clust_id, return_inverse=True)
            n_c = len(uniq_c)
            cnt_c = np.bincount(inv_c, minlength=n_c)
            w_all = np.exp(self.log_w)
            w_sum_c = np.bincount(inv_c, weights=w_all, minlength=n_c)
            w_sq_c = np.bincount(inv_c, weights=w_all * w_all, minlength=n_c)
            with np.errstate(divide="ignore"):
                c_logw = np.log(w_sum_c)
            max_cw = float(np.max(c_logw))
            keep_mask = np.isfinite(c_logw) & (c_logw >= max_cw - CLUSTER_PRUNE_NATS)
            if not keep_mask.any():
                keep_mask[int(np.argmax(c_logw))] = True
            alive_idx = np.flatnonzero(keep_mask)
            n_alive = len(alive_idx)
            k_target = min(K_MAX_CLUSTER, max(1, self.n_total // n_alive))

            ess_a = (w_sum_c[alive_idx] ** 2) / np.maximum(w_sq_c[alive_idx], 1e-300)
            c_need_resamp = (cnt_c[alive_idx] != k_target) | (ess_a < ESS_RATIO * cnt_c[alive_idx])
            need_rebuild = (n_alive < n_c) or bool(c_need_resamp.any())

            if need_rebuild:
                order = np.argsort(inv_c, kind="mergesort")
                starts = np.r_[0, np.cumsum(cnt_c)]
                P_new = n_alive * k_target
                nd = np.empty(P_new, dtype=np.int32)
                nu = np.empty(P_new, dtype=np.float64)
                ndel = np.empty(P_new, dtype=np.float64)
                nsc = np.empty(P_new, dtype=np.float64)
                nvo = np.empty(P_new, dtype=np.int32)
                npo = np.empty(P_new, dtype=np.int32)
                nlwp = np.empty((P_new, self.M), dtype=np.float64)
                nlw = np.empty(P_new, dtype=np.float64)
                ncid = np.empty(P_new, dtype=np.int32)
                nslot = np.empty(P_new, dtype=np.int32)
                nhez = np.empty(P_new, dtype=np.float64)
                nhc = np.empty(P_new, dtype=np.float64)
                nha = np.empty(P_new, dtype=np.float64)

                u_sys_off = self.rng.random()
                jitter_shared = self.rng.normal(0.0, DELTA_RESAMPLE_JITTER_M, k_target)
                slot_template = np.arange(k_target, dtype=np.int32)

                for pos_a, idx_c in enumerate(alive_idx):
                    mem = order[starts[idx_c]:starts[idx_c + 1]]
                    s0_i = pos_a * k_target
                    s1_i = s0_i + k_target
                    if c_need_resamp[pos_a]:
                        wc_int = np.exp(self.log_w[mem] - c_logw[idx_c])
                        wc_int /= wc_int.sum()
                        cdf_c = np.cumsum(wc_int)
                        cdf_c[-1] = 1.0
                        u_sys = (slot_template + u_sys_off) / k_target
                        pick = mem[np.minimum(np.searchsorted(cdf_c, u_sys), len(mem) - 1)]
                        nd[s0_i:s1_i] = self.d_p[pick]
                        nu[s0_i:s1_i] = self.u_train[pick]
                        ndel[s0_i:s1_i] = np.clip(self.delta_p[pick] + jitter_shared, -DELTA_MAX_M, DELTA_MAX_M)
                        nsc[s0_i:s1_i] = self.scale_p[pick]
                        nvo[s0_i:s1_i] = self.vis_ord[pick]
                        npo[s0_i:s1_i] = self.pass_ord[pick]
                        nlwp[s0_i:s1_i] = self.log_w_pat[pick]
                        nlw[s0_i:s1_i] = c_logw[idx_c] - math.log(k_target)
                        nhez[s0_i:s1_i] = self.h_ema_z2[pick]
                        nhc[s0_i:s1_i] = self.h_cnt[pick]
                        nha[s0_i:s1_i] = self.h_applied[pick]
                    else:
                        nd[s0_i:s1_i] = self.d_p[mem]
                        nu[s0_i:s1_i] = self.u_train[mem]
                        ndel[s0_i:s1_i] = self.delta_p[mem]
                        nsc[s0_i:s1_i] = self.scale_p[mem]
                        nvo[s0_i:s1_i] = self.vis_ord[mem]
                        npo[s0_i:s1_i] = self.pass_ord[mem]
                        nlwp[s0_i:s1_i] = self.log_w_pat[mem]
                        nlw[s0_i:s1_i] = self.log_w[mem]
                        nhez[s0_i:s1_i] = self.h_ema_z2[mem]
                        nhc[s0_i:s1_i] = self.h_cnt[mem]
                        nha[s0_i:s1_i] = self.h_applied[mem]
                    ncid[s0_i:s1_i] = uniq_c[idx_c]
                    nslot[s0_i:s1_i] = slot_template

                self.P = P_new
                self.d_p, self.u_train, self.delta_p, self.scale_p = nd, nu, ndel, nsc
                self.vis_ord, self.pass_ord = nvo, npo
                self.log_w_pat, self.log_w, self.clust_id, self.slot_in_c = nlwp, nlw, ncid, nslot
                self.h_ema_z2, self.h_cnt, self.h_applied = nhez, nhc, nha
                self.log_w -= float(_lse(self.log_w, axis=0))

        return al_out, did_reseed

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
        if not self.active:
            pattern_p[t_idx] = self.pat_priors
            return
        w = np.exp(self.log_w - float(_lse(self.log_w, axis=0)))
        w /= w.sum()
        st_cur = self.st_of[self.d_p, self.vis_ord]
        flat_idx = st_cur * 2 + self.d_p
        now_p[t_idx] = np.bincount(flat_idx, weights=w, minlength=self.n_st * 2).reshape(self.n_st, 2)
        pp = w @ np.exp(self.log_w_pat)
        ps = float(pp.sum())
        pattern_p[t_idx] = pp / ps if ps > 0.0 else self.pat_priors
        dm = float(w @ self.delta_p)
        delta_mean[t_idx] = dm
        delta_sd[t_idx] = math.sqrt(max(float(w @ ((self.delta_p - dm) ** 2)), 0.0))
        s_tr = self.dir_sign_tbl[self.d_p] * self.u_train
        sm = float(w @ s_tr)
        s_mean[t_idx] = sm
        s_sd[t_idx] = math.sqrt(max(float(w @ ((s_tr - sm) ** 2)), 0.0))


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
    pf = OnlinePF(f, res.phone, T, pats, use_yaw=use_yaw, use_heading=use_heading,
                  yaw_feedback=False, seed=seed, p_skip_known=p_skip_known)
    now_p = np.zeros((T, pf.n_st, 2), dtype=np.float64)
    pattern_p = np.zeros((T, pf.M), dtype=np.float64)
    s_mean = np.full(T, np.nan, dtype=np.float64)
    s_sd = np.full(T, np.nan, dtype=np.float64)
    delta_mean = np.full(T, np.nan, dtype=np.float64)
    delta_sd = np.full(T, np.nan, dtype=np.float64)
    t_stops: list[int] = []

    N_ST = states.N_STOPPED
    d0, d1, d2 = (states.idx(OPEN_CHIME), states.idx(3), states.idx(CLOSE_CHIME))
    t_chime0 = stations.start(f)
    t_start: int | None = None
    in_door_cycle = False
    stand_s_cnt = 0
    had_door_this_stand = False

    if T > 0:
        al0 = al_seq[0]
        p_d0 = float(al0[d0]) + float(al0[d1]) + float(al0[d2])
        if t_chime0 is not None and t_chime0 == 0 and p_d0 > 0.5:
            t_start = 0
            in_door_cycle = True
            had_door_this_stand = True
            pf.init_particles()
            t_stops.append(0)
        pf.record_frame(0, now_p, pattern_p, s_mean, s_sd, delta_mean, delta_sd)

    v_prev = float(al_seq[0] @ states.V) if T > 0 else 0.0
    for t in range(T - 1):
        al_next = al_seq[t + 1]
        if pf.active:
            p_chime = float(al_next[OPEN_CHIME_ST]) + float(al_next[CLOSE_CHIME_ST])
            door_rising = (not in_door_cycle) and (p_chime > 0.5)
            if p_chime > 0.5:
                in_door_cycle = True
                had_door_this_stand = True
            elif (float(al_next[d0]) + float(al_next[d1]) + float(al_next[d2])) < 0.2:
                in_door_cycle = False
            if float(al_next[N_ST:].sum()) < 0.5:
                stand_s_cnt += 1
            else:
                stand_s_cnt = 0
                had_door_this_stand = False
            do_silent = (stand_s_cnt == SILENT_STOP_MIN_S) and (not had_door_this_stand)
            if (door_rising or do_silent) and pf.has_moved_min_leg():
                t_stops.append(t + 1)
            pf.step(t, v_prev, al_next, math.nan, None,
                    do_door_snap=door_rising, do_silent_snap=do_silent, do_yaw_fb=False)
        else:
            p_d = float(al_next[d0]) + float(al_next[d1]) + float(al_next[d2])
            if t_chime0 is not None and (t + 1) >= t_chime0 and p_d > 0.5:
                t_start = t + 1
                in_door_cycle = True
                had_door_this_stand = True
                pf.init_particles()
                t_stops.append(t + 1)
        pf.record_frame(t + 1, now_p, pattern_p, s_mean, s_sd, delta_mean, delta_sd)
        v_prev = float(al_next @ states.V)

    ts_arr = np.array(t_stops, dtype=int)
    dist = np.r_[0.0, np.cumsum((al_seq @ states.V) * states.DT)]
    lm_arr = np.diff(dist[ts_arr]) if len(ts_arr) > 1 else np.empty(0, dtype=np.float64)
    return OnlineLocalisation(
        now_p=now_p, pattern_p=pattern_p, t_stop=ts_arr, leg_m=lm_arr,
        s_mean=s_mean, s_sd=s_sd, delta_mean=delta_mean, delta_sd=delta_sd,
        patterns=pf.pats, t_start=t_start,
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
    """Offline hindsight localisation using sequence-clustered Rao-Blackwellized PF."""
    t_wall0 = time.perf_counter()
    tr = trackmod.load()
    pyr = get_pyramid(tr)
    n_st = len(tr.stations)
    T = len(res.v)

    (pats_tuple, u_stand, st_of, ord_of, pat_dir, pat_priors,
     pat_serves_ord, pat_last_ord, per_ord_skip, cum_skip,
     log_l_avg) = _build_track_and_pattern_tables(tr, pats, p_skip_known)
    M = len(pats_tuple)
    dir_sign_tbl = np.array([1.0, -1.0], dtype=np.float64)
    log_unserved = math.log(P_UNSERVED_STOP)

    t_stop, is_chime_stop = _hindsight_stops(res, f)
    J = len(t_stop)
    if J == 0:
        empty_loc = stations.Localisation(
            t_stop=t_stop, leg_m=np.empty(0),
            filt=np.empty((0, n_st, 2)), smooth=np.empty((0, n_st, 2)),
            p_real_filt=np.empty(0), p_real=np.empty(0),
            now_filt=np.empty((0, n_st, 2)),
            path=np.empty(0, dtype=int), path_dir=-1, path_p=float("nan"),
            patterns=pats_tuple, pattern_p_filt=np.empty((0, M)), pattern_p=None,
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
    yaw_gyro = motion.yaw_rate(f, (phone == phone_state.RESTING).astype(float), causal=False) if use_yaw else np.full(T, np.nan)
    yaw_cross = np.asarray(res.yaw_cross, dtype=np.float64) if (use_yaw and res.yaw_cross is not None) else np.full(T, np.nan)

    hdg_deg = np.full(T, np.nan, dtype=np.float64)
    if use_heading and ("att_q" in f) and ("frame_q" in f) and (res.along is not None):
        hdg_deg = motion.compass_frame(f["att_q"][:T], f["frame_q"][:T], res.along.u_frame[:T])
        if "mag_accuracy" in f:
            hdg_deg = np.where(np.asarray(f["mag_accuracy"])[:T] >= MIN_MAG_ACCURACY, hdg_deg, np.nan)

    rng = np.random.default_rng(seed)
    scale_phi = math.exp(-states.DT / SCALE_TAU_S)
    scale_innov = OFFLINE_SCALE_SD * math.sqrt(max(1.0 - scale_phi * scale_phi, 0.0))

    init_list = []
    for d in (0, 1):
        for st in range(n_st):
            o = int(ord_of[d, st])
            lwp = np.full(M, -np.inf, dtype=np.float64)
            for m_i, pat in enumerate(pats_tuple):
                if pat.direction == d and pat_serves_ord[m_i, o]:
                    lwp[m_i] = math.log(pat_priors[m_i]) - math.log(len(pat.stops))
            wc = float(_lse(lwp, axis=0))
            if not math.isfinite(wc):
                continue
            lwp -= wc
            init_list.append((d, st, o, wc, lwp))

    C = len(init_list)
    K = max(1, min(OFFLINE_K_INIT, OFFLINE_N_TOTAL // max(C, 1)))
    seq_d = np.array([x[0] for x in init_list], dtype=np.int32)
    seq_hist: list[tuple[int, ...]] = [(int(x[1]),) for x in init_list]
    vis_ord = np.array([x[2] for x in init_list], dtype=np.int32)
    seq_logw = np.array([x[3] for x in init_list], dtype=np.float64)
    seq_logw -= float(_lse(seq_logw, axis=0))

    delta_grid = np.linspace(-DELTA_MAX_M, DELTA_MAX_M, K)
    sc0 = np.clip(1.0 + rng.normal(0.0, OFFLINE_SCALE_SD, K), 0.92, 1.08)
    u_train = np.broadcast_to(u_stand[seq_d, vis_ord][:, None], (C, K)).copy()
    delta_p = np.broadcast_to(delta_grid[None, :], (C, K)).copy()
    scale_p = np.broadcast_to(sc0[None, :], (C, K)).copy()
    pass_ord = np.broadcast_to(vis_ord[:, None], (C, K)).copy()
    log_w_pat = np.stack([np.broadcast_to(x[4][None, :], (K, M)) for x in init_list], axis=0).copy()
    log_w_rel = np.full((C, K), -math.log(K), dtype=np.float64)
    h_ema_z2 = np.zeros((C, K), dtype=np.float64)
    h_cnt = np.zeros((C, K), dtype=np.float64)
    h_applied = np.zeros((C, K), dtype=np.float64)

    def _propagate_span(t_a: int, t_b: int):
        nonlocal C, K, seq_d, seq_hist, vis_ord, seq_logw
        nonlocal u_train, delta_p, scale_p, pass_ord, log_w_pat, log_w_rel
        nonlocal h_ema_z2, h_cnt, h_applied

        for t in range(t_a, t_b):
            v_cur = float(v_sm[t + 1]) if t + 1 < T else float(v_sm[t])
            v_prev = float(v_sm[t])
            ds_nom = 0.5 * (v_prev + v_cur) * states.DT if p_mov_sm[t] >= 0.5 else 0.0

            sc_eps = rng.normal(0.0, scale_innov, K)
            scale_p = np.clip(1.0 + scale_phi * (scale_p - 1.0) + sc_eps[None, :], 0.88, 1.12)
            if ds_nom > 0.0:
                pos_sd = math.hypot(OFFLINE_POS_STEP_NOISE_M * math.sqrt(ds_nom),
                                    VSD_POS_FACTOR * float(v_sd_sm[t]) * states.DT)
                pos_eps = rng.normal(0.0, pos_sd, K)
                u_train = u_train + ds_nom * scale_p + pos_eps[None, :]
            if phone[t] == phone_state.HANDLED:
                walk_eps = rng.normal(0.0, DELTA_HANDLED_WALK_SD_M, K)
                delta_p = np.clip(delta_p + walk_eps[None, :], -DELTA_MAX_M, DELTA_MAX_M)

            y_obs = math.nan
            y_sd = math.nan
            y_wt = YAW_WEIGHT
            if use_yaw and t + 1 < T:
                if math.isfinite(float(yaw_gyro[t + 1])):
                    y_obs = float(yaw_gyro[t + 1])
                    y_sd = YAW_SD
                    y_wt = YAW_WEIGHT
                elif math.isfinite(float(yaw_cross[t])) and v_prev > MIN_YAW_CROSS_V:
                    y_obs = float(yaw_cross[t])
                    y_sd = YAW_CROSS_SD
                    y_wt = YAW_CROSS_WEIGHT
            if math.isfinite(y_obs):
                s_phone = dir_sign_tbl[seq_d][:, None] * (u_train + delta_p)
                w_rel = np.exp(log_w_rel)
                mean_c = np.sum(w_rel * s_phone, axis=1)
                std_c = np.sqrt(np.maximum(np.sum(w_rel * (s_phone - mean_c[:, None]) ** 2, axis=1), 0.0))
                sigma_c = np.clip(YAW_SPREAD_SCALE * std_c * math.sqrt(OFFLINE_K_INIT / max(K, 1)),
                                  0.0, SIGMA_LEVELS_M[-1])
                d_flat = np.repeat(seq_d, K)
                sig_flat = np.repeat(sigma_c, K)
                km, ks = pyr.query(d_flat, s_phone.ravel(), sig_flat)
                km = km.reshape(C, K)
                ks = ks.reshape(C, K)
                v_y = v_cur if y_sd == YAW_SD else v_prev
                sd_eff = np.hypot(y_sd, ks * v_y)
                ll_y = _yaw_loglik(y_obs, km * v_y, sd_eff, y_wt)
                log_inc = _lse(log_w_rel + ll_y, axis=1)
                seq_logw += log_inc
                log_w_rel = log_w_rel + ll_y - log_inc[:, None]

            if use_heading and math.isfinite(float(hdg_deg[t])):
                h_obs = float(hdg_deg[t])
                s_phone_h = dir_sign_tbl[seq_d][:, None] * (u_train + delta_p)
                d_flat = np.repeat(seq_d, K)
                h_pred = pyr.heading_deg(d_flat, s_phone_h.ravel()).reshape(C, K)
                diff = (h_obs - h_pred + 180.0) % 360.0 - 180.0
                z2 = (diff / HEADING_SD) ** 2
                h_cnt = h_cnt + 1.0
                alpha_h = 1.0 / np.minimum(h_cnt, HEADING_EMA_MAX_N)
                h_ema_z2 = (1.0 - alpha_h) * h_ema_z2 + alpha_h * z2
                w_eff = np.minimum(h_cnt / HEADING_RAMP_S, 1.0)
                like_h = np.exp(-0.5 * h_ema_z2)
                L_head = w_eff * np.log((1.0 - HEADING_P_BAD) * like_h * math.exp(HEADING_VS_ANY) + HEADING_P_BAD)
                dl_h = L_head - h_applied
                h_applied = L_head
                log_inc_h = _lse(log_w_rel + dl_h, axis=1)
                seq_logw += log_inc_h
                log_w_rel = log_w_rel + dl_h - log_inc_h[:, None]

            while True:
                nxt = pass_ord + 1
                u_nxt = u_stand[seq_d[:, None], np.minimum(nxt, n_st - 1)]
                crossed = (nxt < n_st) & (u_train > u_nxt + PASS_MARGIN_M)
                if not crossed.any():
                    break
                ci, ki = np.nonzero(crossed)
                co = nxt[ci, ki]
                pass_ord[ci, ki] = co
                skip_pen = per_ord_skip[:, co].T
                overshot = co[:, None] > pat_last_ord[None, :]
                new_lwp = log_w_pat[ci, ki] + skip_pen + np.where(overshot, -20.0, 0.0)
                lse_p = _lse(new_lwp, axis=1)
                finite = np.isfinite(lse_p)
                dl_p = np.zeros((C, K), dtype=np.float64)
                dl_p[ci, ki] = np.where(finite, lse_p, -1e9)
                if finite.any():
                    log_w_pat[ci[finite], ki[finite]] = new_lwp[finite] - lse_p[finite, None]
                log_inc_p = _lse(log_w_rel + dl_p, axis=1)
                seq_logw += log_inc_p
                log_w_rel = log_w_rel + dl_p - log_inc_p[:, None]

            u_last_pat = u_stand[seq_d][:, pat_last_ord]
            past_end = (pat_dir[None, :] == seq_d[:, None])[:, None, :] & (u_train[:, :, None] > u_last_pat[:, None, :] + TERMINUS_OVERSHOOT_M)
            if past_end.any():
                ci, ki = np.nonzero(past_end.any(axis=2))
                new_lwp = log_w_pat[ci, ki] + np.where(past_end[ci, ki], -0.5, 0.0)
                lse_e = _lse(new_lwp, axis=1)
                finite = np.isfinite(lse_e)
                dl_e = np.zeros((C, K), dtype=np.float64)
                dl_e[ci, ki] = np.where(finite, lse_e, -1e9)
                if finite.any():
                    log_w_pat[ci[finite], ki[finite]] = new_lwp[finite] - lse_e[finite, None]
                log_inc_e = _lse(log_w_rel + dl_e, axis=1)
                seq_logw += log_inc_e
                log_w_rel = log_w_rel + dl_e - log_inc_e[:, None]

            seq_logw -= float(_lse(seq_logw, axis=0))
            max_sw = float(np.max(seq_logw))
            alive = np.isfinite(seq_logw) & (seq_logw >= max_sw - OFFLINE_PRUNE_NATS)
            if not alive.any():
                alive[int(np.argmax(seq_logw))] = True
            if not alive.all():
                aidx = np.flatnonzero(alive)
                C = len(aidx)
                seq_d = seq_d[aidx]
                seq_hist = [seq_hist[i] for i in aidx]
                vis_ord = vis_ord[aidx]
                seq_logw = seq_logw[aidx]
                seq_logw -= float(_lse(seq_logw, axis=0))
                u_train = u_train[aidx]
                delta_p = delta_p[aidx]
                scale_p = scale_p[aidx]
                pass_ord = pass_ord[aidx]
                log_w_pat = log_w_pat[aidx]
                log_w_rel = log_w_rel[aidx]
                h_ema_z2 = h_ema_z2[aidx]
                h_cnt = h_cnt[aidx]
                h_applied = h_applied[aidx]

            w_rel = np.exp(log_w_rel)
            ess = 1.0 / np.maximum(np.sum(w_rel * w_rel, axis=1), 1e-30)
            low_ess = np.flatnonzero(ess < ESS_RATIO * K)
            if len(low_ess):
                u_sys = (np.arange(K, dtype=np.float64) + rng.random()) / K
                jitter = rng.normal(0.0, DELTA_RESAMPLE_JITTER_M, K)
                for ci in low_ess:
                    cdf = np.cumsum(w_rel[ci])
                    cdf[-1] = 1.0
                    pick = np.minimum(np.searchsorted(cdf, u_sys), K - 1)
                    u_train[ci] = u_train[ci, pick]
                    delta_p[ci] = np.clip(delta_p[ci, pick] + jitter, -DELTA_MAX_M, DELTA_MAX_M)
                    scale_p[ci] = scale_p[ci, pick]
                    pass_ord[ci] = pass_ord[ci, pick]
                    log_w_pat[ci] = log_w_pat[ci, pick]
                    h_ema_z2[ci] = h_ema_z2[ci, pick]
                    h_cnt[ci] = h_cnt[ci, pick]
                    h_applied[ci] = h_applied[ci, pick]
                    log_w_rel[ci] = -math.log(K)

    o_grid = np.arange(n_st, dtype=np.int32)
    o_m1 = np.maximum(o_grid - 1, 0)
    cs_om1 = cum_skip[:, o_m1]
    unserved_pen = np.where(pat_serves_ord, 0.0, log_unserved)

    for j in range(1, J):
        _propagate_span(int(t_stop[j - 1]), int(t_stop[j]))

        is_ch = bool(is_chime_stop[j])
        valid_o = o_grid[None, :] > vis_ord[:, None]
        u_st_c = u_stand[seq_d]
        u_vis_c = u_stand[seq_d, vis_ord]
        leg_c = np.maximum(u_st_c - u_vis_c[:, None], 100.0)
        err_c = u_train[:, :, None] - u_st_c[:, None, :]
        ll_dist = np.where(
            valid_o[:, None, :],
            _stop_match_loglik(err_c, leg_c[:, None, :], log_l_avg,
                               core_min_sd=OFFLINE_STOP_CORE_MIN_SD_M,
                               core_rel_sd=OFFLINE_STOP_CORE_REL_SD),
            -np.inf,
        )
        cs_pc = cum_skip[:, pass_ord].transpose(1, 2, 0)
        delta_skip = cs_om1[None, None, :, :] - cs_pc[:, :, :, None]
        if not is_ch:
            delta_skip = np.minimum(delta_skip, 0.0)
        cand_pat_delta = delta_skip + unserved_pen[None, None, :, :]
        ll_pat = _lse(log_w_pat[:, :, :, None] + cand_pat_delta, axis=2)

        ll_real_prior = 0.0 if is_ch else math.log(OFFLINE_P_SILENT_REAL)
        ll_st = np.where(valid_o[:, None, :], ll_real_prior + ll_dist + ll_pat, -np.inf)
        if not is_ch:
            ll_st = np.where(pass_ord[:, :, None] < o_grid[None, None, :], ll_st, -np.inf)
        ll_false_val = math.log(P_CHIME_OFF_STATION) if is_ch else math.log(1.0 - OFFLINE_P_SILENT_REAL)
        ll_off = np.full((C, K, 1), ll_false_val, dtype=np.float64)
        ll_opts = np.concatenate([ll_st, ll_off], axis=2)

        log_inc_opt = _lse(log_w_rel[:, :, None] + ll_opts, axis=1)
        cand_sw = seq_logw[:, None] + log_inc_opt

        flat_sw = cand_sw.ravel()
        max_sw = float(np.max(flat_sw))
        keep_flat = np.flatnonzero(np.isfinite(flat_sw) & (flat_sw >= max_sw - OFFLINE_PRUNE_NATS))
        if not len(keep_flat):
            keep_flat = np.array([int(np.argmax(flat_sw))])
        keep_flat = keep_flat[np.argsort(-flat_sw[keep_flat])[:OFFLINE_MAX_CLUSTERS]]

        C_new = len(keep_flat)
        K_new = max(20, min(OFFLINE_K_MAX, OFFLINE_N_TOTAL // max(C_new, 1)))
        u_sys = (np.arange(K_new, dtype=np.float64) + rng.random()) / K_new
        jitter = rng.normal(0.0, DELTA_RESAMPLE_JITTER_M, K_new)
        snap_eps = rng.normal(0.0, SPOT_SNAP_SD_M, K_new)

        n_seq_d = np.empty(C_new, dtype=np.int32)
        n_seq_hist: list[tuple[int, ...]] = []
        n_vis_ord = np.empty(C_new, dtype=np.int32)
        n_seq_logw = np.empty(C_new, dtype=np.float64)
        n_u = np.empty((C_new, K_new), dtype=np.float64)
        n_del = np.empty((C_new, K_new), dtype=np.float64)
        n_sc = np.empty((C_new, K_new), dtype=np.float64)
        n_po = np.empty((C_new, K_new), dtype=np.int32)
        n_lwp = np.empty((C_new, K_new, M), dtype=np.float64)
        n_hez = np.empty((C_new, K_new), dtype=np.float64)
        n_hc = np.empty((C_new, K_new), dtype=np.float64)
        n_ha = np.empty((C_new, K_new), dtype=np.float64)

        stride = n_st + 1
        for ni, fi in enumerate(keep_flat):
            pc = int(fi // stride)
            opt = int(fi % stride)
            d_c = int(seq_d[pc])
            lw_cond = log_w_rel[pc] + ll_opts[pc, :, opt]
            lw_cond -= float(_lse(lw_cond, axis=0))
            w_cond = np.exp(lw_cond)
            w_cond /= w_cond.sum()
            cdf = np.cumsum(w_cond)
            cdf[-1] = 1.0
            pick = np.minimum(np.searchsorted(cdf, u_sys), K - 1)

            n_seq_d[ni] = d_c
            n_seq_logw[ni] = float(flat_sw[fi])
            n_del[ni] = np.clip(delta_p[pc, pick] + jitter, -DELTA_MAX_M, DELTA_MAX_M)
            n_sc[ni] = scale_p[pc, pick]
            n_hez[ni] = h_ema_z2[pc, pick]
            n_hc[ni] = h_cnt[pc, pick]
            n_ha[ni] = h_applied[pc, pick]

            if opt < n_st:
                n_vis_ord[ni] = opt
                n_seq_hist.append(seq_hist[pc] + (int(st_of[d_c, opt]),))
                n_u[ni] = u_stand[d_c, opt] + snap_eps
                n_po[ni] = opt
                lwp_up = log_w_pat[pc, pick] + cand_pat_delta[pc, pick, :, opt]
                lwp_up -= _lse(lwp_up, axis=1)[:, None]
                n_lwp[ni] = lwp_up
            else:
                n_vis_ord[ni] = vis_ord[pc]
                n_seq_hist.append(seq_hist[pc] + (-1,))
                n_u[ni] = u_train[pc, pick]
                n_po[ni] = pass_ord[pc, pick]
                n_lwp[ni] = log_w_pat[pc, pick]

        C, K = C_new, K_new
        seq_d, seq_hist, vis_ord = n_seq_d, n_seq_hist, n_vis_ord
        seq_logw = n_seq_logw - float(_lse(n_seq_logw, axis=0))
        u_train, delta_p, scale_p, pass_ord = n_u, n_del, n_sc, n_po
        log_w_pat = n_lwp
        log_w_rel = np.full((C, K), -math.log(K), dtype=np.float64)
        h_ema_z2, h_cnt, h_applied = n_hez, n_hc, n_ha

    if int(t_stop[-1]) < T - 1:
        _propagate_span(int(t_stop[-1]), T - 1)

    seq_logw -= float(_lse(seq_logw, axis=0))
    seq_p = np.exp(seq_logw)
    seq_p /= seq_p.sum()

    best_c = int(np.argmax(seq_p))
    path = np.array(seq_hist[best_c], dtype=int)
    path_dir = int(seq_d[best_c])
    path_p = float(seq_p[best_c])

    smooth = np.zeros((J, n_st, 2), dtype=np.float64)
    p_real = np.zeros(J, dtype=np.float64)
    for ci in range(C):
        pc_w = float(seq_p[ci])
        d_c = int(seq_d[ci])
        for j, st_j in enumerate(seq_hist[ci]):
            if st_j >= 0:
                smooth[j, st_j, d_c] += pc_w
                p_real[j] += pc_w
    for j in range(J):
        if p_real[j] > 0.0:
            smooth[j] /= p_real[j]

    w_ck = seq_p[:, None] * np.exp(log_w_rel)
    pattern_p = np.einsum("ck,ckm->m", w_ck, np.exp(log_w_pat))
    ps_tot = float(pattern_p.sum())
    if ps_tot > 0.0:
        pattern_p /= ps_tot
    dm = float(np.sum(w_ck * delta_p))
    dsd = math.sqrt(max(float(np.sum(w_ck * (delta_p - dm) ** 2)), 0.0))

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
        patterns=pats_tuple, pattern_p_filt=None, pattern_p=pattern_p,
    )
    return HindsightResult(
        loc=loc, is_chime_stop=is_chime_stop,
        s_smooth=s_smooth, delta_smooth=dm, delta_smooth_sd=dsd,
        n_seq_final=C, elapsed_s=time.perf_counter() - t_wall0,
    )
