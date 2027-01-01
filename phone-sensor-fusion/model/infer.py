"""Run the model on one recording's measurements.

    result = infer(params, frames)

Online (`v_filt`, `alpha`, `alpha_now`, `gamma_upto`): a single causal forward HMM pass
paired with `along.Live` (pure-IMU vibration-axis + door-chime gravity calibrator, read in
the causal gyro frame `acc_live`) and, when rumble is used, `emissions.RumbleLive`. There
is no shadow blind HMM and no 24-direction particle filter.

At each stop detected by the causal station layer (`Result.pending_at(t1)`), the prefix
`[0..t1]` is re-projected strictly causally using only measurements up to `t1` (respecting
`WHEEL_LAG`): pre-lock heading gaps are back-filled through resting curves, 3-D gravity and
residual drift are smoothed over `[0..t1]`, and the prefix is stepped forward so Leg 1 (and
every subsequent leg) benefits from the best heading and gravity known at that stop.

Hindsight (`v`, `mode_p`, `path`): one forward-backward + Viterbi pass using `along.Live`
in the offline gyro frame (`acc_frame`) followed by `along.smooth_along` (gravity and
residual drift smoothed across the whole recording).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
import math

import numpy as np
from scipy import sparse
from scipy.sparse import _sparsetools

from common.dsp import quat_conj, quat_mul

from features import phone_state
from model import along, emissions, hmm, states
from labels.frames import CLOSE_CHIME, OPEN, OPEN_CHIME
from model.fit import CHIME_EDGES

N_REFINE = 2
# Accelerometer line spectrum (`accel_spec`) uses a 5.12 s window centred on each frame's
# middle (features/frames.py: ACC_NWIN = 512, pad = 206 -> last sample at n + 3.05 s), so
# frame n's wheel-rotation lines arrive at the end of second n + 3.
WHEEL_LAG = 3
_FAST_MASK = states.V >= along.FAST_V
_MOV_MASK = states.V >= 3.0
_REPROJ_MIN_T = 15
REANCHOR_OPEN = 1
REANCHOR_CLOSE = 2


@dataclass
class PendingWindow:
    """The unsettled tail `s_end + 1 .. t1` at live second `t1`, stepped forward from the
    settled belief at `s_end` without wheel-rotation lines (or, when `s_end == -1` at a
    causal stop re-projection, the entire causally re-projected prefix `0 .. t1`)."""
    s_end: int  # last settled frame (-1 if t1 < WHEEL_LAG or full-prefix re-projection)
    alpha: np.ndarray  # [L, N] filtered posteriors for frames s_end + 1 .. t1
    b: np.ndarray  # [L, N] scaled emissions for frames s_end + 1 .. t1
    bwd: object  # callable(y, k) -> [N] backward step for transition into pending frame k
    u_frame: np.ndarray | None = None  # [M, 3] travel heading in live gyro frame for steps step_start..t1-1
    yaw_cross: np.ndarray | None = None  # [M] sideways-accel yaw rate for steps step_start..t1-1
    step_start: int = 0
    valid_upto: int = -1  # when s_end == -1: frames <= valid_upto match previous re-projection


@dataclass
class Result:
    v: np.ndarray  # [T] posterior mean speed (smoothed), m/s
    v_sd: np.ndarray  # [T] posterior sd of speed
    v_filt: np.ndarray  # [T] filtered (settled, with wheel) mean speed
    mode_p: np.ndarray  # [T, 6] smoothed mode probabilities (labels.frames order)
    path_mode: np.ndarray  # [T] Viterbi mode
    path_v: np.ndarray  # [T] Viterbi speed
    path_regime: np.ndarray  # [T] Viterbi regime (states.REGIMES), -1 standing
    phone: np.ndarray  # [T] phone state (RESTING / HELD / HANDLED)
    loglik: float
    gamma: np.ndarray = None  # [T, N] smoothed state posteriors (states.py order)
    alpha: np.ndarray = None  # [T, N] filtered (settled) state posteriors
    alpha_now: np.ndarray = None  # [T, N] current (live) state posteriors without wheel on last WHEEL_LAG s
    along: along.Along = None  # the along-track acceleration as the hindsight pass used it (None: not used)
    live: along.LiveTrace = None  # ... and as the online filter had it (None: not used)
    # [T] the train's yaw rate (rad/s, positive = turning left) as its sideways acceleration
    # over its speed has it, in any phone state (model/along.py, Curves); nan where the
    # direction isn't known or the speed is under along.CROSS_MIN_V
    yaw_cross: np.ndarray = None
    yaw_cross_filt: np.ndarray = None  # the same as known at each second
    msgs: hmm.Messages = None  # the online pass's messages, its emissions and transitions,
    log_b: np.ndarray = None  # for smoothing given only the measurements up to a frame
    trans: object = None  # (gamma_upto)
    tone_ll: np.ndarray = None  # [T, N_V] from emissions.log_emissions (reused by ride_view)
    wheel_ll: np.ndarray = None  # [T, N_V] from emissions.log_emissions (reused by ride_view)
    rumble_offset: float | None = None  # whole-recording rumble gain offset (dB), None if unused
    rumble_offset_live: np.ndarray = None  # [T] causal rumble gain offset (dB), nan before lock
    _pending_fn: object = None  # callable(t1) -> PendingWindow | None
    loc_online: object = None  # pf.OnlineLocalisation when inferred with localise=True

    @property
    def mode_p_filt(self) -> np.ndarray:
        """[T, 6] filtered (settled) mode probabilities."""
        return states.mode_probs(self.alpha)

    @property
    def mode_p_now(self) -> np.ndarray:
        """[T, 6] current (live) mode probabilities (without wheel on the last WHEEL_LAG s)."""
        return states.mode_probs(self.alpha_now) if self.alpha_now is not None else self.mode_p_filt

    @property
    def v_now(self) -> np.ndarray:
        """[T] current (live) posterior mean speed (m/s)."""
        return self.alpha_now @ states.V if self.alpha_now is not None else self.v_filt

    def pending_at(self, t1: int) -> PendingWindow | None:
        """The unsettled tail (or causally re-projected prefix) at live second `t1`."""
        return self._pending_fn(t1) if self._pending_fn is not None else None

    def gamma_upto(self, t1: int) -> np.ndarray:
        """[t1 + 1, N] state posteriors of each frame up to t1, given the measurements up to
        t1: what a phone could know at frame t1 about the ride so far."""
        return hmm.smooth_upto(self.msgs, self.log_b, self.trans, t1)

    def v_upto(self, t1: int) -> np.ndarray:
        """[t1 + 1] posterior mean speed of each frame up to t1, given the measurements up to t1."""
        return self.gamma_upto(t1) @ states.V

    @property
    def distance(self) -> np.ndarray:
        """[T+1] metres travelled by the start of each frame (smoothed)."""
        return np.r_[0, np.cumsum(self.v * states.DT)]

    @property
    def distance_filt(self) -> np.ndarray:
        return np.r_[0, np.cumsum(self.v_filt * states.DT)]


class _Trans:
    """Per-step sparse transitions using CSC/CSR matvecs over the quiet transition sparsity
    plus cached log data for Viterbi. Optionally multiplies along-track accel factors and
    an AR(1) rumble transition factor onto non-reanchor transitions."""

    def __init__(self, base: dict, heard: np.ndarray, factors: np.ndarray | None = None,
                 used: np.ndarray | None = None, ar: tuple | None = None):
        self._base = base
        self.A = base["A"]
        self.A_quiet = base["A_quiet"]
        self.dv_at = base["dv_at"]
        self.log_A = base["log_A"]
        self.log_Aq = base["log_Aq"]
        self.log_Aq_csc = base["log_Aq_csc"]
        self.Aq_csc = base["Aq_csc"]
        self.Aq_dv_at = base["Aq_dv_at"]
        self.Aq_bwd_dv_at = base["Aq_bwd_dv_at"]
        self.Aq_plain_bwd = base["Aq_plain_bwd"]
        self.A_is_aq = base["A_is_aq"]
        self.re_to_u = base["re_to_u"]
        self.heard = heard
        self.factors = factors
        self.used = used
        self._buf = sparse.csc_array((self.A.data.copy(), self.A.indices, self.A.indptr), shape=self.A.shape)
        self._d_buf = np.empty(len(self.Aq_csc.data))
        self._t_buf = np.empty(len(self.Aq_csc.data))
        with np.errstate(divide="ignore"):
            self.log_factors = None if factors is None else np.log(factors)
        if ar is not None:
            ar_dmu, ar_y, ar_sd, ar_w = ar
            self._ar_u_dmu, self._ar_inv = np.unique(np.round(ar_dmu, 5), return_inverse=True)
            self._ar_bwd_inv = self._ar_inv[base["Aq_T_perm"]]
            self._ar_y = np.asarray(ar_y, float)
            self._ar_sd = ar_sd
            self._ar_w = float(ar_w)
            self._ar_u_cache: dict[int, np.ndarray | None] = {}
        else:
            self._ar_y = None
            self._ar_bwd_inv = None
            self._ar_u_cache = {}

    def _ar_u(self, t: int) -> np.ndarray | None:
        if self._ar_y is None:
            return None
        hit = self._ar_u_cache.get(t, False)
        if hit is not False:
            return hit
        y = float(self._ar_y[t])
        if not math.isfinite(y):
            self._ar_u_cache[t] = None
            return None
        sd = float(self._ar_sd[t]) if np.ndim(self._ar_sd) else float(self._ar_sd)
        val = emissions.ar1_rumble_factor(y, self._ar_u_dmu, sd, self._ar_w)
        self._ar_u_cache[t] = val
        return val

    def _log_ar_u(self, t: int) -> np.ndarray | None:
        if self._ar_y is None:
            return None
        y = float(self._ar_y[t])
        if not math.isfinite(y):
            return None
        sd = float(self._ar_sd[t]) if np.ndim(self._ar_sd) else float(self._ar_sd)
        return emissions.log_ar1_rumble_factor(y, self._ar_u_dmu, sd, self._ar_w)

    def _ar_factor(self, t: int) -> np.ndarray | None:
        u = self._ar_u(t)
        return None if u is None else u[self._ar_inv]

    def __call__(self, t: int):
        h = int(self.heard[t])
        B = (self.A if h == REANCHOR_OPEN else
             self._base["A_close"] if h == REANCHOR_CLOSE else
             self._base["A_both"] if h == (REANCHOR_OPEN | REANCHOR_CLOSE) else
             self.A_quiet)
        af = self._ar_factor(t)
        has_f = self.factors is not None and (self.used is None or self.used[t])
        if not has_f and af is None:
            return B
        if has_f:
            np.multiply(B.data, self.factors[t][self.dv_at], out=self._buf.data)
        else:
            np.copyto(self._buf.data, B.data)
        if af is not None:
            self._buf.data[self.A_is_aq] *= af
        return self._buf

    def fwd(self, x: np.ndarray, t: int) -> np.ndarray:
        N = states.N
        open_st = states.idx(OPEN_CHIME)
        close_st = states.idx(CLOSE_CHIME)
        has_f = self.factors is not None and (self.used is None or self.used[t])
        au = self._ar_u(t)
        if au is None and not has_f:
            d = self.Aq_csc.data
        else:
            d = self._d_buf
            if au is not None:
                np.take(au, self._ar_inv, out=self._t_buf)
                np.multiply(self.Aq_csc.data, self._t_buf, out=d)
                if has_f:
                    np.take(self.factors[t], self.Aq_dv_at, out=self._t_buf)
                    d *= self._t_buf
            else:
                np.take(self.factors[t], self.Aq_dv_at, out=self._t_buf)
                np.multiply(self.Aq_csc.data, self._t_buf, out=d)
        out = np.zeros(N)
        _sparsetools.csr_matvec(N, N, self.Aq_csc.indptr, self.Aq_csc.indices, d, x, out)
        h = int(self.heard[t])
        if h:
            n_t = (1 if h & REANCHOR_OPEN else 0) + (1 if h & REANCHOR_CLOSE else 0)
            out *= 1.0 - n_t * emissions.P_REANCHOR
            mass = emissions.P_REANCHOR * (float(x @ self.factors[t][self.re_to_u]) if has_f else float(x.sum()))
            if h & REANCHOR_OPEN:
                out[open_st] += mass
            if h & REANCHOR_CLOSE:
                out[close_st] += mass
        return out

    def bwd(self, y: np.ndarray, t: int) -> np.ndarray:
        has_f = self.factors is not None and (self.used is None or self.used[t])
        return _bwd_one_fast(self._base, int(self.heard[t]), self.factors[t] if has_f else None,
                             self._ar_u(t), self._ar_bwd_inv, y, self._d_buf, self._t_buf)

    def log_data_quiet(self, t: int) -> np.ndarray:
        has_f = self.log_factors is not None and (self.used is None or self.used[t])
        lau = self._log_ar_u(t)
        if not has_f and lau is None:
            return self.log_Aq_csc
        d = self._d_buf
        if has_f:
            np.take(self.log_factors[t], self.Aq_dv_at, out=self._t_buf)
            np.add(self.log_Aq_csc, self._t_buf, out=d)
        else:
            np.copyto(d, self.log_Aq_csc)
        if lau is not None:
            np.take(lau, self._ar_inv, out=self._t_buf)
            d += self._t_buf
        return d

    def log_data(self, t: int) -> np.ndarray:
        h = int(self.heard[t])
        base = (self.log_A if h == REANCHOR_OPEN else
                self._base["log_A_close"] if h == REANCHOR_CLOSE else
                self._base["log_A_both"] if h == (REANCHOR_OPEN | REANCHOR_CLOSE) else
                self.log_Aq)
        has_f = self.log_factors is not None and (self.used is None or self.used[t])
        lau = self._log_ar_u(t)
        if not has_f and lau is None:
            return base
        out = (base + self.log_factors[t][self.dv_at]) if has_f else base.copy()
        if lau is not None:
            out[self.A_is_aq] += lau[self._ar_inv]
        return out


def _prep_transitions(p: dict) -> dict:
    """Precompute the sparse CSC/CSR representations of A (open / close / both) and A_quiet once per infer()."""
    N = states.N
    Aq_dense = emissions.transition(p, reanchor=False)
    open_chime_st = states.idx(OPEN_CHIME)
    close_chime_st = states.idx(CLOSE_CHIME)
    P_R = emissions.P_REANCHOR
    A_open_d = Aq_dense * (1.0 - P_R)
    A_open_d[:, open_chime_st] += P_R
    A_close_d = Aq_dense * (1.0 - P_R)
    A_close_d[:, close_chime_st] += P_R
    A_both_d = Aq_dense * (1.0 - 2.0 * P_R)
    A_both_d[:, open_chime_st] += P_R
    A_both_d[:, close_chime_st] += P_R
    A_both = sparse.csc_array(A_both_d)
    cols = np.repeat(np.arange(N), np.diff(A_both.indptr))
    A = sparse.csc_array((A_open_d[A_both.indices, cols], A_both.indices, A_both.indptr), shape=A_both.shape)
    A_close = sparse.csc_array((A_close_d[A_both.indices, cols], A_both.indices, A_both.indptr), shape=A_both.shape)
    A_quiet = sparse.csc_array((Aq_dense[A_both.indices, cols], A_both.indices, A_both.indptr), shape=A_both.shape)
    dv_nz = states.V[cols] - states.V[A_both.indices]
    dv_u, dv_at = np.unique(dv_nz, return_inverse=True)
    Aq_csc = sparse.csc_array(Aq_dense)
    aq_cols = np.repeat(np.arange(N), np.diff(Aq_csc.indptr))
    aq_rows = Aq_csc.indices
    Aq_dv_at = np.searchsorted(dv_u, states.V[aq_cols] - states.V[aq_rows])
    Aq_T_perm = sparse.csc_array((np.arange(len(Aq_csc.data)), Aq_csc.indices, Aq_csc.indptr), shape=Aq_csc.shape).tocsr().data
    Aq_bwd_dv_at = Aq_dv_at[Aq_T_perm]
    open_self_idx = int(np.flatnonzero((aq_rows == open_chime_st) & (aq_cols == open_chime_st))[0])
    close_self_idx = int(np.flatnonzero((aq_rows == close_chime_st) & (aq_cols == close_chime_st))[0])
    with np.errstate(divide="ignore"):
        log_A, log_A_close, log_A_both = np.log(A.data), np.log(A_close.data), np.log(A_both.data)
        log_Aq, log_Aq_csc = np.log(A_quiet.data), np.log(Aq_csc.data)
    return {
        "A": A, "A_close": A_close, "A_both": A_both, "A_quiet": A_quiet,
        "dv_u": dv_u, "dv_at": dv_at,
        "log_A": log_A, "log_A_close": log_A_close, "log_A_both": log_A_both,
        "log_Aq": log_Aq, "log_Aq_csc": log_Aq_csc,
        "Aq_csc": Aq_csc, "Aq_rows": aq_rows, "Aq_cols": aq_cols, "Aq_dv_at": Aq_dv_at,
        "Aq_T_perm": Aq_T_perm, "Aq_bwd_dv_at": Aq_bwd_dv_at, "A_is_aq": A_quiet.data > 0,
        "Aq_plain_bwd": sparse.csr_array(Aq_dense),
        "re_to_u": np.searchsorted(dv_u, -states.V),
        "open_self_idx": open_self_idx,
        "close_self_idx": close_self_idx,
    }


def _bwd_one_fast(base: dict, heard_t: int | bool, f_all: np.ndarray | None,
                  af_u: np.ndarray | None, ar_bwd_inv: np.ndarray | None,
                  y: np.ndarray, d_buf: np.ndarray, t_buf: np.ndarray) -> np.ndarray:
    """Single-step backward matvec without temporary allocations or Aq_T_perm gather."""
    N = states.N
    open_st = states.idx(OPEN_CHIME)
    close_st = states.idx(CLOSE_CHIME)
    M = base["Aq_plain_bwd"]
    if af_u is None and f_all is None:
        d_bwd = M.data
    else:
        d_bwd = d_buf
        if af_u is not None:
            np.take(af_u, ar_bwd_inv, out=t_buf)
            np.multiply(M.data, t_buf, out=d_bwd)
            if f_all is not None:
                np.take(f_all, base["Aq_bwd_dv_at"], out=t_buf)
                d_bwd *= t_buf
        else:
            np.take(f_all, base["Aq_bwd_dv_at"], out=t_buf)
            np.multiply(M.data, t_buf, out=d_bwd)
    out = np.zeros(N)
    _sparsetools.csr_matvec(N, N, M.indptr, M.indices, d_bwd, y, out)
    h = int(heard_t)
    if h:
        n_t = (1 if h & REANCHOR_OPEN else 0) + (1 if h & REANCHOR_CLOSE else 0)
        out *= 1.0 - n_t * emissions.P_REANCHOR
        ys = ((float(y[open_st]) if h & REANCHOR_OPEN else 0.0)
              + (float(y[close_st]) if h & REANCHOR_CLOSE else 0.0))
        if f_all is not None:
            out += (emissions.P_REANCHOR * ys) * f_all[base["re_to_u"]]
        else:
            out += emissions.P_REANCHOR * ys
    return out


def _bwd_one(base: dict, heard_t: int | bool, f_all: np.ndarray | None,
             af: np.ndarray | None, y: np.ndarray) -> np.ndarray:
    """Single-step backward matvec matching `_Trans.bwd`."""
    N = states.N
    open_st = states.idx(OPEN_CHIME)
    close_st = states.idx(CLOSE_CHIME)
    M = base["Aq_plain_bwd"]
    if af is None and f_all is None:
        d_bwd = M.data
    else:
        d = base["Aq_csc"].data * af if af is not None else base["Aq_csc"].data
        if f_all is not None:
            d = d * f_all[base["Aq_dv_at"]]
        d_bwd = d[base["Aq_T_perm"]]
    out = np.zeros(N)
    _sparsetools.csr_matvec(N, N, M.indptr, M.indices, d_bwd, y, out)
    h = int(heard_t)
    if h:
        n_t = (1 if h & REANCHOR_OPEN else 0) + (1 if h & REANCHOR_CLOSE else 0)
        out *= 1.0 - n_t * emissions.P_REANCHOR
        ys = ((float(y[open_st]) if h & REANCHOR_OPEN else 0.0)
              + (float(y[close_st]) if h & REANCHOR_CLOSE else 0.0))
        if f_all is not None:
            out += (emissions.P_REANCHOR * ys) * f_all[base["re_to_u"]]
        else:
            out += emissions.P_REANCHOR * ys
    return out


def _first_chime_only(heard: np.ndarray, window_s: int = 20) -> np.ndarray:
    """Keep only the first door-chime cluster (within `window_s` of the first heard chime).
    In hindsight smoothing and `smooth_upto`, P_REANCHOR is only needed to override
    pre-boarding platform noise at boarding; allowing a cheap jump at later stops lets the
    smoother skip braking when the rider gets up early."""
    out = np.zeros_like(heard)
    nz = np.flatnonzero(heard)
    if len(nz):
        keep = nz[nz <= nz[0] + window_s]
        out[keep] = heard[keep]
    return out


def _cov_array(f: dict, key: str, T: int) -> np.ndarray:
    if key in f:
        return f[key][:T].astype(float)
    return np.zeros((T, 3, 3), dtype=float)


def infer(p: dict, f: dict, use=emissions.ALL, *, localise: bool = False,
          patterns=None, pf_seed: int = 0, pf_p_skip_known: float | None = None) -> Result:
    phone = phone_state.classify(f)
    T = len(phone)
    parts: dict = {}
    q_rmb = p["level"]["rumble"]
    use_rumble = "rumble" in use and bool(q_rmb)
    ar_phi = float(q_rmb.get("ar_phi", 0.0)) if use_rumble else 0.0
    use_ar_rumble = use_rumble and ar_phi > 0.0
    base_use = tuple(m for m in use if m != "rumble")
    has_speed_base = any(m in base_use for m in ("tone", "wheel", "vib", "sway"))
    log_b_base = emissions.log_emissions(p, f, phone, base_use, parts=parts)
    base = _prep_transitions(p)
    dv_u = base["dv_u"]
    gate_chime = "chime" in use
    heard = np.zeros(T, np.int8)  # [t]: bitmask of chimes that step t -> t + 1 may re-anchor into
    if gate_chime:
        heard[:-1] |= np.where(f["open_chime"][1:T] >= CHIME_EDGES[0], REANCHOR_OPEN, 0).astype(np.int8)
        heard[:-1] |= np.where(f["close_chime"][1:T] >= CHIME_EDGES[0], REANCHOR_CLOSE, 0).astype(np.int8)
    heard_smooth = _first_chime_only(heard)
    prior = emissions.prior()

    rumble_x = f["rumble_db"][:T].astype(float) if use_rumble else None
    ar_dmu = ar_u_dmu = ar_inv = None
    ar_w = float(q_rmb["ar_weight"]) if use_ar_rumble else 0.0
    if use_ar_rumble:
        mu_rmb = emissions.level_mu(q_rmb)
        ar_dmu = mu_rmb[base["Aq_cols"]] - ar_phi * mu_rmb[base["Aq_rows"]]
        ar_u_dmu, ar_inv = np.unique(np.round(ar_dmu, 5), return_inverse=True)

    def _rumble_inputs(off: float | None):
        if off is None:
            return log_b_base, None
        tone_adj = None
        if "tone" in parts:
            w_g = emissions.tone_rumble_gate(rumble_x, off)
            if (w_g < 1.0).any():
                tone_adj = (w_g - 1.0)[:, None] * parts["tone"]
        if use_ar_rumble:
            lb = log_b_base.copy()
            lb[:1] += emissions.rumble_ll(q_rmb, rumble_x[:1], off)
            if tone_adj is not None:
                lb[:, states.N_STOPPED:] += states.over_regimes(tone_adj)
            ar_y = (rumble_x[1:] - off) - ar_phi * (rumble_x[:-1] - off)
            return lb, (ar_dmu, ar_y, float(q_rmb["ar_sd"]), ar_w)
        lb = log_b_base + emissions.rumble_ll(q_rmb, rumble_x, off)
        if tone_adj is not None:
            lb[:, states.N_STOPPED:] += states.over_regimes(tone_adj)
        return lb, None

    has_wheel = "wheel" in use and "wheel" in parts
    b_base = np.exp(log_b_base - log_b_base.max(axis=1, keepdims=True))
    log_b_prompt = b_prompt = None
    if has_wheel:
        log_b_prompt = log_b_base.copy()
        log_b_prompt[:, states.N_STOPPED:] -= states.over_regimes(parts["wheel"])
        b_prompt = np.exp(log_b_prompt - log_b_prompt.max(axis=1, keepdims=True))

    if "accel" in use:
        return _infer_with_accel(
            f, phone, T, parts, log_b_base, b_base, log_b_prompt, b_prompt, base,
            has_wheel, gate_chime, heard, heard_smooth, prior,
            q_rmb, use_rumble, use_ar_rumble, rumble_x, ar_dmu, ar_u_dmu, ar_inv, ar_w, _rumble_inputs,
            localise=localise, patterns=patterns, pf_seed=pf_seed, pf_p_skip_known=pf_p_skip_known,
        )

    # ---- inference without accelerometer (ablations / minimal sensor sets) ----
    log_b = log_b_base
    rumble_offset = None
    trans = _Trans(base, heard_smooth)
    msgs = hmm.messages(log_b, trans, prior)
    gamma, loglik = msgs.gamma, msgs.loglik
    if use_rumble:
        rumble_offset = emissions.estimate_rumble_offset(q_rmb, rumble_x, gamma, door_only=not has_speed_base)
        if rumble_offset is not None:
            log_b, ar_arg = _rumble_inputs(rumble_offset)
            trans = _Trans(base, heard_smooth, ar=ar_arg)
            msgs = hmm.messages(log_b, trans, prior)
            gamma, loglik = msgs.gamma, msgs.loglik
        for _ in range(N_REFINE):
            rumble_offset = emissions.estimate_rumble_offset(q_rmb, rumble_x, gamma)
            log_b, ar_arg = _rumble_inputs(rumble_offset)
            trans = _Trans(base, heard_smooth, ar=ar_arg)
            msgs = hmm.messages(log_b, trans, prior)
            gamma, loglik = msgs.gamma, msgs.loglik
    path = hmm.viterbi(log_b, trans, prior)
    v = gamma @ states.V
    yaw_cross, yaw_cross_filt = np.full(T, np.nan), np.full(T, np.nan)
    rumble_offset_live = None
    log_b_out = log_b
    alpha_now = None
    pending_fn = None

    def _build_pending(alpha_base, init_start, init_snap, step_one):
        N = states.N

        def _run(t1: int) -> PendingWindow:
            s_end = t1 - WHEEL_LAG if t1 >= WHEEL_LAG else -1
            t_start = s_end + 1
            L = t1 - s_end
            al_p = np.empty((L, N))
            b_p = np.empty((L, N))
            ar_p: list[tuple[float, float] | None] = [None] * L
            if s_end < 0:
                a0 = prior * b_prompt[0]
                al_cur = a0 / a0.sum()
                state = init_start(al_cur)
                al_p[0] = al_cur
                b_p[0] = b_prompt[0]
                k0 = 1
            else:
                al_cur = alpha_base[s_end]
                state = init_snap(s_end)
                k0 = 0
            for k in range(k0, L):
                st = t_start + k - 1
                al_cur, state, b_n, ar_obs = step_one(
                    st, al_cur, state, log_b_prompt[st + 1], b_prompt[st + 1])
                al_p[k] = al_cur
                b_p[k] = b_n
                ar_p[k] = ar_obs

            def _bwd(y, k):
                st = t_start + k - 1
                obs = ar_p[k]
                af = (emissions.ar1_rumble_factor(obs[0], ar_u_dmu, obs[1], ar_w)[ar_inv]
                      if obs is not None and ar_u_dmu is not None else None)
                return _bwd_one(base, int(heard_smooth[st]), None, af, y)

            return PendingWindow(s_end=s_end, alpha=al_p, b=b_p, bwd=_bwd)

        al_now = np.empty_like(alpha_base)
        for t in range(T):
            al_now[t] = _run(t).alpha[-1]
        return _run, al_now

    if use_rumble:
        N = states.N
        open_chime_st = states.idx(OPEN_CHIME)
        close_chime_st = states.idx(CLOSE_CHIME)
        open_self_idx = base["open_self_idx"]
        close_self_idx = base["close_self_idx"]
        door_states = list(emissions.DOOR_STATES)
        jump_states = states.V > along.MAX_DV * states.DT
        P_R = emissions.P_REANCHOR
        log_b_live = log_b_base.copy()
        b = b_base.copy()
        r_tracker = emissions.RumbleLive(q_rmb)
        rumble_offset_live = np.full(T, np.nan)
        Aq_csc = base["Aq_csc"]
        if use_ar_rumble:
            ar_y_live = np.full(max(T - 1, 0), np.nan)
            ar_sd_live = np.full(max(T - 1, 0), float(q_rmb["ar_sd"]))
        alpha, c = np.zeros_like(msgs.alpha), np.zeros(T)
        plain_buf = np.empty(N)
        door_only = not has_speed_base
        tone_full = states.over_regimes(parts["tone"]) if "tone" in parts else None

        def _tone_gate_vec_no_acc(t_idx: int, r_off_val: float):
            if tone_full is None:
                return None
            w_t = emissions.tone_rumble_gate(float(rumble_x[t_idx]), r_off_val)
            if w_t >= 1.0:
                return None
            v_adj = np.zeros(N)
            v_adj[states.N_STOPPED:] = (w_t - 1.0) * tone_full[t_idx]
            return v_adj

        def _step_rumble(t: int, al_t: np.ndarray, r_trk, seen_door: bool, left_first_door: bool, q_jump: tuple[float, float],
                         lb_next_base: np.ndarray, b_next_in: np.ndarray):
            h_t = int(heard[t])
            ar_f = None
            ar_obs = None
            r_off = np.nan
            lb_next = lb_next_base
            b_next = b_next_in
            if seen_door and r_trk.delta is not None:
                r_off = r_trk.delta
                tg = _tone_gate_vec_no_acc(t + 1, r_off)
                if use_ar_rumble:
                    obs = r_trk.ar_obs(rumble_x[t], rumble_x[t + 1])
                    if obs is not None:
                        ar_obs = obs
                        ar_f = emissions.ar1_rumble_factor(
                            obs[0], ar_u_dmu, obs[1], r_trk.ar_weight)[ar_inv]
                    if tg is not None:
                        lb_next = lb_next_base + tg
                        b_next = np.exp(lb_next - lb_next.max())
                else:
                    r_ll = r_trk.emit(rumble_x[t + 1])
                    if isinstance(r_ll, np.ndarray):
                        lb_next = lb_next_base + r_ll + (tg if tg is not None else 0.0)
                        b_next = np.exp(lb_next - lb_next.max())
                    elif tg is not None:
                        lb_next = lb_next_base + tg
                        b_next = np.exp(lb_next - lb_next.max())
            d_ar = Aq_csc.data if ar_f is None else Aq_csc.data * ar_f
            plain_buf.fill(0.0)
            _sparsetools.csr_matvec(N, N, Aq_csc.indptr, Aq_csc.indices, d_ar, al_t, plain_buf)
            n_t = (1 if h_t & REANCHOR_OPEN else 0) + (1 if h_t & REANCHOR_CLOSE else 0)
            if h_t:
                plain_buf[:] *= 1.0 - n_t * P_R
                mass = P_R * float(al_t.sum())
                if h_t & REANCHOR_OPEN:
                    plain_buf[open_chime_st] += mass
                if h_t & REANCHOR_CLOSE:
                    plain_buf[close_chime_st] += mass
            a_n = plain_buf * b_next
            c_n = float(a_n.sum())
            al_n = a_n / c_n
            # Track posterior mass in OPEN_CHIME / CLOSE_CHIME whose visit originated from a P_REANCHOR jump
            qo, qc = q_jump
            scale = 1.0 - n_t * P_R
            jmass = P_R * float(al_t[jump_states].sum()) if h_t else 0.0
            qo = (qo * float(d_ar[open_self_idx]) * scale + (jmass if h_t & REANCHOR_OPEN else 0.0)) * float(b_next[open_chime_st]) / c_n
            qc = (qc * float(d_ar[close_self_idx]) * scale + (jmass if h_t & REANCHOR_CLOSE else 0.0)) * float(b_next[close_chime_st]) / c_n
            if qo + qc > 0.5:
                if not left_first_door:
                    r_trk.forget(1.0)
                qo = qc = 0.0
            q_jump = (qo, qc)
            p_door = float(al_n[door_states].sum())
            if not seen_door and p_door > 0.8:
                seen_door = True
            elif seen_door and not left_first_door and p_door < 0.2:
                left_first_door = True
            if seen_door:
                r_trk.update(rumble_x[t + 1], al_n, door_only=door_only,
                             handled=bool(phone[t + 1] == phone_state.HANDLED))
            return al_n, c_n, seen_door, left_first_door, q_jump, lb_next, b_next, ar_obs, r_off

        a = prior * b[0]
        c[0] = a.sum()
        alpha[0] = a / c[0]
        seen_door = (not gate_chime) or (float(alpha[0, door_states].sum()) > 0.8)
        left_first_door = False
        q_jump = (0.0, 0.0)
        if seen_door:
            r_tracker.update(rumble_x[0], alpha[0], door_only=door_only,
                             handled=bool(phone[0] == phone_state.HANDLED))
        snaps = [None] * T if has_wheel else None
        if has_wheel:
            snaps[0] = (r_tracker.copy(), seen_door, left_first_door, q_jump)
        for t in range(T - 1):
            al_n, c_n, seen_door, left_first_door, q_jump, lb_n, b_n, ar_obs, r_off = _step_rumble(
                t, alpha[t], r_tracker, seen_door, left_first_door, q_jump, log_b_base[t + 1], b[t + 1])
            alpha[t + 1], c[t + 1] = al_n, c_n
            if np.isfinite(r_off):
                rumble_offset_live[t + 1] = r_off
            if ar_obs is not None:
                ar_y_live[t], ar_sd_live[t] = ar_obs
                if tone_full is not None:
                    log_b_live[t + 1], b[t + 1] = lb_n, b_n
            elif not use_ar_rumble:
                log_b_live[t + 1], b[t + 1] = lb_n, b_n
            if has_wheel:
                snaps[t + 1] = (r_tracker.copy(), seen_door, left_first_door, q_jump)
        msgs = hmm.Messages(None, alpha, c, float(np.log(c).sum() + log_b_live.max(axis=1).sum()), b=b)
        log_b_out = log_b_live
        ar_live_arg = (ar_dmu, ar_y_live, ar_sd_live, ar_w) if use_ar_rumble else None
        trans = _Trans(base, heard_smooth, ar=ar_live_arg)

        if has_wheel:
            def _init_start_rumble(al0):
                r0 = emissions.RumbleLive(q_rmb)
                sd0 = (not gate_chime) or (float(al0[door_states].sum()) > 0.8)
                if sd0:
                    r0.update(rumble_x[0], al0, door_only=door_only,
                              handled=bool(phone[0] == phone_state.HANDLED))
                return r0, sd0, False, (0.0, 0.0)

            def _init_snap_rumble(s_end):
                r_s, sd, lfd, qj = snaps[s_end]
                return r_s.copy(), sd, lfd, qj

            def _step_one_rumble(st, al_cur, state, lb_n, b_n):
                r_cur, sd, lfd, qj = state
                al_n, _, sd, lfd, qj, _, b_out, ar_obs, _ = _step_rumble(st, al_cur, r_cur, sd, lfd, qj, lb_n, b_n)
                return al_n, (r_cur, sd, lfd, qj), b_out, ar_obs

            pending_fn, alpha_now = _build_pending(
                alpha, _init_start_rumble, _init_snap_rumble, _step_one_rumble)
    elif has_wheel:
        N = states.N
        Aq_csc = base["Aq_csc"]
        open_chime_st = states.idx(OPEN_CHIME)
        close_chime_st = states.idx(CLOSE_CHIME)
        P_R = emissions.P_REANCHOR
        plain_buf = np.empty(N)

        def _step_plain(st, al_cur, state, lb_n, b_n):
            plain_buf.fill(0.0)
            _sparsetools.csr_matvec(N, N, Aq_csc.indptr, Aq_csc.indices, Aq_csc.data, al_cur, plain_buf)
            h_t = int(heard[st])
            if h_t:
                n_t = (1 if h_t & REANCHOR_OPEN else 0) + (1 if h_t & REANCHOR_CLOSE else 0)
                plain_buf[:] *= 1.0 - n_t * P_R
                mass = P_R * float(al_cur.sum())
                if h_t & REANCHOR_OPEN:
                    plain_buf[open_chime_st] += mass
                if h_t & REANCHOR_CLOSE:
                    plain_buf[close_chime_st] += mass
            a_n = plain_buf * b_n
            return a_n / a_n.sum(), None, b_n, None

        pending_fn, alpha_now = _build_pending(
            msgs.alpha, lambda _: None, lambda _: None, _step_plain)

    alpha = msgs.alpha
    res_no_acc = Result(
        v=v, v_sd=np.sqrt(np.maximum(gamma @ states.V**2 - v**2, 0)), v_filt=alpha @ states.V,
        mode_p=states.mode_probs(gamma), path_mode=states.MODE[path], path_v=states.V[path], path_regime=states.REGIME[path],
        phone=phone, loglik=loglik, gamma=gamma, alpha=alpha, alpha_now=alpha_now, along=None, live=None,
        yaw_cross=yaw_cross, yaw_cross_filt=yaw_cross_filt,
        msgs=msgs, log_b=log_b_out, trans=trans, tone_ll=parts.get("tone"), wheel_ll=parts.get("wheel"),
        rumble_offset=rumble_offset, rumble_offset_live=rumble_offset_live, _pending_fn=pending_fn,
    )
    if localise:
        from model import pf as pfmod
        res_no_acc.loc_online = pfmod.localise_online(
            res_no_acc, f, patterns, seed=pf_seed,
            p_skip_known=pfmod.PF_P_SKIP_KNOWN if pf_p_skip_known is None else pf_p_skip_known,
        )
    return res_no_acc


def _infer_with_accel(f, phone, T, parts, log_b_base, b_base, log_b_prompt, b_prompt, base,
                      has_wheel, gate_chime, heard, heard_smooth, prior,
                      q_rmb, use_rumble, use_ar_rumble, rumble_x, ar_dmu, ar_u_dmu, ar_inv, ar_w,
                      rumble_inputs, *, localise: bool = False, patterns=None,
                      pf_seed: int = 0, pf_p_skip_known: float | None = None) -> Result:
    dv_u = base["dv_u"]
    dv_rate = dv_u / states.DT
    Aq_csc, Aq_dv_at = base["Aq_csc"], base["Aq_dv_at"]
    Aq_indptr, Aq_indices, Aq_data = Aq_csc.indptr, Aq_csc.indices, Aq_csc.data
    re_to_u = base["re_to_u"]
    open_self_idx = base["open_self_idx"]
    close_self_idx = base["close_self_idx"]
    N, N_ST, N_V = states.N, states.N_STOPPED, states.N_V
    V = states.V
    V2 = V * V
    open_chime_st = states.idx(OPEN_CHIME)
    close_chime_st = states.idx(CLOSE_CHIME)
    d0, d1, d2 = emissions.DOOR_STATES
    jump_states = V > along.MAX_DV * states.DT
    _fast_i0 = int(np.searchsorted(states.V_MOVING, along.FAST_V))
    _fast_slices = tuple((N_ST + r * N_V + _fast_i0, N_ST + (r + 1) * N_V) for r in range(states.N_R))
    P_R = emissions.P_REANCHOR
    ar_bwd_inv = ar_inv[base["Aq_T_perm"]] if ar_inv is not None else None
    plain_buf = np.empty(N)
    d_buf = np.empty(len(Aq_data))
    t_buf = np.empty(len(Aq_data))
    d_base_buf = np.empty(len(Aq_data))

    ok = f["live_ok"][:T]
    acc = f["acc_live"][:T].astype(float)
    acc_mid_all = (acc[:-1] + acc[1:]) * 0.5 if T > 1 else np.empty((0, 3))
    lq = f["live_q"][:T].astype(float)
    dq = quat_mul(lq[1:], quat_conj(lq[:-1])) if T > 1 else np.empty((0, 4))
    turn = along.turned(lq)
    turning_1s = 10.0 ** f["gyro_rms"][:T].astype(float)
    turning = np.maximum(turning_1s, np.r_[turning_1s[1:], turning_1s[-1:]]) if T else turning_1s
    C3_a = _cov_array(f, "sway_cov_live", T)
    if gate_chime:
        open_ch_2s, close_ch_2s = along.chime_flags(f["open_chime"][:T], f["close_chime"][:T])
    else:
        open_ch_2s = close_ch_2s = np.zeros(T, bool)

    phone_list = phone.tolist()
    ok_list = ok.tolist()
    heard_list = heard.tolist()
    open_ch_list = open_ch_2s.tolist()
    close_ch_list = close_ch_2s.tolist()
    turning_list = turning.tolist()
    turn_list = turn.tolist()
    rumble_list = rumble_x.tolist() if rumble_x is not None else None

    log_b_live = log_b_base.copy()
    b = b_base.copy()
    r_trk = emissions.RumbleLive(q_rmb) if use_rumble else None
    rumble_offset_live = np.full(T, np.nan) if use_rumble else None
    rumble_post_delta = np.full(T, np.nan) if use_rumble else None
    rumble_post_var = np.full(T, np.nan) if use_rumble else None
    ar_y_live = np.full(max(T - 1, 0), np.nan) if use_ar_rumble else None
    ar_sd_live = np.full(max(T - 1, 0), float(q_rmb["ar_sd"])) if use_ar_rumble else None
    settled_ar_key: list[tuple[float, float] | None] = [None] * max(T - 1, 0)
    settled_ar_u: list[np.ndarray | None] = [None] * max(T - 1, 0)

    tone_full = states.over_regimes(parts["tone"]) if (use_rumble and "tone" in parts) else None

    def _tone_gate_vec(t_idx: int, r_off_val: float):
        if tone_full is None:
            return None
        w_t = emissions.tone_rumble_gate(rumble_list[t_idx], r_off_val)
        if w_t >= 1.0:
            return None
        v_adj = np.zeros(N)
        v_adj[N_ST:] = (w_t - 1.0) * tone_full[t_idx]
        return v_adj

    def _step_one(t: int, al_t: np.ndarray, cal: along.Live | None, r_cur, seen_door: bool,
                  left_first_door: bool, q_jump: tuple[float, float], lb_n_base: np.ndarray, b_n_in: np.ndarray,
                  ar_hint_key: tuple[float, float] | None = None,
                  ar_hint_u: np.ndarray | None = None,
                  pf_cb=None):
        h_t = int(heard_list[t])
        n_t = (1 if h_t & REANCHOR_OPEN else 0) + (1 if h_t & REANCHOR_CLOSE else 0)
        af_u = ar_obs = None
        r_off = math.nan
        lb_n, b_n = lb_n_base, b_n_in
        if r_cur is not None and seen_door and r_cur.delta is not None:
            r_off = r_cur.delta
            tg = _tone_gate_vec(t + 1, r_off)
            if use_ar_rumble:
                obs = r_cur.ar_obs(rumble_list[t], rumble_list[t + 1])
                if obs is not None:
                    ar_obs = obs
                    if ar_hint_u is not None and obs == ar_hint_key:
                        af_u = ar_hint_u
                    else:
                        af_u = emissions.ar1_rumble_factor(obs[0], ar_u_dmu, obs[1], r_cur.ar_weight)
                if tg is not None:
                    lb_n = lb_n_base + tg
                    b_n = np.exp(lb_n - lb_n.max())
            else:
                r_ll = r_cur.emit(rumble_list[t + 1])
                if isinstance(r_ll, np.ndarray):
                    lb_n = lb_n_base + r_ll + (tg if tg is not None else 0.0)
                    b_n = np.exp(lb_n - lb_n.max())
                elif tg is not None:
                    lb_n = lb_n_base + tg
                    b_n = np.exp(lb_n - lb_n.max())

        f_all = None
        locked = False
        yc = math.nan
        yc_num = math.nan
        v_t = float(al_t @ V)
        p_mov = float(al_t[N_ST:].sum())
        cur_is_stop = False
        turn_t = turning_list[t]
        if ok_list[t]:
            if cal is None:
                cal = along.Live(dv_rate, acc[t], emissions.ACCEL_OUTLIER)
            p_cur = phone_list[t]
            f_all, yc_num = cal.step(
                t, acc_mid_all[t], acc[t],
                C3_a[t], turn_t, turn_list[t],
                p_cur, phone_list[t - 1] if t > 0 else p_cur,
                dq[t - 1] if t > 0 else None, open_ch_list[t], close_ch_list[t],
                seen_door, v_t, p_mov, all_dv=bool(h_t),
            )
            locked = cal.locked
            cur_is_stop = cal.is_stop
            if locked and v_t > along.CROSS_MIN_V and math.isfinite(yc_num):
                yc = yc_num / v_t

        if af_u is None:
            d_base = Aq_data
        else:
            np.take(af_u, ar_inv, out=t_buf)
            np.multiply(Aq_data, t_buf, out=d_base_buf)
            d_base = d_base_buf

        al_no_acc = None
        if (cal is not None and (not cur_is_stop) and turn_t < along.CALM_TURNING
                and locked
                and sum(float(al_t[a:b].sum()) for a, b in _fast_slices) >= 0.9):
            plain_buf.fill(0.0)
            _sparsetools.csr_matvec(N, N, Aq_indptr, Aq_indices, d_base, al_t, plain_buf)
            if h_t:
                plain_buf[:] *= 1.0 - n_t * P_R
                mass = P_R * float(al_t.sum())
                if h_t & REANCHOR_OPEN:
                    plain_buf[open_chime_st] += mass
                if h_t & REANCHOR_CLOSE:
                    plain_buf[close_chime_st] += mass
            a_na = plain_buf * b_n
            s_na = float(a_na.sum())
            if s_na > 0.0:
                al_no_acc = a_na / s_na

        if f_all is None:
            d_full = d_base
        else:
            np.take(f_all, Aq_dv_at, out=t_buf)
            np.multiply(d_base, t_buf, out=d_buf)
            d_full = d_buf

        plain_buf.fill(0.0)
        _sparsetools.csr_matvec(N, N, Aq_indptr, Aq_indices, d_full, al_t, plain_buf)
        if h_t:
            plain_buf[:] *= 1.0 - n_t * P_R
            mass = P_R * (float(al_t @ f_all[re_to_u]) if f_all is not None else float(al_t.sum()))
            if h_t & REANCHOR_OPEN:
                plain_buf[open_chime_st] += mass
            if h_t & REANCHOR_CLOSE:
                plain_buf[close_chime_st] += mass

        a_n = plain_buf * b_n
        c_n = float(a_n.sum())
        al_n = a_n / c_n

        # Exact posterior mass in OPEN_CHIME / CLOSE_CHIME whose current visit originated from a
        # P_REANCHOR jump (handles multi-second re-anchors).
        qo, qc = q_jump
        scale = 1.0 - n_t * P_R
        if h_t:
            jmass = P_R * (float(al_t[jump_states] @ f_all[re_to_u][jump_states])
                           if f_all is not None else float(al_t[jump_states].sum()))
        else:
            jmass = 0.0
        qo = (qo * float(d_full[open_self_idx]) * scale + (jmass if h_t & REANCHOR_OPEN else 0.0)) * float(b_n[open_chime_st]) / c_n
        qc = (qc * float(d_full[close_self_idx]) * scale + (jmass if h_t & REANCHOR_CLOSE else 0.0)) * float(b_n[close_chime_st]) / c_n
        if qo + qc > 0.5:
            if cal is not None and cal.n_chime_stops <= 1:
                cal.reset_for_boarding()
            if r_cur is not None and not left_first_door:
                r_cur.forget(1.0)
            qo = qc = 0.0
        q_jump = (qo, qc)

        if al_no_acc is not None:
            cal.update_cruise(al_t, al_no_acc, b_n, turn_t, _FAST_MASK, V, N_ST, V2)

        if pf_cb is not None:
            al_n = pf_cb(al_n, v_t, locked, yc_num, cal)

        p_door = float(al_n[d0]) + float(al_n[d1]) + float(al_n[d2])
        if not seen_door and p_door > 0.8:
            seen_door = True
        elif seen_door and not left_first_door and p_door < 0.2:
            left_first_door = True
        if r_cur is not None and seen_door:
            r_cur.update(rumble_list[t + 1], al_n, handled=(phone_list[t + 1] == phone_state.HANDLED))
        return (al_n, c_n, cal, seen_door, left_first_door, q_jump,
                lb_n, b_n, f_all, locked, ar_obs, af_u, r_off, yc, cur_is_stop)

    # 1. Online causal forward pass
    cal: along.Live | None = None
    alpha = np.zeros((T, N))
    c = np.zeros(T)
    a0 = prior * b[0]
    c[0] = float(a0.sum())
    alpha[0] = a0 / c[0]
    seen_door = (not gate_chime) or ((float(alpha[0, d0]) + float(alpha[0, d1]) + float(alpha[0, d2])) > 0.8)
    left_first_door = False
    q_jump = (0.0, 0.0)
    if r_trk is not None and seen_door:
        r_trk.update(rumble_list[0], alpha[0], handled=(phone_list[0] == phone_state.HANDLED))
        if r_trk.delta is not None:
            rumble_post_delta[0] = r_trk.delta
            rumble_post_var[0] = r_trk._offset_var()

    D = len(dv_u)
    live = along.LiveTrace(np.ones((T, D)), np.zeros((T, 2)), np.zeros(T, bool),
                           np.zeros((T, 2)), np.full((T, 3), np.nan))
    yaw_cross_filt = np.full(T, np.nan)
    is_stop_live = np.zeros(T, bool)
    u_nem_live = np.full((T, 3), np.nan)
    # Per-step cached first-step state for wheel-lag pending tails: step k=0 starts from
    # settled alpha[s_end] and snaps[s_end], so its pre-emission transition (cal.step +
    # csr_matvec) is identical to the settled pass and only the b_prompt emission differs.
    k0_cache = [None] * max(T - 1, 0) if (has_wheel and not localise) else None
    has_wheel_at = (phone != phone_state.HANDLED).tolist() if (has_wheel and not localise) else None
    loc_online = None
    alpha_now = None
    pending_fn_out = None

    if localise:
        from model import pf as pfmod, stations as stmod

        pf_skip = pfmod.PF_P_SKIP_KNOWN if pf_p_skip_known is None else pf_p_skip_known
        pf_filt = pfmod.OnlinePF(f, phone, T, patterns, seed=pf_seed, p_skip_known=pf_skip)
        has_wheel_eff = has_wheel and bool(parts["wheel"].any())
        W_LAG = WHEEL_LAG if has_wheel_eff else 0

        now_p = np.zeros((T, pf_filt.n_st, 2), dtype=np.float64)
        pattern_p = np.zeros((T, pf_filt.M), dtype=np.float64)
        s_mean_pf = np.full(T, np.nan, dtype=np.float64)
        s_sd_pf = np.full(T, np.nan, dtype=np.float64)
        delta_mean_pf = np.full(T, np.nan, dtype=np.float64)
        delta_sd_pf = np.full(T, np.nan, dtype=np.float64)
        alpha_now = np.empty_like(alpha) if W_LAG > 0 else None
        t_stops_pf: list[int] = []
        ar_step_cache: dict[int, tuple[tuple[float, float], np.ndarray]] = {}
        last_reproj_pf: list = [None]

        t_chime0 = stmod.start(f)
        t_start_pf: int | None = None
        p_door0 = float(alpha[0, d0]) + float(alpha[0, d1]) + float(alpha[0, d2])
        in_door_cycle = p_door0 > 0.5
        stand_s_cnt = 0
        had_door_this_stand = in_door_cycle
        stop_ckpt: tuple[int, tuple] | None = None
        pending_rewind: tuple[int, int] | None = None

        def _cal_u3(cal_obj: along.Live | None, is_locked: bool):
            if cal_obj is not None and cal_obj._has_lu and is_locked:
                return np.array([cal_obj._lu3x, cal_obj._lu3y, cal_obj._lu3z], dtype=np.float64)
            return None

        def _causal_smooth_leg_pf(
            t_chk: int, s_set: int, t_rw: int,
            tail_al, tail_b, tail_ar_u, tail_f_all, tail_u3, tail_unem, tail_stp, r_tail,
        ):
            L_all = t_rw + 1
            n_set = s_set + 1
            u3_c = np.full((t_rw, 3), np.nan, dtype=np.float64)
            unem_c = np.full((t_rw, 3), np.nan, dtype=np.float64)
            stp_p = np.zeros(L_all, dtype=bool)
            if s_set > 0:
                u3_c[:s_set] = live.u_frame[:s_set]
                unem_c[:s_set] = u_nem_live[:s_set]
                stp_p[:s_set] = is_stop_live[:s_set]
            if tail_u3 is not None and s_set < t_rw:
                u3_c[s_set:t_rw] = tail_u3
                unem_c[s_set:t_rw] = tail_unem
                stp_p[s_set:t_rw] = tail_stp
            if t_rw > 0 and stp_p[t_rw - 1]:
                stp_p[t_rw] = True

            valid_signed = np.isfinite(u3_c[:, 0])
            has_signed = bool(valid_signed.any())
            do_reproj = t_rw >= _REPROJ_MIN_T and (has_signed or bool(np.isfinite(unem_c[:, 0]).any()))
            u3_signed = None
            lat_a_p = None

            r_off_rw = float(r_tail.delta) if (r_tail is not None and r_tail.delta is not None) else None
            r_var_rw = float(r_tail._offset_var()) if r_off_rw is not None else 0.0
            if r_off_rw is not None:
                lb_rw = np.empty((L_all, N), dtype=np.float64)
                if n_set > 0:
                    lb_rw[:n_set] = log_b_base[:n_set]
                if n_set < L_all:
                    lb_rw[n_set:] = log_b_prompt[n_set:L_all]
                rx_rw = rumble_x[:L_all]
                if tone_full is not None:
                    w_g = emissions.tone_rumble_gate(rx_rw, r_off_rw)
                    if (w_g < 1.0).any():
                        lb_rw[:, N_ST:] += (w_g - 1.0)[:, None] * tone_full[:L_all]
                if use_ar_rumble:
                    sd_rw = math.sqrt(r_tail._sd2 + r_var_rw)
                    lb_rw[:1] += emissions.rumble_ll(q_rmb, rx_rw[:1], r_off_rw, sd=sd_rw)
                    ar_sd_rw = math.sqrt(r_tail._ar_sd2 + r_tail._one_minus_phi2 * r_var_rw)
                    ar_y_rw = (rx_rw[1:] - r_off_rw) - r_tail.ar_phi * (rx_rw[:-1] - r_off_rw)
                    ar_u_rw: list[np.ndarray | None] = [
                        emissions.ar1_rumble_factor(float(ar_y_rw[st]), ar_u_dmu, ar_sd_rw, ar_w)
                        if math.isfinite(float(ar_y_rw[st])) else None
                        for st in range(t_rw)
                    ]
                else:
                    sd_rw = math.sqrt(r_tail._sd2 + r_var_rw)
                    lb_rw += emissions.rumble_ll(q_rmb, rx_rw, r_off_rw, sd=sd_rw)
                    ar_u_rw = [None] * t_rw
                b_rw = np.exp(lb_rw - lb_rw.max(axis=1, keepdims=True))
            else:
                b_rw = np.empty((L_all, N), dtype=np.float64)
                b_rw[:n_set] = b[:n_set]
                if tail_b is not None and n_set < L_all:
                    b_rw[n_set:] = tail_b
                ar_u_rw = list(settled_ar_u[:s_set])
                if tail_ar_u is not None and s_set < t_rw:
                    ar_u_rw.extend(tail_ar_u)

            al_all = np.empty((L_all, N), dtype=np.float64)
            al_all[:n_set] = alpha[:n_set]
            if tail_al is not None and n_set < L_all:
                al_all[n_set:] = tail_al

            if do_reproj:
                if not has_signed:
                    vu = np.isfinite(unem_c[:, 0])
                    u3_c[vu] = unem_c[vu]
                u3_fill = along.fill_heading_3d(u3_c, phone[:t_rw], dq[:max(t_rw - 1, 0)])
                v_p = al_all @ V
                sd_p = np.sqrt(np.maximum(al_all @ V2 - v_p * v_p, 0.0))
                pmov_p = al_all[:, _MOV_MASK].sum(axis=1)
                pstop_p = al_all[:, :N_ST].sum(axis=1)
                ok_p = ok[:L_all]
                still_p = (along.still_hold_mask(
                    stp_p, pstop_p, v_p, sd_p, C3_a[:L_all], phone[:L_all], turning_1s[:L_all], ok=ok_p,
                ) if "sway_cov_live" in f else None)
                a_sm_p, sd_sm_p, u3_signed, lat_a_p = along.smooth_along(
                    acc[:L_all], turning_1s[:L_all], turning[:t_rw], turn[:t_rw], stp_p, u3_fill,
                    v_p, sd_p, pmov_p, ok=ok_p, still_hold=still_p,
                    sign_threshold=0.0 if not has_signed else -2.0,
                )
                fac_p = emissions.accel_factor(a_sm_p[:, None], sd_sm_p[:, None], dv_u[None, :])
                ok_step = ok_p[:-1] & ok_p[1:]
                if not ok_step.all():
                    fac_p[~ok_step] = 1.0

                r_key = (r_off_rw, r_var_rw)
                start_st = 0
                prev = last_reproj_pf[0]
                al_out = np.empty((L_all, N), dtype=np.float64)
                if prev is not None and t_rw > prev[0] and prev[5] == r_key:
                    prev_t, prev_s_set, prev_fac, prev_ok, prev_al, _ = prev
                    m_chk = min(prev_s_set, s_set, prev_t, t_rw)
                    if m_chk > 0:
                        same = (ok_step[:m_chk] == prev_ok[:m_chk]) & (
                            np.max(np.abs(fac_p[:m_chk] - prev_fac[:m_chk])
                                   / np.maximum(np.abs(prev_fac[:m_chk]), 1.0), axis=1) <= 1e-6
                        )
                        diff = np.flatnonzero(~same)
                        start_st = int(diff[0]) if len(diff) else m_chk
                        if start_st > 0:
                            al_out[:start_st + 1] = prev_al[:start_st + 1]

                if start_st == 0:
                    a0_r = prior * b_rw[0]
                    al_out[0] = a0_r / float(a0_r.sum())
                buf = np.empty(N)
                hs_list = heard_smooth[:t_rw].tolist()
                ok_step_list = ok_step.tolist()
                for st in range(start_st, t_rw):
                    af_u_s = ar_u_rw[st]
                    if af_u_s is None:
                        d_st = Aq_data
                    else:
                        np.take(af_u_s, ar_inv, out=t_buf)
                        np.multiply(Aq_data, t_buf, out=d_base_buf)
                        d_st = d_base_buf
                    if ok_step_list[st]:
                        np.take(fac_p[st], Aq_dv_at, out=t_buf)
                        np.multiply(d_st, t_buf, out=d_buf)
                        d_st = d_buf
                    buf.fill(0.0)
                    _sparsetools.csr_matvec(N, N, Aq_indptr, Aq_indices, d_st, al_out[st], buf)
                    h_s = int(hs_list[st])
                    if h_s:
                        n_s = (1 if h_s & REANCHOR_OPEN else 0) + (1 if h_s & REANCHOR_CLOSE else 0)
                        buf *= 1.0 - n_s * P_R
                        mass = P_R * (float(al_out[st] @ fac_p[st][re_to_u]) if ok_step_list[st] else float(al_out[st].sum()))
                        if h_s & REANCHOR_OPEN:
                            buf[open_chime_st] += mass
                        if h_s & REANCHOR_CLOSE:
                            buf[close_chime_st] += mass
                    an = buf * b_rw[st + 1]
                    al_out[st + 1] = an / float(an.sum())

                last_reproj_pf[0] = (t_rw, s_set, fac_p, ok_step, al_out, r_key)
                f_use = lambda st: fac_p[st] if ok_step_list[st] else None
            else:
                al_out = al_all
                f_all_comb = [live.factor[st] if ok_list[st] else None for st in range(s_set)]
                if tail_f_all is not None and s_set < t_rw:
                    f_all_comb.extend(tail_f_all)
                f_use = lambda st: f_all_comb[st]

            L_leg = t_rw - t_chk + 1
            gamma_leg = np.empty((L_leg, N), dtype=np.float64)
            beta = np.ones(N, dtype=np.float64)
            gamma_leg[-1] = al_out[t_rw]
            hs_leg = heard_smooth[:t_rw].tolist()
            for st in range(t_rw - 1, t_chk - 1, -1):
                y = b_rw[st + 1] * beta
                beta = _bwd_one_fast(base, int(hs_leg[st]), f_use(st), ar_u_rw[st], ar_bwd_inv, y, d_buf, t_buf)
                bm = float(beta.max())
                if bm > 0.0:
                    beta /= bm
                g = al_out[st] * beta
                gs = float(g.sum())
                gamma_leg[st - t_chk] = g / gs if gs > 0.0 else al_out[st]
            return gamma_leg, u3_signed, lat_a_p

        def _roll_prompt_pf(s_from: int, t_to: int, need_meta: bool = False):
            rng_saved = pf_filt.rng.bit_generator.state
            pf_saved = pf_filt.snapshot()
            in_dc_p = in_door_cycle
            stand_p = stand_s_cnt
            had_door_p = had_door_this_stand

            if s_from < 0:
                a0p = prior * b_prompt[0]
                al_p = a0p / float(a0p.sum())
                cal_p = None
                r_p = emissions.RumbleLive(q_rmb) if use_rumble else None
                p_d0 = float(al_p[d0]) + float(al_p[d1]) + float(al_p[d2])
                sd_p = (not gate_chime) or (p_d0 > 0.8)
                lfd_p = False
                qj_p = (0.0, 0.0)
                if r_p is not None and sd_p:
                    r_p.update(rumble_list[0], al_p, handled=(phone_list[0] == phone_state.HANDLED))
                pf_filt.active = False
                in_dc_p = p_d0 > 0.5
                stand_p = 0
                had_door_p = in_dc_p
                if t_chime0 is not None and t_chime0 == 0 and p_d0 > 0.5:
                    pf_filt.init_particles()
                st_begin = 0
            else:
                al_p = alpha[s_from]
                cal_p = None if cal is None else cal.copy()
                r_p = None if r_trk is None else r_trk.copy()
                sd_p = seen_door
                lfd_p = left_first_door
                qj_p = q_jump
                st_begin = s_from

            n_steps = t_to - st_begin
            tail_al = np.empty((n_steps, N), dtype=np.float64) if need_meta else None
            tail_b = np.empty((n_steps, N), dtype=np.float64) if need_meta else None
            tail_ar_u: list[np.ndarray | None] | None = [None] * n_steps if need_meta else None
            tail_f_all: list[np.ndarray | None] | None = [None] * n_steps if need_meta else None
            tail_u3 = np.full((n_steps, 3), np.nan, dtype=np.float64) if need_meta else None
            tail_unem = np.full((n_steps, 3), np.nan, dtype=np.float64) if need_meta else None
            tail_stp = np.zeros(n_steps, dtype=bool) if need_meta else None

            for k, st in enumerate(range(st_begin, t_to)):
                def _cb_prompt(al_pre_p, v_in_p, locked_p, yc_num_p, cal_obj):
                    nonlocal in_dc_p, stand_p, had_door_p
                    if not pf_filt.active:
                        return al_pre_p
                    p_ch = float(al_pre_p[open_chime_st]) + float(al_pre_p[close_chime_st])
                    door_ris = (not in_dc_p) and (p_ch > 0.5)
                    if p_ch > 0.5:
                        in_dc_p = True
                        had_door_p = True
                    elif (float(al_pre_p[d0]) + float(al_pre_p[d1]) + float(al_pre_p[d2])) < 0.2:
                        in_dc_p = False
                    if float(al_pre_p[N_ST:].sum()) < 0.5:
                        stand_p += 1
                    else:
                        stand_p = 0
                        had_door_p = False
                    do_sil = (stand_p == pfmod.SILENT_STOP_MIN_S) and (not had_door_p)
                    al_post_p, _ = pf_filt.step(
                        st, v_in_p, al_pre_p,
                        yc_num_p if locked_p else math.nan,
                        _cal_u3(cal_obj, locked_p),
                        do_door_snap=door_ris,
                        do_silent_snap=do_sil,
                        do_yaw_fb=pf_filt.yaw_feedback,
                        do_resample=False,
                    )
                    return al_post_p

                hint = ar_step_cache.get(st)
                hk, hu = hint if hint is not None else (None, None)
                (al_p, _, cal_p, sd_p, lfd_p, qj_p, _, b_n_p, f_all_p, _, ar_obs_p, af_u_p,
                 _, _, cur_stp_p) = _step_one(
                    st, al_p, cal_p, r_p, sd_p, lfd_p, qj_p,
                    log_b_prompt[st + 1], b_prompt[st + 1],
                    ar_hint_key=hk, ar_hint_u=hu, pf_cb=_cb_prompt,
                )
                if ar_obs_p is not None and af_u_p is not None:
                    ar_step_cache[st] = (ar_obs_p, af_u_p)
                p_dp_post = float(al_p[d0]) + float(al_p[d1]) + float(al_p[d2])
                if (not pf_filt.active) and (t_chime0 is not None) and (st + 1 >= t_chime0) and (p_dp_post > 0.5):
                    in_dc_p = True
                    had_door_p = True
                    pf_filt.init_particles()
                if need_meta:
                    tail_al[k] = al_p
                    tail_b[k] = b_n_p
                    tail_ar_u[k] = af_u_p
                    tail_f_all[k] = f_all_p
                    if cal_p is not None:
                        if cal_p._has_lu:
                            tail_u3[k, 0], tail_u3[k, 1], tail_u3[k, 2] = cal_p._lu3x, cal_p._lu3y, cal_p._lu3z
                        if cal_p._has_un:
                            u0, u1 = cal_p._un0, cal_p._un1
                            tail_unem[k, 0] = u0 * cal_p._e1x + u1 * cal_p._e2x
                            tail_unem[k, 1] = u0 * cal_p._e1y + u1 * cal_p._e2y
                            tail_unem[k, 2] = u0 * cal_p._e1z + u1 * cal_p._e2z
                    tail_stp[k] = cur_stp_p

            if not need_meta:
                alpha_now[t_to] = al_p
                pf_filt.record_frame(t_to, now_p, pattern_p, s_mean_pf, s_sd_pf, delta_mean_pf, delta_sd_pf)
            r_out = r_p if (r_p is not None and sd_p) else None

            pf_filt.restore(pf_saved)
            pf_filt.rng.bit_generator.state = rng_saved
            return tail_al, tail_b, tail_ar_u, tail_f_all, tail_u3, tail_unem, tail_stp, r_out

        if t_chime0 is not None and t_chime0 == 0 and p_door0 > 0.5:
            t_start_pf = 0
            pf_filt.init_particles()
            stop_ckpt = (0, pf_filt.snapshot())
            t_stops_pf.append(0)
        if W_LAG == 0:
            pf_filt.record_frame(0, now_p, pattern_p, s_mean_pf, s_sd_pf, delta_mean_pf, delta_sd_pf)
        else:
            _roll_prompt_pf(-1, 0, need_meta=False)

        for t_wall in range(1, T):
            if t_wall < W_LAG:
                _roll_prompt_pf(-1, t_wall, need_meta=False)
                continue

            s_now = t_wall - W_LAG
            if s_now >= 1:
                st = s_now - 1
                ar_step_cache.pop(st - 1, None)

                def _cb_settled(al_pre, v_st, locked_s, yc_num_s, cal_obj):
                    nonlocal in_door_cycle, stand_s_cnt, had_door_this_stand, stop_ckpt, pending_rewind
                    if not pf_filt.active:
                        return al_pre
                    p_ch = float(al_pre[open_chime_st]) + float(al_pre[close_chime_st])
                    door_rising = (not in_door_cycle) and (p_ch > 0.5)
                    if p_ch > 0.5:
                        in_door_cycle = True
                        had_door_this_stand = True
                    elif (float(al_pre[d0]) + float(al_pre[d1]) + float(al_pre[d2])) < 0.2:
                        in_door_cycle = False
                    if float(al_pre[N_ST:].sum()) < 0.5:
                        stand_s_cnt += 1
                    else:
                        stand_s_cnt = 0
                        had_door_this_stand = False
                    do_silent = (stand_s_cnt == pfmod.SILENT_STOP_MIN_S) and (not had_door_this_stand)
                    had_moved_door = door_rising and pf_filt.has_moved_min_leg()
                    if (door_rising or do_silent) and pf_filt.has_moved_min_leg():
                        t_stops_pf.append(s_now)

                    al_post, did_reseed = pf_filt.step(
                        st, v_st, al_pre,
                        yc_num_s if locked_s else math.nan,
                        _cal_u3(cal_obj, locked_s),
                        do_door_snap=door_rising,
                        do_silent_snap=do_silent,
                        do_yaw_fb=pf_filt.yaw_feedback,
                    )
                    if did_reseed:
                        stop_ckpt = (s_now, pf_filt.snapshot())
                        pending_rewind = None
                    elif had_moved_door:
                        pending_rewind = (s_now, min(max(s_now + pfmod.REWIND_DELAY_S, t_wall), T - 1))
                    return al_post

                hint = ar_step_cache.get(st)
                hk, hu = hint if hint is not None else (None, None)
                (al_n, c_n, cal, seen_door, left_first_door, q_jump, lb_n, b_n, f_all, locked, ar_obs, af_u,
                 r_off, yc, cur_stp) = _step_one(
                    st, alpha[st], cal, r_trk, seen_door, left_first_door, q_jump,
                    log_b_base[s_now], b[s_now], ar_hint_key=hk, ar_hint_u=hu, pf_cb=_cb_settled,
                )
                alpha[s_now], c[s_now] = al_n, c_n
                is_stop_live[st] = cur_stp
                if use_rumble:
                    if math.isfinite(r_off):
                        rumble_offset_live[s_now] = r_off
                    if r_trk is not None and r_trk.delta is not None:
                        rumble_post_delta[s_now] = r_trk.delta
                        rumble_post_var[s_now] = r_trk._offset_var()
                    if ar_obs is not None:
                        ar_y_live[st], ar_sd_live[st] = ar_obs
                        settled_ar_key[st] = ar_obs
                        settled_ar_u[st] = af_u
                        if tone_full is not None:
                            log_b_live[s_now], b[s_now] = lb_n, b_n
                    elif not use_ar_rumble:
                        log_b_live[s_now], b[s_now] = lb_n, b_n
                if cal is not None:
                    if cal._has_lu:
                        live.u[st, 0], live.u[st, 1] = cal._lu0, cal._lu1
                        live.u_frame[st, 0], live.u_frame[st, 1], live.u_frame[st, 2] = cal._lu3x, cal._lu3y, cal._lu3z
                    else:
                        live.u[st, 0], live.u[st, 1] = 1.0, 0.0
                    live.y[st, 0], live.y[st, 1] = cal._y0, cal._y1
                    if cal._has_un:
                        u0, u1 = cal._un0, cal._un1
                        u_nem_live[st, 0] = u0 * cal._e1x + u1 * cal._e2x
                        u_nem_live[st, 1] = u0 * cal._e1y + u1 * cal._e2y
                        u_nem_live[st, 2] = u0 * cal._e1z + u1 * cal._e2z
                if f_all is not None:
                    live.factor[st] = f_all
                if locked:
                    live.known[st] = True
                    yaw_cross_filt[st] = yc

                p_door_s = float(al_n[d0]) + float(al_n[d1]) + float(al_n[d2])
                if (not pf_filt.active) and (t_chime0 is not None) and (s_now >= t_chime0) and (p_door_s > 0.5):
                    t_start_pf = s_now
                    in_door_cycle = True
                    had_door_this_stand = True
                    pf_filt.init_particles()
                    stop_ckpt = (s_now, pf_filt.snapshot())
                    t_stops_pf.append(s_now)

            if pf_filt.active and pending_rewind is not None and t_wall == pending_rewind[1]:
                t_door_rw, t_rw = pending_rewind
                pending_rewind = None
                if stop_ckpt is not None and s_now > stop_ckpt[0]:
                    t_chk, snap_chk = stop_ckpt
                    if W_LAG > 0:
                        (tail_al, tail_b, tail_ar_u, tail_f_all,
                         tail_u3, tail_unem, tail_stp, r_tail) = _roll_prompt_pf(s_now, t_rw, need_meta=True)
                    else:
                        tail_al = tail_b = tail_ar_u = tail_f_all = tail_u3 = tail_unem = tail_stp = None
                        r_tail = r_trk if (r_trk is not None and seen_door) else None
                    gamma_leg, u3_sm, lat_a_sm = _causal_smooth_leg_pf(
                        t_chk, s_now, t_rw, tail_al, tail_b, tail_ar_u, tail_f_all,
                        tail_u3, tail_unem, tail_stp, r_tail,
                    )
                    pf_filt.restore(snap_chk)
                    v_sm_prev = float(gamma_leg[0] @ V)
                    r_stand = 0
                    r_had_door = True
                    for tau in range(t_chk, s_now):
                        g_next = gamma_leg[tau - t_chk + 1]
                        p_mov_s = float(g_next[N_ST:].sum())
                        p_door_g = float(g_next[d0]) + float(g_next[d1]) + float(g_next[d2])
                        if p_mov_s < 0.5:
                            r_stand += 1
                        else:
                            r_stand = 0
                            r_had_door = False
                        if p_door_g > 0.5:
                            r_had_door = True
                        do_sil_r = (r_stand == pfmod.SILENT_STOP_MIN_S) and (not r_had_door) and (tau + 1 < t_door_rw - 5)
                        yc_r = float(lat_a_sm[tau]) if (lat_a_sm is not None and tau < len(lat_a_sm) and ok_list[tau]) else math.nan
                        u3_r = u3_sm[tau] if (u3_sm is not None and tau < len(u3_sm)) else None
                        _, reseeded_r = pf_filt.step(
                            tau, v_sm_prev, g_next, yc_r, u3_r,
                            do_door_snap=(tau + 1 == t_door_rw),
                            do_silent_snap=do_sil_r,
                            do_yaw_fb=False,
                        )
                        v_sm_prev = float(g_next @ V)
                        if reseeded_r:
                            break
                    stop_ckpt = (s_now, pf_filt.snapshot())

            if W_LAG == 0:
                pf_filt.record_frame(t_wall, now_p, pattern_p, s_mean_pf, s_sd_pf, delta_mean_pf, delta_sd_pf)
            else:
                _roll_prompt_pf(s_now, t_wall, need_meta=False)

        # Finish settling the last W_LAG frames [T - W_LAG .. T - 1] for offline Layer 1 smoother
        if W_LAG > 0:
            for s_now in range(max(1, T - W_LAG), T):
                st = s_now - 1
                hint = ar_step_cache.get(st)
                hk, hu = hint if hint is not None else (None, None)
                (al_n, c_n, cal, seen_door, left_first_door, q_jump, lb_n, b_n, f_all, locked, ar_obs, af_u,
                 r_off, yc, cur_stp) = _step_one(
                    st, alpha[st], cal, r_trk, seen_door, left_first_door, q_jump,
                    log_b_base[s_now], b[s_now], ar_hint_key=hk, ar_hint_u=hu,
                )
                alpha[s_now], c[s_now] = al_n, c_n
                is_stop_live[st] = cur_stp
                if use_rumble:
                    if math.isfinite(r_off):
                        rumble_offset_live[s_now] = r_off
                    if r_trk is not None and r_trk.delta is not None:
                        rumble_post_delta[s_now] = r_trk.delta
                        rumble_post_var[s_now] = r_trk._offset_var()
                    if ar_obs is not None:
                        ar_y_live[st], ar_sd_live[st] = ar_obs
                        settled_ar_key[st] = ar_obs
                        settled_ar_u[st] = af_u
                        if tone_full is not None:
                            log_b_live[s_now], b[s_now] = lb_n, b_n
                    elif not use_ar_rumble:
                        log_b_live[s_now], b[s_now] = lb_n, b_n
                if cal is not None:
                    if cal._has_lu:
                        live.u[st, 0], live.u[st, 1] = cal._lu0, cal._lu1
                        live.u_frame[st, 0], live.u_frame[st, 1], live.u_frame[st, 2] = cal._lu3x, cal._lu3y, cal._lu3z
                    else:
                        live.u[st, 0], live.u[st, 1] = 1.0, 0.0
                    live.y[st, 0], live.y[st, 1] = cal._y0, cal._y1
                    if cal._has_un:
                        u0, u1 = cal._un0, cal._un1
                        u_nem_live[st, 0] = u0 * cal._e1x + u1 * cal._e2x
                        u_nem_live[st, 1] = u0 * cal._e1y + u1 * cal._e2y
                        u_nem_live[st, 2] = u0 * cal._e1z + u1 * cal._e2z
                if f_all is not None:
                    live.factor[st] = f_all
                if locked:
                    live.known[st] = True
                    yaw_cross_filt[st] = yc

        ts_pf_arr = np.array(t_stops_pf, dtype=int)
        dist_pf = np.r_[0.0, np.cumsum(((alpha_now if alpha_now is not None else alpha) @ V) * states.DT)]
        lm_pf_arr = np.diff(dist_pf[ts_pf_arr]) if len(ts_pf_arr) > 1 else np.empty(0, dtype=np.float64)
        loc_online = pfmod.OnlineLocalisation(
            now_p=now_p, pattern_p=pattern_p, t_stop=ts_pf_arr, leg_m=lm_pf_arr,
            s_mean=s_mean_pf, s_sd=s_sd_pf, delta_mean=delta_mean_pf, delta_sd=delta_sd_pf,
            patterns=pf_filt.pats, t_start=t_start_pf,
        )
        msgs_live = hmm.Messages(None, alpha, c, float(np.log(c).sum() + log_b_live.max(axis=1).sum()), b=b)
        ar_live_arg = (ar_dmu, ar_y_live, ar_sd_live, ar_w) if use_ar_rumble else None
        trans_live = _Trans(base, heard_smooth, live.factor, ar=ar_live_arg)
    else:
        for t in range(T - 1):
            # Capture pre-step rumble & jump state for k0_cache before _step_one mutates r_trk
            if k0_cache is not None:
                r_before = None if r_trk is None else r_trk.copy()
                sd_before, lfd_before, qj_before = seen_door, left_first_door, q_jump
                # Run pre-emission transition once and share it with k=0 of _run_pending_std(t + WHEEL_LAG)
                h_t = int(heard_list[t])
                n_t = (1 if h_t & REANCHOR_OPEN else 0) + (1 if h_t & REANCHOR_CLOSE else 0)
                af_u = ar_obs = None
                r_off = math.nan
                lb_n_base, b_n_in = log_b_base[t + 1], b[t + 1]
                lb_n, b_n = lb_n_base, b_n_in
                r_emit_ll = None
                if r_trk is not None and seen_door and r_trk.delta is not None:
                    r_off = r_trk.delta
                    tg = _tone_gate_vec(t + 1, r_off)
                    if use_ar_rumble:
                        obs = r_trk.ar_obs(rumble_list[t], rumble_list[t + 1])
                        if obs is not None:
                            ar_obs = obs
                            af_u = emissions.ar1_rumble_factor(obs[0], ar_u_dmu, obs[1], r_trk.ar_weight)
                        if tg is not None:
                            r_emit_ll = tg
                            lb_n = lb_n_base + tg
                            b_n = np.exp(lb_n - lb_n.max())
                    else:
                        r_ll = r_trk.emit(rumble_list[t + 1])
                        if isinstance(r_ll, np.ndarray):
                            r_emit_ll = r_ll + (tg if tg is not None else 0.0)
                            lb_n = lb_n_base + r_emit_ll
                            b_n = np.exp(lb_n - lb_n.max())
                        elif tg is not None:
                            r_emit_ll = tg
                            lb_n = lb_n_base + tg
                            b_n = np.exp(lb_n - lb_n.max())
                al_t = alpha[t]
                f_all = None
                locked = False
                yc = math.nan
                v_t = float(al_t @ V)
                p_mov = float(al_t[N_ST:].sum())
                cur_stp = False
                turn_t = turning_list[t]
                if ok_list[t]:
                    if cal is None:
                        cal = along.Live(dv_rate, acc[t], emissions.ACCEL_OUTLIER)
                    p_cur = phone_list[t]
                    f_all, yc_num = cal.step(
                        t, acc_mid_all[t], acc[t],
                        C3_a[t], turn_t, turn_list[t],
                        p_cur, phone_list[t - 1] if t > 0 else p_cur,
                        dq[t - 1] if t > 0 else None, open_ch_list[t], close_ch_list[t],
                        seen_door, v_t, p_mov, all_dv=bool(h_t),
                    )
                    locked = cal.locked
                    cur_stp = cal.is_stop
                    if locked and v_t > along.CROSS_MIN_V and math.isfinite(yc_num):
                        yc = yc_num / v_t
                cal_mid = None if cal is None else cal.copy()
                if af_u is None:
                    d_base = Aq_data
                else:
                    np.take(af_u, ar_inv, out=t_buf)
                    np.multiply(Aq_data, t_buf, out=d_base_buf)
                    d_base = d_base_buf
                pred_na = None
                al_no_acc = None
                if (cal is not None and (not cur_stp) and turn_t < along.CALM_TURNING
                        and locked
                        and sum(float(al_t[a:b].sum()) for a, b in _fast_slices) >= 0.9):
                    plain_buf.fill(0.0)
                    _sparsetools.csr_matvec(N, N, Aq_indptr, Aq_indices, d_base, al_t, plain_buf)
                    if h_t:
                        plain_buf[:] *= 1.0 - n_t * P_R
                        mass = P_R * float(al_t.sum())
                        if h_t & REANCHOR_OPEN:
                            plain_buf[open_chime_st] += mass
                        if h_t & REANCHOR_CLOSE:
                            plain_buf[close_chime_st] += mass
                    pred_na = plain_buf.copy()
                    a_na = pred_na * b_n
                    s_na = float(a_na.sum())
                    if s_na > 0.0:
                        al_no_acc = a_na / s_na
                if f_all is None:
                    d_full = d_base
                else:
                    np.take(f_all, Aq_dv_at, out=t_buf)
                    np.multiply(d_base, t_buf, out=d_buf)
                    d_full = d_buf
                plain_buf.fill(0.0)
                _sparsetools.csr_matvec(N, N, Aq_indptr, Aq_indices, d_full, al_t, plain_buf)
                if h_t:
                    plain_buf[:] *= 1.0 - n_t * P_R
                    mass = P_R * (float(al_t @ f_all[re_to_u]) if f_all is not None else float(al_t.sum()))
                    if h_t & REANCHOR_OPEN:
                        plain_buf[open_chime_st] += mass
                    if h_t & REANCHOR_CLOSE:
                        plain_buf[close_chime_st] += mass
                pred_full = plain_buf.copy()
                scale = 1.0 - n_t * P_R
                d_open_self = float(d_full[open_self_idx]) * scale
                d_close_self = float(d_full[close_self_idx]) * scale
                if h_t:
                    jmass = P_R * (float(al_t[jump_states] @ f_all[re_to_u][jump_states])
                                   if f_all is not None else float(al_t[jump_states].sum()))
                    qo_new = jmass if h_t & REANCHOR_OPEN else 0.0
                    qc_new = jmass if h_t & REANCHOR_CLOSE else 0.0
                else:
                    qo_new = qc_new = 0.0
                k0_cache[t] = (pred_full, pred_na, cal_mid, r_before, sd_before, lfd_before, qj_before,
                               d_open_self, d_close_self, qo_new, qc_new, f_all, af_u, r_emit_ll, yc, cur_stp)

                a_n = pred_full * b_n
                c_n = float(a_n.sum())
                al_n = a_n / c_n
                qo_b, qc_b = qj_before
                qo = (qo_b * d_open_self + qo_new) * float(b_n[open_chime_st]) / c_n
                qc = (qc_b * d_close_self + qc_new) * float(b_n[close_chime_st]) / c_n
                if qo + qc > 0.5:
                    if cal is not None and cal.n_chime_stops <= 1:
                        cal.reset_for_boarding()
                    if r_trk is not None and not left_first_door:
                        r_trk.forget(1.0)
                    qo = qc = 0.0
                q_jump = (qo, qc)
                if al_no_acc is not None:
                    cal.update_cruise(al_t, al_no_acc, b_n, turn_t, _FAST_MASK, V, N_ST, V2)
                p_door = float(al_n[d0]) + float(al_n[d1]) + float(al_n[d2])
                if not seen_door and p_door > 0.8:
                    seen_door = True
                elif seen_door and not left_first_door and p_door < 0.2:
                    left_first_door = True
                if r_trk is not None and seen_door:
                    r_trk.update(rumble_list[t + 1], al_n, handled=(phone_list[t + 1] == phone_state.HANDLED))
            else:
                (al_n, c_n, cal, seen_door, left_first_door, q_jump, lb_n, b_n, f_all, locked, ar_obs, af_u,
                 r_off, yc, cur_stp) = _step_one(
                    t, alpha[t], cal, r_trk, seen_door, left_first_door, q_jump, log_b_base[t + 1], b[t + 1])
            alpha[t + 1], c[t + 1] = al_n, c_n
            is_stop_live[t] = cur_stp
            if use_rumble:
                if math.isfinite(r_off):
                    rumble_offset_live[t + 1] = r_off
                if r_trk is not None and r_trk.delta is not None:
                    rumble_post_delta[t + 1] = r_trk.delta
                    rumble_post_var[t + 1] = r_trk._offset_var()
                if ar_obs is not None:
                    ar_y_live[t], ar_sd_live[t] = ar_obs
                    settled_ar_key[t] = ar_obs
                    settled_ar_u[t] = af_u
                    if tone_full is not None:
                        log_b_live[t + 1], b[t + 1] = lb_n, b_n
                elif not use_ar_rumble:
                    log_b_live[t + 1], b[t + 1] = lb_n, b_n
            if cal is not None:
                if cal._has_lu:
                    live.u[t, 0], live.u[t, 1] = cal._lu0, cal._lu1
                    live.u_frame[t, 0], live.u_frame[t, 1], live.u_frame[t, 2] = cal._lu3x, cal._lu3y, cal._lu3z
                else:
                    live.u[t, 0], live.u[t, 1] = 1.0, 0.0
                live.y[t, 0], live.y[t, 1] = cal._y0, cal._y1
                if cal._has_un:
                    u0, u1 = cal._un0, cal._un1
                    u_nem_live[t, 0] = u0 * cal._e1x + u1 * cal._e2x
                    u_nem_live[t, 1] = u0 * cal._e1y + u1 * cal._e2y
                    u_nem_live[t, 2] = u0 * cal._e1z + u1 * cal._e2z
            if f_all is not None:
                live.factor[t] = f_all
            if locked:
                live.known[t] = True
                yaw_cross_filt[t] = yc

        msgs_live = hmm.Messages(None, alpha, c, float(np.log(c).sum() + log_b_live.max(axis=1).sum()), b=b)
        ar_live_arg = (ar_dmu, ar_y_live, ar_sd_live, ar_w) if use_ar_rumble else None
        trans_live = _Trans(base, heard_smooth, live.factor, ar=ar_live_arg)

        # 2. Wheel-lag pending tail (for `alpha_now`) and causal stop-time prefix re-projection (`pending_at`)
        def _run_pending_std(t1: int, need_meta: bool = True):
            s_end = t1 - WHEEL_LAG if t1 >= WHEEL_LAG else -1
            t_start = s_end + 1
            L = t1 - s_end
            if not need_meta and s_end >= 0 and not any(has_wheel_at[t_start:t1 + 1]):
                return alpha[t1]
            al_p = np.empty((L, N)) if need_meta else None
            b_p = np.empty((L, N)) if need_meta else None
            f_p: list[np.ndarray | None] = [None] * L if need_meta else None
            ar_u_p: list[np.ndarray | None] = [None] * L if need_meta else None
            step_start = max(0, s_end)
            M_tail = t1 - step_start
            uf_p = np.full((M_tail, 3), np.nan) if need_meta else None
            unem_p = np.full((M_tail, 3), np.nan) if need_meta else None
            stp_p = np.zeros(M_tail, bool) if need_meta else None
            yc_p = np.full(M_tail, np.nan) if need_meta else None
            if s_end < 0:
                a0p = prior * b_prompt[0]
                al_cur = a0p / float(a0p.sum())
                r0 = emissions.RumbleLive(q_rmb) if use_rumble else None
                sd_p = (not gate_chime) or ((float(al_cur[d0]) + float(al_cur[d1]) + float(al_cur[d2])) > 0.8)
                lfd_p = False
                qj_p = (0.0, 0.0)
                if r0 is not None and sd_p:
                    r0.update(rumble_list[0], al_cur, handled=(phone_list[0] == phone_state.HANDLED))
                cal_c = None
                if need_meta:
                    al_p[0], b_p[0] = al_cur, b_prompt[0]
                k0 = 1
            else:
                # Fast k=0: reuse pre-emission transition cached by the settled pass at s_end
                (pred_full, pred_na, cal_mid, r_before, sd_p, lfd_p, qj_p,
                 d_open_self, d_close_self, qo_new, qc_new, f_all0, af_u0, r_emit_ll, yc0, cur_stp0) = k0_cache[s_end]
                cal_c = None if cal_mid is None else cal_mid.copy()
                r0 = None if r_before is None else r_before.copy()
                if r_emit_ll is not None:
                    lb0 = log_b_prompt[s_end + 1] + r_emit_ll
                    b_out0 = np.exp(lb0 - lb0.max())
                else:
                    b_out0 = b_prompt[s_end + 1]
                a_n0 = pred_full * b_out0
                c_n0 = float(a_n0.sum())
                al_cur = a_n0 / c_n0
                qo_p, qc_p = qj_p
                qo_p = (qo_p * d_open_self + qo_new) * float(b_out0[open_chime_st]) / c_n0
                qc_p = (qc_p * d_close_self + qc_new) * float(b_out0[close_chime_st]) / c_n0
                if qo_p + qc_p > 0.5:
                    if cal_c is not None and cal_c.n_chime_stops <= 1:
                        cal_c.reset_for_boarding()
                    if r0 is not None and not lfd_p:
                        r0.forget(1.0)
                    qo_p = qc_p = 0.0
                qj_p = (qo_p, qc_p)
                if pred_na is not None:
                    a_na0 = pred_na * b_out0
                    s_na0 = float(a_na0.sum())
                    if s_na0 > 0.0:
                        cal_c.update_cruise(alpha[s_end], a_na0 / s_na0, b_out0, turning_list[s_end], _FAST_MASK, V, N_ST, V2)
                p_door0 = float(al_cur[d0]) + float(al_cur[d1]) + float(al_cur[d2])
                if not sd_p and p_door0 > 0.8:
                    sd_p = True
                elif sd_p and not lfd_p and p_door0 < 0.2:
                    lfd_p = True
                if r0 is not None and sd_p:
                    r0.update(rumble_list[s_end + 1], al_cur, handled=(phone_list[s_end + 1] == phone_state.HANDLED))
                if need_meta:
                    al_p[0], b_p[0], f_p[0], ar_u_p[0] = al_cur, b_out0, f_all0, af_u0
                    if cal_mid is not None:
                        if cal_mid._has_lu:
                            uf_p[0, 0], uf_p[0, 1], uf_p[0, 2] = cal_mid._lu3x, cal_mid._lu3y, cal_mid._lu3z
                        if cal_mid._has_un:
                            u0, u1 = cal_mid._un0, cal_mid._un1
                            unem_p[0, 0] = u0 * cal_mid._e1x + u1 * cal_mid._e2x
                            unem_p[0, 1] = u0 * cal_mid._e1y + u1 * cal_mid._e2y
                            unem_p[0, 2] = u0 * cal_mid._e1z + u1 * cal_mid._e2z
                    stp_p[0] = cur_stp0
                    yc_p[0] = yc0
                k0 = 1
            for k in range(k0, L):
                st = t_start + k - 1
                (al_cur, _, cal_c, sd_p, lfd_p, qj_p, _, b_out, f_all, _, _, af_u,
                 _, yc, cur_stp) = _step_one(
                    st, al_cur, cal_c, r0, sd_p, lfd_p, qj_p, log_b_prompt[st + 1], b_prompt[st + 1],
                    settled_ar_key[st], settled_ar_u[st])
                if need_meta:
                    al_p[k], b_p[k], f_p[k], ar_u_p[k] = al_cur, b_out, f_all, af_u
                    idx = st - step_start
                    if cal_c is not None:
                        if cal_c._has_lu:
                            uf_p[idx, 0], uf_p[idx, 1], uf_p[idx, 2] = cal_c._lu3x, cal_c._lu3y, cal_c._lu3z
                        if cal_c._has_un:
                            u0, u1 = cal_c._un0, cal_c._un1
                            unem_p[idx, 0] = u0 * cal_c._e1x + u1 * cal_c._e2x
                            unem_p[idx, 1] = u0 * cal_c._e1y + u1 * cal_c._e2y
                            unem_p[idx, 2] = u0 * cal_c._e1z + u1 * cal_c._e2z
                    stp_p[idx] = cur_stp
                    yc_p[idx] = yc

            if not need_meta:
                return al_cur

            def _bwd(y, k):
                st = t_start + k - 1
                return _bwd_one_fast(base, int(heard_smooth[st]), f_p[k], ar_u_p[k], ar_bwd_inv, y, d_buf, t_buf)

            pw = PendingWindow(s_end=s_end, alpha=al_p, b=b_p, bwd=_bwd,
                               u_frame=uf_p, yaw_cross=yc_p, step_start=step_start)
            return pw, ar_u_p, stp_p, unem_p, r0

        alpha_now = None
        if has_wheel:
            alpha_now = np.empty_like(alpha)
            for t in range(T):
                alpha_now[t] = _run_pending_std(t, need_meta=False)

        last_reproj: list = [None]  # [(prev_t1, prev_s_end_w, prev_fac_p, prev_ok_step, prev_al_out, prev_r_key)]

        def _run_pending_reproj(t1: int) -> PendingWindow | None:
            """Strictly-causal prefix re-projection over [0..t1], called at detected stops."""
            if has_wheel:
                pw_tail, ar_u_tail, stp_tail, unem_tail, r_tail = _run_pending_std(t1)
            else:
                pw_tail = ar_u_tail = stp_tail = unem_tail = r_tail = None
            if t1 < _REPROJ_MIN_T:
                return pw_tail

            s_end_w = (t1 - WHEEL_LAG) if (has_wheel and t1 >= WHEEL_LAG) else t1
            u3_c = np.full((t1, 3), np.nan)
            unem_c = np.full((t1, 3), np.nan)
            L_all = t1 + 1
            stp_p = np.zeros(L_all, bool)

            if has_wheel and pw_tail is not None:
                st0 = pw_tail.step_start
                u3_c[:st0] = live.u_frame[:st0]
                unem_c[:st0] = u_nem_live[:st0]
                stp_p[:st0] = is_stop_live[:st0]
                n_f = min(t1 - st0, len(pw_tail.u_frame))
                if n_f > 0:
                    u3_c[st0:st0 + n_f] = pw_tail.u_frame[:n_f]
                    unem_c[st0:st0 + n_f] = unem_tail[:n_f]
                    stp_p[st0:st0 + n_f] = stp_tail[:n_f]
            else:
                u3_c[:t1] = live.u_frame[:t1]
                unem_c[:t1] = u_nem_live[:t1]
                stp_p[:t1] = is_stop_live[:t1]
            if t1 > 0 and stp_p[t1 - 1]:
                stp_p[t1] = True

            valid_signed = np.isfinite(u3_c[:, 0])
            has_signed = bool(valid_signed.any())
            if not has_signed:
                vu = np.isfinite(unem_c[:, 0])
                if not vu.any():
                    return pw_tail
                u3_c[vu] = unem_c[vu]

            u3_fill = along.fill_heading_3d(u3_c, phone[:t1], dq[:max(t1 - 1, 0)])

            v_p = np.empty(L_all)
            sd_p = np.empty(L_all)
            pmov_p = np.empty(L_all)
            pstop_p = np.empty(L_all)
            if has_wheel and pw_tail is not None:
                n_set = max(0, pw_tail.s_end + 1)
                if n_set > 0:
                    al_s = alpha[:n_set]
                    v_p[:n_set] = al_s @ V
                    sd_p[:n_set] = np.sqrt(np.maximum(al_s @ V2 - v_p[:n_set] ** 2, 0.0))
                    pmov_p[:n_set] = al_s[:, _MOV_MASK].sum(axis=1)
                    pstop_p[:n_set] = al_s[:, :states.N_STOPPED].sum(axis=1)
                al_t_p = pw_tail.alpha
                v_p[n_set:] = al_t_p @ V
                sd_p[n_set:] = np.sqrt(np.maximum(al_t_p @ V2 - v_p[n_set:] ** 2, 0.0))
                pmov_p[n_set:] = al_t_p[:, _MOV_MASK].sum(axis=1)
                pstop_p[n_set:] = al_t_p[:, :states.N_STOPPED].sum(axis=1)
            else:
                al_s = alpha[:L_all]
                v_p[:] = al_s @ V
                sd_p[:] = np.sqrt(np.maximum(al_s @ V2 - v_p ** 2, 0.0))
                pmov_p[:] = al_s[:, _MOV_MASK].sum(axis=1)
                pstop_p[:] = al_s[:, :states.N_STOPPED].sum(axis=1)

            ok_p = ok[:L_all]
            still_p = (along.still_hold_mask(
                stp_p, pstop_p, v_p, sd_p, C3_a[:L_all], phone[:L_all], turning_1s[:L_all], ok=ok_p,
            ) if "sway_cov_live" in f else None)
            a_sm_p, sd_sm_p, u3_signed, lat_a_p = along.smooth_along(
                acc[:L_all], turning_1s[:L_all], turning[:t1], turn[:t1], stp_p, u3_fill,
                v_p, sd_p, pmov_p, ok=ok_p,
                still_hold=still_p,
                sign_threshold=0.0 if not has_signed else -2.0,
            )
            fac_p = emissions.accel_factor(a_sm_p[:, None], sd_sm_p[:, None], dv_u[None, :])
            ok_step = ok_p[:-1] & ok_p[1:]
            if not ok_step.all():
                fac_p[~ok_step] = 1.0

            b_all_p = np.empty((L_all, N))
            ar_u_all: list[np.ndarray | None] = [None] * L_all
            # Refresh prefix rumble + tone-gate emissions with the latest causal rumble offset
            # known at t1 (respecting WHEEL_LAG), fixing stale early offsets after a quiet boarding.
            r_off_p: float | None = None
            r_var_p: float = 0.0
            if use_rumble:
                if has_wheel and r_tail is not None and r_tail.delta is not None:
                    r_off_p = float(r_tail.delta)
                    r_var_p = float(r_tail._offset_var())
                elif (not has_wheel) and math.isfinite(float(rumble_post_delta[t1])):
                    r_off_p = float(rumble_post_delta[t1])
                    r_var_p = float(rumble_post_var[t1])

            if r_off_p is not None:
                n_set = max(0, pw_tail.s_end + 1) if (has_wheel and pw_tail is not None) else L_all
                lb_p = np.empty((L_all, N))
                if n_set > 0:
                    lb_p[:n_set] = log_b_base[:n_set]
                if n_set < L_all:
                    lb_p[n_set:] = log_b_prompt[n_set:L_all]
                rx_p = rumble_x[:L_all]
                if tone_full is not None:
                    w_g = emissions.tone_rumble_gate(rx_p, r_off_p)
                    if (w_g < 1.0).any():
                        lb_p[:, N_ST:] += (w_g - 1.0)[:, None] * tone_full[:L_all]
                if use_ar_rumble:
                    sd_rmb_p = math.sqrt(r_trk._sd2 + r_var_p)
                    lb_p[:1] += emissions.rumble_ll(q_rmb, rx_p[:1], r_off_p, sd=sd_rmb_p)
                    ar_sd_p = math.sqrt(r_trk._ar_sd2 + r_trk._one_minus_phi2 * r_var_p)
                    ar_y_p = (rx_p[1:] - r_off_p) - r_trk.ar_phi * (rx_p[:-1] - r_off_p)
                    for st in range(t1):
                        yv = float(ar_y_p[st])
                        if math.isfinite(yv):
                            ar_u_all[st + 1] = emissions.ar1_rumble_factor(yv, ar_u_dmu, ar_sd_p, ar_w)
                else:
                    sd_rmb_p = math.sqrt(r_trk._sd2 + r_var_p)
                    lb_p += emissions.rumble_ll(q_rmb, rx_p, r_off_p, sd=sd_rmb_p)
                b_all_p[:] = np.exp(lb_p - lb_p.max(axis=1, keepdims=True))
            elif has_wheel and pw_tail is not None:
                n_set = max(0, pw_tail.s_end + 1)
                if n_set > 0:
                    b_all_p[:n_set] = b[:n_set]
                b_all_p[n_set:] = pw_tail.b
                if use_ar_rumble:
                    for st in range(max(0, n_set - 1)):
                        ar_u_all[st + 1] = settled_ar_u[st]
                    for k in range(len(ar_u_tail)):
                        st_frame = n_set + k
                        if st_frame > 0 and ar_u_tail[k] is not None:
                            ar_u_all[st_frame] = ar_u_tail[k]
            else:
                b_all_p[:] = b[:L_all]
                if use_ar_rumble:
                    for st in range(t1):
                        ar_u_all[st + 1] = settled_ar_u[st]

            # Incremental prefix reuse when called in increasing stop order: settled frames whose
            # re-projected accel factors and rumble offset are unchanged produce identical forward messages.
            r_key = (r_off_p, r_var_p)
            start_st = 0
            prev = last_reproj[0]
            al_out = np.empty((L_all, N))
            if prev is not None and t1 > prev[0] and prev[5] == r_key:
                prev_t1, prev_s_end_w, prev_fac_p, prev_ok_step, prev_al_out, _ = prev
                m_chk = min(prev_s_end_w, s_end_w, prev_t1, t1)
                if m_chk > 0:
                    same = (ok_step[:m_chk] == prev_ok_step[:m_chk]) & (
                        np.max(np.abs(fac_p[:m_chk] - prev_fac_p[:m_chk])
                               / np.maximum(np.abs(prev_fac_p[:m_chk]), 1.0), axis=1) <= 1e-6
                    )
                    diff = np.flatnonzero(~same)
                    start_st = int(diff[0]) if len(diff) else m_chk
                    if start_st > 0:
                        al_out[:start_st + 1] = prev_al_out[:start_st + 1]

            if start_st == 0:
                a0_r = prior * b_all_p[0]
                al_out[0] = a0_r / float(a0_r.sum())
            buf = np.empty(N)
            hs_list = heard_smooth[:t1].tolist()
            ok_step_list = ok_step.tolist()
            for st in range(start_st, t1):
                af_u = ar_u_all[st + 1]
                if af_u is None:
                    d_st = Aq_data
                else:
                    np.take(af_u, ar_inv, out=t_buf)
                    np.multiply(Aq_data, t_buf, out=d_base_buf)
                    d_st = d_base_buf
                if ok_step_list[st]:
                    np.take(fac_p[st], Aq_dv_at, out=t_buf)
                    np.multiply(d_st, t_buf, out=d_buf)
                    d_st = d_buf
                buf.fill(0.0)
                _sparsetools.csr_matvec(N, N, Aq_indptr, Aq_indices, d_st, al_out[st], buf)
                if hs_list[st]:
                    h_s = int(hs_list[st])
                    n_s = (1 if h_s & REANCHOR_OPEN else 0) + (1 if h_s & REANCHOR_CLOSE else 0)
                    buf *= 1.0 - n_s * P_R
                    mass = P_R * (float(al_out[st] @ fac_p[st][re_to_u]) if ok_step_list[st] else float(al_out[st].sum()))
                    if h_s & REANCHOR_OPEN:
                        buf[open_chime_st] += mass
                    if h_s & REANCHOR_CLOSE:
                        buf[close_chime_st] += mass
                an = buf * b_all_p[st + 1]
                al_out[st + 1] = an / float(an.sum())

            last_reproj[0] = (t1, s_end_w, fac_p, ok_step, al_out, r_key)

            v_out_p = al_out[:-1] @ V
            yc_out = np.full(t1, np.nan)
            ok_yc_p = ok_step & (v_out_p > along.CROSS_MIN_V)
            yc_out[ok_yc_p] = lat_a_p[ok_yc_p] / v_out_p[ok_yc_p]

            def _bwd_reproj(y, k):
                st = k - 1
                fp = fac_p[st] if ok_step_list[st] else None
                return _bwd_one_fast(base, hs_list[st], fp, ar_u_all[k], ar_bwd_inv, y, d_buf, t_buf)

            return PendingWindow(
                s_end=-1, alpha=al_out, b=b_all_p, bwd=_bwd_reproj,
                u_frame=u3_signed, yaw_cross=yc_out, step_start=0, valid_upto=start_st,
            )

        pending_fn_out = cache(_run_pending_reproj)

    # 3. Hindsight 1-pass smoother in the offline gyro frame (`acc_frame`, `frame_q`)
    acc_off = f["acc_frame"][:T].astype(float)
    acc_off_mid = (acc_off[:-1] + acc_off[1:]) * 0.5 if T > 1 else np.empty((0, 3))
    fq = f["frame_q"][:T].astype(float)
    dq_off = quat_mul(fq[1:], quat_conj(fq[:-1])) if T > 1 else np.empty((0, 4))
    turn_off = along.turned(fq)
    turn_off_list = turn_off.tolist()
    C3_a_off = _cov_array(f, "sway_cov_frame", T)

    is_stop_off = np.zeros(T, bool)
    u3_off = np.full((T, 3), np.nan)
    u_nem_off = np.full((T, 3), np.nan)
    v_f = alpha @ V
    p_mov_f = alpha[:, N_ST:].sum(axis=1)
    v_f_list = v_f.tolist()
    p_mov_f_list = p_mov_f.tolist()
    cal_off = along.Live(dv_rate, acc_off[0], emissions.ACCEL_OUTLIER) if T > 0 else None
    seen_door_off = not gate_chime
    for t in range(T - 1):
        if not seen_door_off and (float(alpha[t, d0]) + float(alpha[t, d1]) + float(alpha[t, d2])) > 0.8:
            seen_door_off = True
        p_cur = phone_list[t]
        cal_off.step(
            t, acc_off_mid[t], acc_off[t],
            C3_a_off[t], turning_list[t], turn_off_list[t],
            p_cur, phone_list[t - 1] if t > 0 else p_cur,
            dq_off[t - 1] if t > 0 else None, open_ch_list[t], close_ch_list[t],
            seen_door_off, v_f_list[t], p_mov_f_list[t], all_dv=False, need_factor=False,
        )
        is_stop_off[t] = cal_off.is_stop
        if cal_off._has_un:
            u0, u1 = cal_off._un0, cal_off._un1
            u_nem_off[t, 0] = u0 * cal_off._e1x + u1 * cal_off._e2x
            u_nem_off[t, 1] = u0 * cal_off._e1y + u1 * cal_off._e2y
            u_nem_off[t, 2] = u0 * cal_off._e1z + u1 * cal_off._e2z
        if cal_off._has_un and abs(cal_off.s_score) > 0.3:
            if cal_off.s_score > 0.0:
                uc0, uc1 = cal_off._un0, cal_off._un1
            else:
                uc0, uc1 = -cal_off._un0, -cal_off._un1
            u3_off[t, 0] = uc0 * cal_off._e1x + uc1 * cal_off._e2x
            u3_off[t, 1] = uc0 * cal_off._e1y + uc1 * cal_off._e2y
            u3_off[t, 2] = uc0 * cal_off._e1z + uc1 * cal_off._e2z
        else:
            ev_n = math.hypot(cal_off._ev0, cal_off._ev1)
            if ev_n > 0.6:
                ec0, ec1 = cal_off._ev0 / ev_n, cal_off._ev1 / ev_n
                u3_off[t, 0] = ec0 * cal_off._e1x + ec1 * cal_off._e2x
                u3_off[t, 1] = ec0 * cal_off._e1y + ec1 * cal_off._e2y
                u3_off[t, 2] = ec0 * cal_off._e1z + ec1 * cal_off._e2z

    has_u_off = bool(np.isfinite(u3_off[:, 0]).any())
    if not has_u_off:
        vu_off = np.isfinite(u_nem_off[:, 0])
        if vu_off.any():
            u3_off[vu_off] = u_nem_off[vu_off]
            has_u_off = True

    yaw_cross = np.full(T, np.nan)
    if has_u_off and T > 1:
        u3_off = along.fill_heading_3d(u3_off, phone, dq_off)
        sd_f = np.sqrt(np.maximum(alpha @ V2 - v_f ** 2, 0.0))
        p_mov_s = alpha[:, _MOV_MASK].sum(axis=1)
        still_off = (along.still_hold_mask(
            is_stop_off, alpha[:, :states.N_STOPPED].sum(axis=1), v_f, sd_f, C3_a_off, phone, turning_1s,
        ) if "sway_cov_frame" in f else None)
        a_smooth, sd_smooth, u3_off, lat_a = along.smooth_along(
            acc_off, turning_1s, turning, turn_off, is_stop_off, u3_off,
            v_f, sd_f, p_mov_s,
            still_hold=still_off,
            sign_threshold=0.0,
        )
        used_smooth = np.ones(T, bool)
        used_smooth[-1] = False
        factors_smooth = emissions.accel_factor(a_smooth[:, None], sd_smooth[:, None], dv_u[None, :])
    else:
        a_smooth = np.zeros(T)
        sd_smooth = np.hypot(along.ACCEL_SD, along.ACCEL_SD_PER_RAD_S * turning)
        used_smooth = np.zeros(T, bool)
        factors_smooth = None
        u3_off = np.full((T, 3), np.nan)
        lat_a = np.full(T, np.nan)

    al_obj = along.Along(a=a_smooth, sd=sd_smooth, used=used_smooth, u_frame=u3_off)

    rumble_offset = None
    log_b_smooth, ar_smooth_arg = log_b_base, None
    if use_rumble:
        rumble_offset = emissions.estimate_rumble_offset(q_rmb, rumble_x, alpha)
        log_b_smooth, ar_smooth_arg = rumble_inputs(rumble_offset)

    trans_s = _Trans(base, heard_smooth, factors_smooth, used_smooth, ar=ar_smooth_arg)
    msgs_s = hmm.messages(log_b_smooth, trans_s, prior)
    path_s = hmm.viterbi(log_b_smooth, trans_s, prior)
    v_s = msgs_s.gamma @ V

    ok_yc = used_smooth & (v_s > along.CROSS_MIN_V)
    if ok_yc.any():
        yaw_cross[ok_yc] = lat_a[ok_yc] / v_s[ok_yc]

    return Result(
        v=v_s, v_sd=np.sqrt(np.maximum(msgs_s.gamma @ V2 - v_s ** 2, 0.0)),
        v_filt=v_f, mode_p=states.mode_probs(msgs_s.gamma),
        path_mode=states.MODE[path_s], path_v=V[path_s], path_regime=states.REGIME[path_s],
        phone=phone, loglik=msgs_s.loglik, gamma=msgs_s.gamma, alpha=alpha, alpha_now=alpha_now,
        along=al_obj, live=live, yaw_cross=yaw_cross, yaw_cross_filt=yaw_cross_filt,
        msgs=msgs_live, log_b=log_b_live, trans=trans_live,
        tone_ll=parts.get("tone"), wheel_ll=parts.get("wheel"),
        rumble_offset=rumble_offset, rumble_offset_live=rumble_offset_live,
        _pending_fn=pending_fn_out, loc_online=loc_online,
    )
