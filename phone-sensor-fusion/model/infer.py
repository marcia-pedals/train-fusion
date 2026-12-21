"""Run the model on one recording's measurements.

    result = infer(params, frames)

The along-track acceleration is read off the phone's horizontal acceleration
(features/motion.py horizontal()) along a direction and about a zero that aren't known
beforehand (model/along.py), so:
  1. infer without it;
  2. from the speed changes that pass believes, estimate the direction and the zero
     (one EM step for the nuisance parameters);
  3. infer again with the acceleration included, and repeat 2-3 (N_REFINE rounds in all).

This goes for a phone in any state: lying still, in a hand, or carried about. The reading
is just trusted less the more the phone is being turned (along.Along.sd).

Everything in a pass is exact HMM inference (model/hmm.py). `v` and `mode_p` are smoothed
over the whole recording; `path` is the Viterbi sequence.

`v_filt` (and `alpha`, `gamma_upto`) is what a phone could report at
that moment: one more forward pass in which the direction and the zero are not the whole
recording's but a belief kept up second by second (along.Live), read in the gyro frame
that doesn't look ahead (features/frames.py acc_live). The passes above are not used in it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse import _sparsetools

from common.dsp import quat_conj, quat_mul

from features import motion, phone_state
from model import along, emissions, hmm, states
from labels.frames import CLOSE_CHIME, OPEN, OPEN_CHIME
from model.fit import CHIME_EDGES

N_REFINE = 2
# Accelerometer line spectrum (`accel_spec`) uses a 5.12 s window centred on each frame's
# middle (features/frames.py: ACC_NWIN = 512, pad = 206 -> last sample at n + 3.05 s), so
# frame n's wheel-rotation lines arrive at the end of second n + 3.
WHEEL_LAG = 3


@dataclass
class PendingWindow:
    """The unsettled tail `s_end + 1 .. t1` at live second `t1`, stepped forward from the
    settled belief at `s_end` without wheel-rotation lines."""
    s_end: int  # last settled frame (-1 if t1 < WHEEL_LAG)
    alpha: np.ndarray  # [L, N] filtered posteriors for frames s_end + 1 .. t1
    b: np.ndarray  # [L, N] scaled prompt emissions for frames s_end + 1 .. t1
    bwd: object  # callable(y, k) -> [N] backward step for transition into pending frame k
    u_frame: np.ndarray | None = None  # [M, 3] travel heading in live gyro frame for steps step_start..t1-1
    yaw_cross: np.ndarray | None = None  # [M] sideways-accel yaw rate for steps step_start..t1-1
    step_start: int = 0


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
    along: along.Along = None  # the along-track acceleration as the last pass used it (None: not used)
    live: along.LiveTrace = None  # ... and as the online filter had it (None: not used)
    # [T] the train's yaw rate (rad/s, positive = turning left) as its sideways acceleration
    # over its speed has it, in any phone state (model/along.py, Curves); nan where the
    # direction isn't known or the speed is under along.CROSS_MIN_V
    yaw_cross: np.ndarray = None
    yaw_cross_filt: np.ndarray = None  # the same as known at each second
    msgs: hmm.Messages = None  # the last pass's messages, its emissions and transitions,
    log_b: np.ndarray = None  # for smoothing given only the measurements up to a frame
    trans: object = None  # (gamma_upto)
    tone_ll: np.ndarray = None  # [T, N_V] from emissions.log_emissions (reused by ride_view)
    wheel_ll: np.ndarray = None  # [T, N_V] from emissions.log_emissions (reused by ride_view)
    rumble_offset: float | None = None  # whole-recording rumble gain offset (dB), None if unused
    rumble_offset_live: np.ndarray = None  # [T] causal rumble gain offset (dB), nan before lock
    _pending_fn: object = None  # callable(t1) -> PendingWindow | None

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
        """The unsettled tail at live second `t1` (None when wheel lines weren't delayed)."""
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


def _across(h: np.ndarray, u: np.ndarray) -> np.ndarray:
    """[T] the horizontal readings h [T, 2] across the directions u [T, 2] (the same sense
    as an angle on their basis grows in)."""
    return h[:, 0] * u[:, 1] - h[:, 1] * u[:, 0]


class _Trans:
    """Per-step sparse transitions using stacked CSR matvecs (one C++ csr_matvec per step,
    zero per-step matrix allocation or 32k data multiplications) plus cached log data for Viterbi.
    Optionally multiplies an AR(1) rumble transition factor onto non-reanchor transitions."""

    def __init__(self, base: dict, heard: np.ndarray, factors: np.ndarray | None = None,
                 used: np.ndarray | None = None, ar: tuple | None = None):
        self.A = base["A"]
        self.A_quiet = base["A_quiet"]
        self.dv_at = base["dv_at"]
        self.log_A = base["log_A"]
        self.log_Aq = base["log_Aq"]
        self.Aq_fwd = base["Aq_fwd"]
        self.Aq_bwd = base["Aq_bwd"]
        self.Aq_plain_fwd = base["Aq_plain_fwd"]
        self.Aq_plain_bwd = base["Aq_plain_bwd"]
        self.Aq_csc = base["Aq_csc"]
        self.Aq_dv_at = base["Aq_dv_at"]
        self.Aq_T_perm = base["Aq_T_perm"]
        self.A_is_aq = base["A_is_aq"]
        self.K = base["K"]
        self.q_to_u = base["q_to_u"]
        self.re_to_u = base["re_to_u"]
        self.heard = heard
        self.factors = factors
        self.used = used
        self._buf = sparse.csc_array((self.A.data.copy(), self.A.indices, self.A.indptr), shape=self.A.shape)
        self._u_buf = np.empty(self.K * states.N)
        with np.errstate(divide="ignore"):
            self.log_factors = None if factors is None else np.log(factors)
        if ar is not None:
            ar_dmu, ar_y, ar_sd, ar_w = ar
            self._ar_u_dmu, self._ar_inv = np.unique(np.round(ar_dmu, 5), return_inverse=True)
            self._ar_y = np.asarray(ar_y, float)
            self._ar_sd = ar_sd
            self._ar_w = float(ar_w)
        else:
            self._ar_y = None

    def _ar_factor(self, t: int) -> np.ndarray | None:
        if self._ar_y is None:
            return None
        y = self._ar_y[t]
        if not np.isfinite(y):
            return None
        sd = self._ar_sd[t] if np.ndim(self._ar_sd) else self._ar_sd
        return emissions.ar1_rumble_factor(y, self._ar_u_dmu, sd, self._ar_w)[self._ar_inv]

    def __call__(self, t: int):
        B = self.A if self.heard[t] else self.A_quiet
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
        chime_st = states.idx(OPEN_CHIME)
        has_f = self.factors is not None and (self.used is None or self.used[t])
        af = self._ar_factor(t)
        if af is not None:
            d = self.Aq_csc.data * af
            if has_f:
                d = d * self.factors[t][self.Aq_dv_at]
            out = np.zeros(N)
            _sparsetools.csr_matvec(N, N, self.Aq_csc.indptr, self.Aq_csc.indices, d, x, out)
            if self.heard[t]:
                out *= 1.0 - emissions.P_REANCHOR
                out[chime_st] += emissions.P_REANCHOR * (float(x @ self.factors[t][self.re_to_u]) if has_f else float(x.sum()))
            return out
        if not has_f:
            out = np.zeros(N)
            M = self.Aq_plain_fwd
            _sparsetools.csr_matvec(N, N, M.indptr, M.indices, M.data, x, out)
            if self.heard[t]:
                out *= 1.0 - emissions.P_REANCHOR
                out[chime_st] += emissions.P_REANCHOR * float(x.sum())
            return out
        self._u_buf.fill(0.0)
        M = self.Aq_fwd
        _sparsetools.csr_matvec(self.K * N, N, M.indptr, M.indices, M.data, x, self._u_buf)
        f_all = self.factors[t]
        out = f_all[self.q_to_u] @ self._u_buf.reshape(self.K, N)
        if self.heard[t]:
            out *= 1.0 - emissions.P_REANCHOR
            out[chime_st] += emissions.P_REANCHOR * float(x @ f_all[self.re_to_u])
        return out

    def bwd(self, y: np.ndarray, t: int) -> np.ndarray:
        N = states.N
        chime_st = states.idx(OPEN_CHIME)
        has_f = self.factors is not None and (self.used is None or self.used[t])
        af = self._ar_factor(t)
        out = np.zeros(N)
        if af is not None:
            d = self.Aq_csc.data * af
            if has_f:
                d = d * self.factors[t][self.Aq_dv_at]
            M = self.Aq_plain_bwd
            _sparsetools.csr_matvec(N, N, M.indptr, M.indices, d[self.Aq_T_perm], y, out)
            if self.heard[t]:
                out *= 1.0 - emissions.P_REANCHOR
                if has_f:
                    out += (emissions.P_REANCHOR * float(y[chime_st])) * self.factors[t][self.re_to_u]
                else:
                    out += emissions.P_REANCHOR * float(y[chime_st])
            return out
        if not has_f:
            M = self.Aq_plain_bwd
            _sparsetools.csr_matvec(N, N, M.indptr, M.indices, M.data, y, out)
            if self.heard[t]:
                out *= 1.0 - emissions.P_REANCHOR
                out += emissions.P_REANCHOR * float(y[chime_st])
            return out
        f_all = self.factors[t]
        fy = (f_all[self.q_to_u][:, None] * y[None, :]).ravel()
        M = self.Aq_bwd
        _sparsetools.csr_matvec(N, self.K * N, M.indptr, M.indices, M.data, fy, out)
        if self.heard[t]:
            out *= 1.0 - emissions.P_REANCHOR
            out += (emissions.P_REANCHOR * float(y[chime_st])) * f_all[self.re_to_u]
        return out

    def log_data(self, t: int) -> np.ndarray:
        base = self.log_A if self.heard[t] else self.log_Aq
        has_f = self.log_factors is not None and (self.used is None or self.used[t])
        af = self._ar_factor(t)
        if not has_f and af is None:
            return base
        out = (base + self.log_factors[t][self.dv_at]) if has_f else base.copy()
        if af is not None:
            with np.errstate(divide="ignore"):
                out[self.A_is_aq] += np.log(af)
        return out


def _prep_transitions(p: dict) -> dict:
    """Precompute the CSC and stacked-CSR representations of A and A_quiet once per infer()."""
    N, N_ST = states.N, states.N_STOPPED
    Aq_dense = emissions.transition(p, reanchor=False)
    A_dense = Aq_dense * (1.0 - emissions.P_REANCHOR)
    A_dense[:, states.idx(OPEN_CHIME)] += emissions.P_REANCHOR
    A = sparse.csc_array(A_dense)
    cols = np.repeat(np.arange(N), np.diff(A.indptr))
    A_quiet = sparse.csc_array((Aq_dense[A.indices, cols], A.indices, A.indptr), shape=A.shape)
    dv_nz = states.V[cols] - states.V[A.indices]
    dv_u, dv_at = np.unique(dv_nz, return_inverse=True)
    Aq_csc = sparse.csc_array(Aq_dense)
    aq_cols = np.repeat(np.arange(N), np.diff(Aq_csc.indptr))
    aq_rows = Aq_csc.indices
    Aq_dv_at = np.searchsorted(dv_u, states.V[aq_cols] - states.V[aq_rows])
    Aq_T_perm = sparse.csc_array((np.arange(len(Aq_csc.data)), Aq_csc.indices, Aq_csc.indptr), shape=Aq_csc.shape).tocsr().data
    Aq = sparse.coo_array(Aq_dense)
    dv_q = states.V[Aq.col] - states.V[Aq.row]
    dv_u13, dv_id13 = np.unique(dv_q, return_inverse=True)
    K = len(dv_u13)
    move = ~((Aq.row < N_ST) & (Aq.col < N_ST))
    with np.errstate(divide="ignore"):
        log_A, log_Aq = np.log(A.data), np.log(A_quiet.data)
    return {
        "A": A, "A_quiet": A_quiet, "dv_u": dv_u, "dv_at": dv_at, "log_A": log_A, "log_Aq": log_Aq,
        "Aq_csc": Aq_csc, "Aq_rows": aq_rows, "Aq_cols": aq_cols, "Aq_dv_at": Aq_dv_at,
        "Aq_T_perm": Aq_T_perm, "A_is_aq": A_quiet.data > 0,
        "Aq_fwd": sparse.csr_array((Aq.data, (dv_id13 * N + Aq.col, Aq.row)), shape=(K * N, N)),
        "Aq_bwd": sparse.csr_array((Aq.data, (Aq.row, dv_id13 * N + Aq.col)), shape=(N, K * N)),
        "Aq_move_fwd": sparse.csr_array((Aq.data[move], (dv_id13[move] * N + Aq.col[move], Aq.row[move])), shape=(K * N, N)),
        "Aq_plain_fwd": sparse.csr_array(Aq_dense.T),
        "Aq_plain_bwd": sparse.csr_array(Aq_dense),
        "S_stand": Aq_dense[:N_ST, :N_ST].copy(),
        "K": K, "q_to_u": np.searchsorted(dv_u, dv_u13), "re_to_u": np.searchsorted(dv_u, -states.V),
        "d0_13": int(np.searchsorted(dv_u13, 0.0)),
    }


def _bwd_one(base: dict, heard_t: bool, f_all: np.ndarray | None,
             ar_u_dmu: np.ndarray | None, ar_inv: np.ndarray | None,
             ar_obs: tuple[float, float] | None, ar_w: float,
             y: np.ndarray) -> np.ndarray:
    """Single-step backward matvec matching `_Trans.bwd` (for pending live frames)."""
    N = states.N
    chime_st = states.idx(OPEN_CHIME)
    out = np.zeros(N)
    af = None
    if ar_obs is not None and ar_u_dmu is not None:
        af = emissions.ar1_rumble_factor(ar_obs[0], ar_u_dmu, ar_obs[1], ar_w)[ar_inv]
    if af is not None:
        d = base["Aq_csc"].data * af
        if f_all is not None:
            d = d * f_all[base["Aq_dv_at"]]
        M = base["Aq_plain_bwd"]
        _sparsetools.csr_matvec(N, N, M.indptr, M.indices, d[base["Aq_T_perm"]], y, out)
        if heard_t:
            out *= 1.0 - emissions.P_REANCHOR
            if f_all is not None:
                out += (emissions.P_REANCHOR * float(y[chime_st])) * f_all[base["re_to_u"]]
            else:
                out += emissions.P_REANCHOR * float(y[chime_st])
        return out
    if f_all is None:
        M = base["Aq_plain_bwd"]
        _sparsetools.csr_matvec(N, N, M.indptr, M.indices, M.data, y, out)
        if heard_t:
            out *= 1.0 - emissions.P_REANCHOR
            out += emissions.P_REANCHOR * float(y[chime_st])
        return out
    fy = (f_all[base["q_to_u"]][:, None] * y[None, :]).ravel()
    M = base["Aq_bwd"]
    _sparsetools.csr_matvec(N, base["K"] * N, M.indptr, M.indices, M.data, fy, out)
    if heard_t:
        out *= 1.0 - emissions.P_REANCHOR
        out += (emissions.P_REANCHOR * float(y[chime_st])) * f_all[base["re_to_u"]]
    return out


def _first_chime_only(heard: np.ndarray, window_s: int = 20) -> np.ndarray:
    """Keep only the first door-open chime cluster (within `window_s` of the first heard open
    chime). In hindsight smoothing and `smooth_upto`, P_REANCHOR is only needed to override
    pre-boarding platform noise at boarding; allowing a cheap jump into OPEN_CHIME at later
    stops lets Pass 1 skip braking when the rider gets up early and poisons along.estimate()."""
    out = np.zeros_like(heard)
    nz = np.flatnonzero(heard)
    if len(nz):
        out[nz[nz <= nz[0] + window_s]] = True
    return out


def infer(p: dict, f: dict, use=emissions.ALL) -> Result:
    phone = phone_state.classify(f)
    parts: dict = {}
    q_rmb = p["level"]["rumble"]
    use_rumble = "rumble" in use and bool(q_rmb)
    ar_phi = float(q_rmb.get("ar_phi", 0.0)) if use_rumble else 0.0
    use_ar_rumble = use_rumble and ar_phi > 0.0
    base_use = tuple(m for m in use if m != "rumble")
    has_speed_base = any(m in base_use for m in ("tone", "wheel", "vib"))
    log_b_base = emissions.log_emissions(p, f, phone, base_use, parts=parts)
    log_b = log_b_base
    base = _prep_transitions(p)
    dv_u = base["dv_u"]
    heard = np.zeros(len(f["open_chime"]), bool)  # [t]: the step t -> t + 1 may re-anchor (online filter)
    any_chime = np.zeros(len(f["open_chime"]), bool)
    if "chime" in use:
        heard[:-1] = f["open_chime"][1:] >= CHIME_EDGES[0]
        any_chime = (f["open_chime"] >= CHIME_EDGES[0]) | (f["close_chime"] >= CHIME_EDGES[0])
    heard_smooth = _first_chime_only(heard)
    prior = emissions.prior()
    T = len(phone)
    al = None
    rumble_offset = None
    rumble_x = f["rumble_db"][:T].astype(float) if use_rumble else None
    ar_dmu = None
    if use_ar_rumble:
        mu_rmb = emissions.level_mu(q_rmb)
        ar_dmu = mu_rmb[base["Aq_cols"]] - ar_phi * mu_rmb[base["Aq_rows"]]

    def _rumble_inputs(off: float | None):
        if off is None:
            return log_b_base, None
        if use_ar_rumble:
            lb = log_b_base.copy()
            lb[:1] += emissions.rumble_ll(q_rmb, rumble_x[:1], off)
            ar_y = (rumble_x[1:] - off) - ar_phi * (rumble_x[:-1] - off)
            return lb, (ar_dmu, ar_y, float(q_rmb["ar_sd"]), float(q_rmb["ar_weight"]))
        return log_b_base + emissions.rumble_ll(q_rmb, rumble_x, off), None

    trans = _Trans(base, heard_smooth)
    msgs = hmm.messages(log_b, trans, prior)
    gamma, loglik = msgs.gamma, msgs.loglik
    if use_rumble:
        # Estimate rumble offset and run a rumble-informed pass BEFORE along.estimate() so
        # the first accelerometer fit doesn't absorb slow-leg errors when vib is absent.
        rumble_offset = emissions.estimate_rumble_offset(q_rmb, rumble_x, gamma, door_only=not has_speed_base)
        if rumble_offset is not None:
            log_b, ar_arg = _rumble_inputs(rumble_offset)
            trans = _Trans(base, heard_smooth, ar=ar_arg)
            msgs = hmm.messages(log_b, trans, prior)
            gamma, loglik = msgs.gamma, msgs.loglik
    hz = None
    if "accel" in use:
        hz = motion.horizontal(f)
        h, turning = along.steps(hz["h"][:T], 10.0 ** f["gyro_rms"][:T].astype(float))
        turn = along.turned(f["frame_q"][:T])
        turn_u = along.resting_turn(f["frame_q"][:T], hz["e1"][:T], hz["e2"][:T], phone == phone_state.RESTING)
    if "accel" in use or use_rumble:
        for _ in range(N_REFINE):
            ar_arg = None
            if use_rumble:
                rumble_offset = emissions.estimate_rumble_offset(q_rmb, rumble_x, gamma)
                log_b, ar_arg = _rumble_inputs(rumble_offset)
            factors = None
            if "accel" in use:
                v_cur = gamma @ states.V
                dv = np.r_[np.diff(v_cur), 0.0] / states.DT
                al = along.estimate(h, turning, turn, dv, None if al is None else al.zero, turn_u=turn_u, v=v_cur)
                factors = emissions.accel_factor(al.a[:, None], al.sd[:, None], dv_u[None, :])
            trans = _Trans(base, heard_smooth, factors, None if al is None else al.used, ar=ar_arg)
            msgs = hmm.messages(log_b, trans, prior)
            gamma, loglik = msgs.gamma, msgs.loglik
    yaw_cross, yaw_cross_filt = np.full(T, np.nan), np.full(T, np.nan)
    path = hmm.viterbi(log_b, trans, prior)
    v = gamma @ states.V
    if al is not None:
        ok = al.used & (v > along.CROSS_MIN_V)
        yaw_cross[ok] = -_across(h - al.zero, al.u)[ok] / v[ok]
    live = None
    rumble_offset_live = None
    log_b_out = log_b
    alpha_now = None
    pending_fn = None
    has_wheel = "wheel" in use and "wheel" in parts
    if has_wheel:
        log_b_prompt = log_b_base.copy()
        log_b_prompt[:, states.N_STOPPED:] -= states.over_regimes(parts["wheel"])
        b_prompt = np.exp(log_b_prompt - log_b_prompt.max(axis=1, keepdims=True))
    if al is not None:
        # the online filter: the same model, with the direction and the zero as known at
        # each second (along.Live) in place of the whole recording's, and (when rumble is
        # used) a causal per-recording rumble gain offset (emissions.RumbleLive) updated
        # directly from `alpha` (gated on door chimes and fast cruises).
        b_base = np.exp(log_b_base - log_b_base.max(axis=1, keepdims=True))
        ar_u_dmu = ar_inv = None
        ar_w = float(q_rmb["ar_weight"]) if use_ar_rumble else 0.0
        Aq_csc, Aq_dv_at = base["Aq_csc"], base["Aq_dv_at"]
        Aq_rows, Aq_cols = base["Aq_rows"], base["Aq_cols"]
        is_st_tr = (Aq_rows < states.N_STOPPED) & (Aq_cols < states.N_STOPPED)
        if use_rumble:
            log_b_live = log_b_base.copy()
            b = b_base.copy()
            r_tracker = emissions.RumbleLive(q_rmb)
            rumble_offset_live = np.full(T, np.nan)
            if use_ar_rumble:
                ar_u_dmu, ar_inv = np.unique(np.round(ar_dmu, 5), return_inverse=True)
                ar_y_live = np.full(max(T - 1, 0), np.nan)
                ar_sd_live = np.full(max(T - 1, 0), float(q_rmb["ar_sd"]))
        else:
            log_b_live = log_b
            b = msgs.b
            r_tracker = None
        tracker = None  # (not before the live frame can be used: features/frames.py live_ok)
        ok = f["live_ok"][:T]
        turn = along.turned(f["live_q"][:T])
        acc = f["acc_live"][:T].astype(float)
        D, K, N, N_ST = len(dv_u), base["K"], states.N, states.N_STOPPED
        live = along.LiveTrace(np.ones((T, D)), np.zeros((T, 2)), np.zeros(T, bool),
                               np.zeros((T, 2)), np.full((T, 3), np.nan))
        lq = f["live_q"][:T].astype(float)
        dq = quat_mul(lq[1:], quat_conj(lq[:-1]))  # the phone's turn in the frame over each step
        rests = phone == phone_state.RESTING
        u_in, known_in = np.zeros((T, 2)), np.zeros(T, bool)
        alpha, c = np.zeros_like(msgs.alpha), np.zeros(T)
        M_move = base["Aq_move_fwd"]
        M_plain = base["Aq_plain_fwd"]
        S_stand = base["S_stand"]
        q_to_u, re_to_u, d0_13 = base["q_to_u"], base["re_to_u"], base["d0_13"]
        re_move_dv = re_to_u[N_ST:]
        jump_states = states.V > along.MAX_DV * states.DT
        open_chime_st, close_chime_st, open_st = states.idx(OPEN_CHIME), states.idx(CLOSE_CHIME), states.idx(OPEN)
        P_R = emissions.P_REANCHOR
        u_buf, v_buf, plain_buf = np.empty(K * N), np.empty(K * N), np.empty(N)
        gate_chime = "chime" in use

        def _step_accel(t: int, al_t: np.ndarray, blind_t: np.ndarray, trk, r_trk, seen_ch: bool,
                        lb_next_base: np.ndarray, b_next_in: np.ndarray):
            h_t = bool(heard[t])
            ar_f = None
            ar_obs = None
            r_off = np.nan
            lb_next = lb_next_base
            b_next = b_next_in
            if r_trk is not None:
                if gate_chime and any_chime[t + 1] and not seen_ch:
                    seen_ch = True
                    r_trk.forget(1.0)
                if seen_ch and r_trk.delta is not None:
                    r_off = r_trk.delta
                    if use_ar_rumble:
                        obs = r_trk.ar_obs(rumble_x[t], rumble_x[t + 1])
                        if obs is not None:
                            ar_obs = obs
                            ar_f = emissions.ar1_rumble_factor(
                                obs[0], ar_u_dmu, obs[1], r_trk.ar_weight)[ar_inv]
                    else:
                        r_ll = r_trk.emit(rumble_x[t + 1])
                        if isinstance(r_ll, np.ndarray):
                            lb_next = lb_next_base + r_ll
                            b_next = np.exp(lb_next - lb_next.max())
            if not ok[t]:
                d_ar = Aq_csc.data * ar_f if ar_f is not None else None
                blind_next = blind_t
                al_next = al_t
                c_next = 1.0
                for cur, is_blind in ((blind_t, True), (al_t, False)):
                    plain_buf.fill(0.0)
                    if d_ar is not None:
                        _sparsetools.csr_matvec(N, N, Aq_csc.indptr, Aq_csc.indices, d_ar, cur, plain_buf)
                    else:
                        _sparsetools.csr_matvec(N, N, M_plain.indptr, M_plain.indices, M_plain.data, cur, plain_buf)
                    if h_t:
                        plain_buf[:] *= 1.0 - P_R
                        plain_buf[open_chime_st] += P_R * float(cur.sum())
                    nxt = plain_buf * b_next
                    if is_blind:
                        blind_next = nxt / nxt.sum()
                    else:
                        c_next = float(nxt.sum())
                        al_next = nxt / c_next
                if r_trk is not None:
                    if h_t:
                        r_trk.forget(P_R * float(al_t[jump_states].sum()) * float(b_next[open_chime_st]) / c_next)
                    if seen_ch:
                        r_trk.update(rumble_x[t + 1], al_next)
                return al_next, c_next, blind_next, trk, seen_ch, lb_next, b_next, None, ar_obs, r_off, None, None, None, None, np.nan
            if trk is None:
                trk = along.Live(dv_u / states.DT, acc[t], emissions.ACCEL_OUTLIER)
            before_u, before_known = trk.u
            v_t = float(al_t @ states.V)
            if ar_f is None:
                u_buf.fill(0.0)
                _sparsetools.csr_matvec(K * N, N, M_move.indptr, M_move.indices, M_move.data, al_t, u_buf)
                u_m = u_buf.reshape(K, N)
                v_buf.fill(0.0)
                _sparsetools.csr_matvec(K * N, N, M_move.indptr, M_move.indices, M_move.data, blind_t, v_buf)
                v_m = v_buf.reshape(K, N)
                b_st = b_next[:N_ST]
                u_st = al_t[:N_ST] @ S_stand
                v_st = blind_t[:N_ST] @ S_stand
                wm_st = u_st * b_st
                wb_st = v_st * b_st
                if not h_t:
                    wb_dv13 = v_m @ b_next
                    s_b = float(wb_dv13.sum()) + float(wb_st.sum())
                    blind_pre = v_m.sum(axis=0)
                    blind_pre[:N_ST] += v_st
                    blind_next = (blind_pre * b_next) / s_b
                    wm_dv13 = u_m @ b_next
                    s_m = float(wm_dv13.sum()) + float(wm_st.sum())
                    w_agree = np.zeros(D)
                    w_agree[q_to_u] = (wm_dv13 / s_m) * (wb_dv13 / s_b)
                    w_still = (float(wb_st[open_chime_st] + wb_st[close_chime_st])
                               + float(wb_st[open_st]) * (float(wm_st.sum()) / s_m)) / s_b
                else:
                    b_chime = float(b_next[open_chime_st])
                    wb_dv = np.zeros(D)
                    wb_dv[q_to_u] = (1.0 - P_R) * (v_m @ b_next)
                    wb_dv += (P_R * b_chime) * np.bincount(re_move_dv, blind_t[N_ST:], minlength=D)
                    wb_st_h = (1.0 - P_R) * wb_st
                    wb_st_h[open_chime_st] += P_R * float(blind_t[:N_ST].sum()) * b_chime
                    s_b = float(wb_dv.sum()) + float(wb_st_h.sum())
                    blind_pre = (1.0 - P_R) * v_m.sum(axis=0)
                    blind_pre[:N_ST] += (1.0 - P_R) * v_st
                    blind_pre[open_chime_st] += P_R * float(blind_t.sum())
                    blind_next = (blind_pre * b_next) / s_b
                    wm_dv = np.zeros(D)
                    wm_dv[q_to_u] = (1.0 - P_R) * (u_m @ b_next)
                    wm_dv += (P_R * b_chime) * np.bincount(re_move_dv, al_t[N_ST:], minlength=D)
                    wm_st_h = (1.0 - P_R) * wm_st
                    wm_st_h[open_chime_st] += P_R * float(al_t[:N_ST].sum()) * b_chime
                    s_m = float(wm_dv.sum()) + float(wm_st_h.sum())
                    w_agree = (wm_dv / s_m) * (wb_dv / s_b)
                    w_still = (float(wb_st_h[open_chime_st] + wb_st_h[close_chime_st])
                               + float(wb_st_h[open_st]) * (float(wm_st_h.sum()) / s_m)) / s_b
                f_all = trk.step((acc[t] + acc[t + 1]) * 0.5, turning[t], turn[t], v_t,
                                 w_agree, w_still, max(1.0 - float(w_agree.sum()) - w_still, 0.0),
                                 dq[t] if rests[t] and rests[t + 1] else None, all_dv=h_t)
                y_step = trk.y
                u_after, known_after = trk.u
                u_frame_after = trk.u_frame
                f13 = f_all[q_to_u]
                a_pre = f13 @ u_m
                a_pre[:N_ST] += f13[d0_13] * u_st
                if h_t:
                    f_re = f_all[re_to_u]
                    a_pre *= 1.0 - P_R
                    a_pre[open_chime_st] += P_R * float(al_t @ f_re)
                a = a_pre * b_next
                c_next = float(a.sum())
                al_next = a / c_next
                if h_t:
                    jump_mass = P_R * float(al_t[jump_states] @ f_re[jump_states]) * float(b_next[open_chime_st])
                    trk.forget(jump_mass / c_next)
            else:
                d_ar = Aq_csc.data * ar_f
                vb = blind_t[Aq_rows] * d_ar * b_next[Aq_cols]
                vm = al_t[Aq_rows] * d_ar * b_next[Aq_cols]
                wb_dv = np.bincount(Aq_dv_at[~is_st_tr], vb[~is_st_tr], minlength=D)
                wm_dv = np.bincount(Aq_dv_at[~is_st_tr], vm[~is_st_tr], minlength=D)
                wb_st = np.bincount(Aq_cols[is_st_tr], vb[is_st_tr], minlength=N_ST)
                wm_st = np.bincount(Aq_cols[is_st_tr], vm[is_st_tr], minlength=N_ST)
                if h_t:
                    b_chime = float(b_next[open_chime_st])
                    wb_dv = (1.0 - P_R) * wb_dv + (P_R * b_chime) * np.bincount(re_move_dv, blind_t[N_ST:], minlength=D)
                    wm_dv = (1.0 - P_R) * wm_dv + (P_R * b_chime) * np.bincount(re_move_dv, al_t[N_ST:], minlength=D)
                    wb_st = (1.0 - P_R) * wb_st
                    wb_st[open_chime_st] += P_R * float(blind_t[:N_ST].sum()) * b_chime
                    wm_st = (1.0 - P_R) * wm_st
                    wm_st[open_chime_st] += P_R * float(al_t[:N_ST].sum()) * b_chime
                s_b = float(wb_dv.sum()) + float(wb_st.sum())
                s_m = float(wm_dv.sum()) + float(wm_st.sum())
                w_agree = (wm_dv / s_m) * (wb_dv / s_b)
                w_still = (float(wb_st[open_chime_st] + wb_st[close_chime_st])
                           + float(wb_st[open_st]) * (float(wm_st.sum()) / s_m)) / s_b
                plain_buf.fill(0.0)
                _sparsetools.csr_matvec(N, N, Aq_csc.indptr, Aq_csc.indices, d_ar, blind_t, plain_buf)
                if h_t:
                    plain_buf[:] *= 1.0 - P_R
                    plain_buf[open_chime_st] += P_R * float(blind_t.sum())
                blind_next = (plain_buf * b_next) / s_b
                f_all = trk.step((acc[t] + acc[t + 1]) * 0.5, turning[t], turn[t], v_t,
                                 w_agree, w_still, max(1.0 - float(w_agree.sum()) - w_still, 0.0),
                                 dq[t] if rests[t] and rests[t + 1] else None, all_dv=h_t)
                y_step = trk.y
                u_after, known_after = trk.u
                u_frame_after = trk.u_frame
                d_full = d_ar * f_all[Aq_dv_at]
                plain_buf.fill(0.0)
                _sparsetools.csr_matvec(N, N, Aq_csc.indptr, Aq_csc.indices, d_full, al_t, plain_buf)
                if h_t:
                    f_re = f_all[re_to_u]
                    plain_buf[:] *= 1.0 - P_R
                    plain_buf[open_chime_st] += P_R * float(al_t @ f_re)
                a = plain_buf * b_next
                c_next = float(a.sum())
                al_next = a / c_next
                if h_t:
                    jump_mass = P_R * float(al_t[jump_states] @ f_re[jump_states]) * float(b_next[open_chime_st])
                    trk.forget(jump_mass / c_next)
            if r_trk is not None:
                if h_t:
                    r_trk.forget(P_R * float(al_t[jump_states] @ f_all[re_to_u][jump_states])
                                 * float(b_next[open_chime_st]) / c_next)
                if seen_ch:
                    r_trk.update(rumble_x[t + 1], al_next)
            yaw_c = -(float(y_step[0]) * float(before_u[1]) - float(y_step[1]) * float(before_u[0])) / v_t if (before_known and v_t > along.CROSS_MIN_V) else np.nan
            return al_next, c_next, blind_next, trk, seen_ch, lb_next, b_next, f_all, ar_obs, r_off, y_step, u_after, known_after, u_frame_after, yaw_c

        a = prior * b[0]
        c[0] = a.sum()
        alpha[0] = a / c[0]
        blind = alpha[0]
        seen_chime = False
        if r_tracker is not None:
            seen_chime = (not gate_chime) or bool(any_chime[0])
            if seen_chime:
                r_tracker.update(rumble_x[0], alpha[0])
        snaps = [None] * T if has_wheel else None
        if has_wheel:
            snaps[0] = (blind.copy(), None, None if r_tracker is None else r_tracker.copy(), seen_chime)
        for t in range(T - 1):
            (al_n, c_n, blind, tracker, seen_chime, lb_n, b_n, f_all, ar_obs, r_off,
             y_step, u_after, known_after, u_frame_after, _) = _step_accel(
                t, alpha[t], blind, tracker, r_tracker, seen_chime, log_b_base[t + 1], b[t + 1])
            alpha[t + 1], c[t + 1] = al_n, c_n
            if use_rumble:
                if np.isfinite(r_off):
                    rumble_offset_live[t + 1] = r_off
                if ar_obs is not None:
                    ar_y_live[t], ar_sd_live[t] = ar_obs
                elif not use_ar_rumble:
                    log_b_live[t + 1], b[t + 1] = lb_n, b_n
            if f_all is not None:
                live.factor[t] = f_all
                u_in[t], known_in[t] = (live.u[t - 1], live.known[t - 1]) if t else (0.0, False)
                live.y[t] = y_step
                live.u[t], live.known[t] = u_after, known_after
                live.u_frame[t] = u_frame_after
            if has_wheel:
                snaps[t + 1] = (blind.copy(), None if tracker is None else tracker.copy(),
                                None if r_tracker is None else r_tracker.copy(), seen_chime)
        msgs = hmm.Messages(None, alpha, c, float(np.log(c).sum() + log_b_live.max(axis=1).sum()), b=b)
        log_b_out = log_b_live
        ar_live_arg = (ar_dmu, ar_y_live, ar_sd_live, float(q_rmb["ar_weight"])) if use_ar_rumble else None
        trans = _Trans(base, heard_smooth, live.factor, ar=ar_live_arg)

        v_filt = alpha @ states.V
        ok_yc = known_in & (v_filt > along.CROSS_MIN_V)
        yaw_cross_filt[ok_yc] = -_across(live.y, u_in)[ok_yc] / v_filt[ok_yc]

        if has_wheel:
            def _run_pending_accel(t1: int) -> PendingWindow:
                s_end = t1 - WHEEL_LAG if t1 >= WHEEL_LAG else -1
                t_start = s_end + 1
                L = t1 - s_end
                al_p = np.empty((L, N))
                b_p = np.empty((L, N))
                f_p: list[np.ndarray | None] = [None] * L
                ar_p: list[tuple[float, float] | None] = [None] * L
                step_start = max(0, s_end)
                M_steps = t1 - step_start
                uf_p = np.full((M_steps, 3), np.nan)
                yc_p = np.full(M_steps, np.nan)
                if s_end < 0:
                    a0 = prior * b_prompt[0]
                    al_cur = a0 / a0.sum()
                    bl_cur = al_cur
                    trk_cur = None
                    r_cur = emissions.RumbleLive(q_rmb) if use_rumble else None
                    sc_cur = (not gate_chime) or bool(any_chime[0]) if r_cur is not None else False
                    if r_cur is not None and sc_cur:
                        r_cur.update(rumble_x[0], al_cur)
                    al_p[0] = al_cur
                    b_p[0] = b_prompt[0]
                    k0 = 1
                else:
                    al_cur = alpha[s_end]
                    bl_s, trk_s, r_s, sc_cur = snaps[s_end]
                    bl_cur = bl_s.copy()
                    trk_cur = None if trk_s is None else trk_s.copy()
                    r_cur = None if r_s is None else r_s.copy()
                    k0 = 0
                for k in range(k0, L):
                    st = t_start + k - 1
                    (al_cur, _, bl_cur, trk_cur, sc_cur, _, b_n, f_all, ar_obs, _,
                     _, _, _, uf_after, yc) = _step_accel(
                        st, al_cur, bl_cur, trk_cur, r_cur, sc_cur, log_b_prompt[st + 1], b_prompt[st + 1])
                    al_p[k] = al_cur
                    b_p[k] = b_n
                    f_p[k] = f_all
                    ar_p[k] = ar_obs
                    if uf_after is not None:
                        uf_p[st - step_start] = uf_after
                    yc_p[st - step_start] = yc
                def _bwd(y, k):
                    st = t_start + k - 1
                    return _bwd_one(base, bool(heard_smooth[st]), f_p[k], ar_u_dmu, ar_inv, ar_p[k], ar_w, y)
                return PendingWindow(s_end=s_end, alpha=al_p, b=b_p, bwd=_bwd,
                                     u_frame=uf_p, yaw_cross=yc_p, step_start=step_start)

            alpha_now = np.empty_like(alpha)
            for t in range(T):
                alpha_now[t] = _run_pending_accel(t).alpha[-1]
            pending_fn = _run_pending_accel
    elif use_rumble:
        # without accel, still run rumble's causal tracker so v_filt and gamma_upto stay causal
        N = states.N
        M_plain = base["Aq_plain_fwd"]
        open_chime_st = states.idx(OPEN_CHIME)
        jump_states = states.V > along.MAX_DV * states.DT
        P_R = emissions.P_REANCHOR
        b_base = np.exp(log_b_base - log_b_base.max(axis=1, keepdims=True))
        log_b_live = log_b_base.copy()
        b = b_base.copy()
        r_tracker = emissions.RumbleLive(q_rmb)
        rumble_offset_live = np.full(T, np.nan)
        ar_u_dmu = ar_inv = None
        ar_w = float(q_rmb["ar_weight"]) if use_ar_rumble else 0.0
        Aq_csc = base["Aq_csc"]
        if use_ar_rumble:
            ar_u_dmu, ar_inv = np.unique(np.round(ar_dmu, 5), return_inverse=True)
            ar_y_live = np.full(max(T - 1, 0), np.nan)
            ar_sd_live = np.full(max(T - 1, 0), float(q_rmb["ar_sd"]))
        alpha, c = np.zeros_like(msgs.alpha), np.zeros(T)
        plain_buf = np.empty(N)
        door_only = not has_speed_base
        gate_chime = "chime" in use

        def _step_rumble(t: int, al_t: np.ndarray, r_trk, seen_ch: bool,
                         lb_next_base: np.ndarray, b_next_in: np.ndarray):
            h_t = bool(heard[t])
            if gate_chime and any_chime[t + 1] and not seen_ch:
                seen_ch = True
                r_trk.forget(1.0)
            ar_f = None
            ar_obs = None
            r_off = np.nan
            lb_next = lb_next_base
            b_next = b_next_in
            if seen_ch and r_trk.delta is not None:
                r_off = r_trk.delta
                if use_ar_rumble:
                    obs = r_trk.ar_obs(rumble_x[t], rumble_x[t + 1])
                    if obs is not None:
                        ar_obs = obs
                        ar_f = emissions.ar1_rumble_factor(
                            obs[0], ar_u_dmu, obs[1], r_trk.ar_weight)[ar_inv]
                else:
                    r_ll = r_trk.emit(rumble_x[t + 1])
                    if isinstance(r_ll, np.ndarray):
                        lb_next = lb_next_base + r_ll
                        b_next = np.exp(lb_next - lb_next.max())
            plain_buf.fill(0.0)
            if ar_f is not None:
                _sparsetools.csr_matvec(N, N, Aq_csc.indptr, Aq_csc.indices, Aq_csc.data * ar_f, al_t, plain_buf)
            else:
                _sparsetools.csr_matvec(N, N, M_plain.indptr, M_plain.indices, M_plain.data, al_t, plain_buf)
            if h_t:
                plain_buf[:] *= 1.0 - P_R
                plain_buf[open_chime_st] += P_R * float(al_t.sum())
            a_n = plain_buf * b_next
            c_n = float(a_n.sum())
            al_n = a_n / c_n
            if h_t:
                r_trk.forget(P_R * float(al_t[jump_states].sum()) * float(b_next[open_chime_st]) / c_n)
            if seen_ch:
                r_trk.update(rumble_x[t + 1], al_n, door_only=door_only)
            return al_n, c_n, seen_ch, lb_next, b_next, ar_obs, r_off

        a = prior * b[0]
        c[0] = a.sum()
        alpha[0] = a / c[0]
        seen_chime = (not gate_chime) or bool(any_chime[0])
        if seen_chime:
            r_tracker.update(rumble_x[0], alpha[0], door_only=door_only)
        snaps = [None] * T if has_wheel else None
        if has_wheel:
            snaps[0] = (r_tracker.copy(), seen_chime)
        for t in range(T - 1):
            al_n, c_n, seen_chime, lb_n, b_n, ar_obs, r_off = _step_rumble(
                t, alpha[t], r_tracker, seen_chime, log_b_base[t + 1], b[t + 1])
            alpha[t + 1], c[t + 1] = al_n, c_n
            if np.isfinite(r_off):
                rumble_offset_live[t + 1] = r_off
            if ar_obs is not None:
                ar_y_live[t], ar_sd_live[t] = ar_obs
            elif not use_ar_rumble:
                log_b_live[t + 1], b[t + 1] = lb_n, b_n
            if has_wheel:
                snaps[t + 1] = (r_tracker.copy(), seen_chime)
        msgs = hmm.Messages(None, alpha, c, float(np.log(c).sum() + log_b_live.max(axis=1).sum()), b=b)
        log_b_out = log_b_live
        ar_live_arg = (ar_dmu, ar_y_live, ar_sd_live, float(q_rmb["ar_weight"])) if use_ar_rumble else None
        trans = _Trans(base, heard_smooth, ar=ar_live_arg)

        if has_wheel:
            def _run_pending_rumble(t1: int) -> PendingWindow:
                s_end = t1 - WHEEL_LAG if t1 >= WHEEL_LAG else -1
                t_start = s_end + 1
                L = t1 - s_end
                al_p = np.empty((L, N))
                b_p = np.empty((L, N))
                ar_p: list[tuple[float, float] | None] = [None] * L
                if s_end < 0:
                    a0 = prior * b_prompt[0]
                    al_cur = a0 / a0.sum()
                    r_cur = emissions.RumbleLive(q_rmb)
                    sc_cur = (not gate_chime) or bool(any_chime[0])
                    if sc_cur:
                        r_cur.update(rumble_x[0], al_cur, door_only=door_only)
                    al_p[0] = al_cur
                    b_p[0] = b_prompt[0]
                    k0 = 1
                else:
                    al_cur = alpha[s_end]
                    r_s, sc_cur = snaps[s_end]
                    r_cur = r_s.copy()
                    k0 = 0
                for k in range(k0, L):
                    st = t_start + k - 1
                    al_cur, _, sc_cur, _, b_n, ar_obs, _ = _step_rumble(
                        st, al_cur, r_cur, sc_cur, log_b_prompt[st + 1], b_prompt[st + 1])
                    al_p[k] = al_cur
                    b_p[k] = b_n
                    ar_p[k] = ar_obs
                def _bwd(y, k):
                    st = t_start + k - 1
                    return _bwd_one(base, bool(heard_smooth[st]), None, ar_u_dmu, ar_inv, ar_p[k], ar_w, y)
                return PendingWindow(s_end=s_end, alpha=al_p, b=b_p, bwd=_bwd)

            alpha_now = np.empty_like(alpha)
            for t in range(T):
                alpha_now[t] = _run_pending_rumble(t).alpha[-1]
            pending_fn = _run_pending_rumble
    elif has_wheel:
        N = states.N
        M_plain = base["Aq_plain_fwd"]
        open_chime_st = states.idx(OPEN_CHIME)
        P_R = emissions.P_REANCHOR
        plain_buf = np.empty(N)
        al_base = msgs.alpha

        def _run_pending_plain(t1: int) -> PendingWindow:
            s_end = t1 - WHEEL_LAG if t1 >= WHEEL_LAG else -1
            t_start = s_end + 1
            L = t1 - s_end
            al_p = np.empty((L, N))
            b_p = b_prompt[t_start:t1 + 1]
            if s_end < 0:
                a0 = prior * b_prompt[0]
                al_cur = a0 / a0.sum()
                al_p[0] = al_cur
                k0 = 1
            else:
                al_cur = al_base[s_end]
                k0 = 0
            for k in range(k0, L):
                st = t_start + k - 1
                plain_buf.fill(0.0)
                _sparsetools.csr_matvec(N, N, M_plain.indptr, M_plain.indices, M_plain.data, al_cur, plain_buf)
                if heard[st]:
                    plain_buf[:] *= 1.0 - P_R
                    plain_buf[open_chime_st] += P_R * float(al_cur.sum())
                a_n = plain_buf * b_prompt[st + 1]
                al_cur = a_n / a_n.sum()
                al_p[k] = al_cur
            def _bwd(y, k):
                st = t_start + k - 1
                return _bwd_one(base, bool(heard_smooth[st]), None, None, None, None, 0.0, y)
            return PendingWindow(s_end=s_end, alpha=al_p, b=b_p, bwd=_bwd)

        alpha_now = np.empty_like(al_base)
        for t in range(T):
            alpha_now[t] = _run_pending_plain(t).alpha[-1]
        pending_fn = _run_pending_plain
    alpha = msgs.alpha
    return Result(v=v, v_sd=np.sqrt(np.maximum(gamma @ states.V**2 - v**2, 0)), v_filt=alpha @ states.V,
                  mode_p=states.mode_probs(gamma), path_mode=states.MODE[path], path_v=states.V[path], path_regime=states.REGIME[path],
                  phone=phone, loglik=loglik, gamma=gamma, alpha=alpha, alpha_now=alpha_now, along=al, live=live,
                  yaw_cross=yaw_cross, yaw_cross_filt=yaw_cross_filt,
                  msgs=msgs, log_b=log_b_out, trans=trans, tone_ll=parts.get("tone"), wheel_ll=parts.get("wheel"),
                  rumble_offset=rumble_offset, rumble_offset_live=rumble_offset_live, _pending_fn=pending_fn)
