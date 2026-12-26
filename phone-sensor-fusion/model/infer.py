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

from features import motion, phone_state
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
        self.Aq_csc = base["Aq_csc"]
        self.Aq_dv_at = base["Aq_dv_at"]
        self.A_is_aq = base["A_is_aq"]
        self.re_to_u = base["re_to_u"]
        self.heard = heard
        self.factors = factors
        self.used = used
        self._buf = sparse.csc_array((self.A.data.copy(), self.A.indices, self.A.indptr), shape=self.A.shape)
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
        d = self.Aq_csc.data * af if af is not None else self.Aq_csc.data
        if has_f:
            d = d * self.factors[t][self.Aq_dv_at]
        out = np.zeros(N)
        _sparsetools.csr_matvec(N, N, self.Aq_csc.indptr, self.Aq_csc.indices, d, x, out)
        if self.heard[t]:
            out *= 1.0 - emissions.P_REANCHOR
            out[chime_st] += emissions.P_REANCHOR * (float(x @ self.factors[t][self.re_to_u]) if has_f else float(x.sum()))
        return out

    def bwd(self, y: np.ndarray, t: int) -> np.ndarray:
        has_f = self.factors is not None and (self.used is None or self.used[t])
        return _bwd_one(self._base, bool(self.heard[t]), self.factors[t] if has_f else None,
                        self._ar_factor(t), y)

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
    """Precompute the sparse CSC/CSR representations of A and A_quiet once per infer()."""
    N = states.N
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
    open_chime_st = states.idx(OPEN_CHIME)
    open_self_idx = int(np.flatnonzero((aq_rows == open_chime_st) & (aq_cols == open_chime_st))[0])
    with np.errstate(divide="ignore"):
        log_A, log_Aq = np.log(A.data), np.log(A_quiet.data)
    return {
        "A": A, "A_quiet": A_quiet, "dv_u": dv_u, "dv_at": dv_at, "log_A": log_A, "log_Aq": log_Aq,
        "Aq_csc": Aq_csc, "Aq_rows": aq_rows, "Aq_cols": aq_cols, "Aq_dv_at": Aq_dv_at,
        "Aq_T_perm": Aq_T_perm, "A_is_aq": A_quiet.data > 0,
        "Aq_plain_bwd": sparse.csr_array(Aq_dense),
        "re_to_u": np.searchsorted(dv_u, -states.V),
        "open_self_idx": open_self_idx,
    }


def _bwd_one(base: dict, heard_t: bool, f_all: np.ndarray | None,
             af: np.ndarray | None, y: np.ndarray) -> np.ndarray:
    """Single-step backward matvec matching `_Trans.bwd`."""
    N = states.N
    chime_st = states.idx(OPEN_CHIME)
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
    if heard_t:
        out *= 1.0 - emissions.P_REANCHOR
        if f_all is not None:
            out += (emissions.P_REANCHOR * float(y[chime_st])) * f_all[base["re_to_u"]]
        else:
            out += emissions.P_REANCHOR * float(y[chime_st])
    return out


def _first_chime_only(heard: np.ndarray, window_s: int = 20) -> np.ndarray:
    """Keep only the first door-open chime cluster (within `window_s` of the first heard open
    chime). In hindsight smoothing and `smooth_upto`, P_REANCHOR is only needed to override
    pre-boarding platform noise at boarding; allowing a cheap jump into OPEN_CHIME at later
    stops lets the smoother skip braking when the rider gets up early."""
    out = np.zeros_like(heard)
    nz = np.flatnonzero(heard)
    if len(nz):
        out[nz[nz <= nz[0] + window_s]] = True
    return out


def _cov_array(f: dict, key: str, T: int) -> np.ndarray:
    if key in f:
        return f[key][:T].astype(float)
    return np.zeros((T, 3, 3), dtype=float)


def infer(p: dict, f: dict, use=emissions.ALL) -> Result:
    phone = phone_state.classify(f)
    T = len(phone)
    parts: dict = {}
    q_rmb = p["level"]["rumble"]
    use_rumble = "rumble" in use and bool(q_rmb)
    ar_phi = float(q_rmb.get("ar_phi", 0.0)) if use_rumble else 0.0
    use_ar_rumble = use_rumble and ar_phi > 0.0
    base_use = tuple(m for m in use if m != "rumble")
    has_speed_base = any(m in base_use for m in ("tone", "wheel", "vib"))
    log_b_base = emissions.log_emissions(p, f, phone, base_use, parts=parts)
    base = _prep_transitions(p)
    dv_u = base["dv_u"]
    gate_chime = "chime" in use
    heard = np.zeros(T, bool)  # [t]: the step t -> t + 1 may re-anchor (online filter)
    if gate_chime:
        heard[:-1] = f["open_chime"][1:T] >= CHIME_EDGES[0]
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
        if use_ar_rumble:
            lb = log_b_base.copy()
            lb[:1] += emissions.rumble_ll(q_rmb, rumble_x[:1], off)
            ar_y = (rumble_x[1:] - off) - ar_phi * (rumble_x[:-1] - off)
            return lb, (ar_dmu, ar_y, float(q_rmb["ar_sd"]), ar_w)
        return log_b_base + emissions.rumble_ll(q_rmb, rumble_x, off), None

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
                return _bwd_one(base, bool(heard_smooth[st]), None, af, y)

            return PendingWindow(s_end=s_end, alpha=al_p, b=b_p, bwd=_bwd)

        al_now = np.empty_like(alpha_base)
        for t in range(T):
            al_now[t] = _run(t).alpha[-1]
        return _run, al_now

    if use_rumble:
        N = states.N
        open_chime_st = states.idx(OPEN_CHIME)
        open_self_idx = base["open_self_idx"]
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

        def _step_rumble(t: int, al_t: np.ndarray, r_trk, seen_door: bool, left_first_door: bool, q_jump: float,
                         lb_next_base: np.ndarray, b_next_in: np.ndarray):
            h_t = bool(heard[t])
            ar_f = None
            ar_obs = None
            r_off = np.nan
            lb_next = lb_next_base
            b_next = b_next_in
            if seen_door and r_trk.delta is not None:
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
            d_ar = Aq_csc.data if ar_f is None else Aq_csc.data * ar_f
            plain_buf.fill(0.0)
            _sparsetools.csr_matvec(N, N, Aq_csc.indptr, Aq_csc.indices, d_ar, al_t, plain_buf)
            if h_t:
                plain_buf[:] *= 1.0 - P_R
                plain_buf[open_chime_st] += P_R * float(al_t.sum())
            a_n = plain_buf * b_next
            c_n = float(a_n.sum())
            al_n = a_n / c_n
            # Track posterior mass in OPEN_CHIME whose visit originated from a P_REANCHOR jump
            q_stay = q_jump * float(d_ar[open_self_idx]) * (1.0 - P_R if h_t else 1.0)
            q_new = P_R * float(al_t[jump_states].sum()) if h_t else 0.0
            q_jump = (q_stay + q_new) * float(b_next[open_chime_st]) / c_n
            if q_jump > 0.5:
                if not left_first_door:
                    r_trk.forget(1.0)
                q_jump = 0.0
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
        q_jump = 0.0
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
                return r0, sd0, False, 0.0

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
        P_R = emissions.P_REANCHOR
        plain_buf = np.empty(N)

        def _step_plain(st, al_cur, state, lb_n, b_n):
            plain_buf.fill(0.0)
            _sparsetools.csr_matvec(N, N, Aq_csc.indptr, Aq_csc.indices, Aq_csc.data, al_cur, plain_buf)
            if heard[st]:
                plain_buf[:] *= 1.0 - P_R
                plain_buf[open_chime_st] += P_R * float(al_cur.sum())
            a_n = plain_buf * b_n
            return a_n / a_n.sum(), None, b_n, None

        pending_fn, alpha_now = _build_pending(
            msgs.alpha, lambda _: None, lambda _: None, _step_plain)

    alpha = msgs.alpha
    return Result(v=v, v_sd=np.sqrt(np.maximum(gamma @ states.V**2 - v**2, 0)), v_filt=alpha @ states.V,
                  mode_p=states.mode_probs(gamma), path_mode=states.MODE[path], path_v=states.V[path], path_regime=states.REGIME[path],
                  phone=phone, loglik=loglik, gamma=gamma, alpha=alpha, alpha_now=alpha_now, along=None, live=None,
                  yaw_cross=yaw_cross, yaw_cross_filt=yaw_cross_filt,
                  msgs=msgs, log_b=log_b_out, trans=trans, tone_ll=parts.get("tone"), wheel_ll=parts.get("wheel"),
                  rumble_offset=rumble_offset, rumble_offset_live=rumble_offset_live, _pending_fn=pending_fn)


def _infer_with_accel(f, phone, T, parts, log_b_base, b_base, log_b_prompt, b_prompt, base,
                      has_wheel, gate_chime, heard, heard_smooth, prior,
                      q_rmb, use_rumble, use_ar_rumble, rumble_x, ar_dmu, ar_u_dmu, ar_inv, ar_w,
                      rumble_inputs) -> Result:
    dv_u = base["dv_u"]
    dv_rate = dv_u / states.DT
    Aq_csc, Aq_dv_at = base["Aq_csc"], base["Aq_dv_at"]
    re_to_u = base["re_to_u"]
    open_self_idx = base["open_self_idx"]
    N, N_ST = states.N, states.N_STOPPED
    open_chime_st = states.idx(OPEN_CHIME)
    door_states = list(emissions.DOOR_STATES)
    jump_states = states.V > along.MAX_DV * states.DT
    P_R = emissions.P_REANCHOR
    plain_buf = np.empty(N)

    ok = f["live_ok"][:T]
    acc = f["acc_live"][:T].astype(float)
    lq = f["live_q"][:T].astype(float)
    dq = quat_mul(lq[1:], quat_conj(lq[:-1])) if T > 1 else np.empty((0, 4))
    turn = along.turned(lq)
    turning_1s = 10.0 ** f["gyro_rms"][:T].astype(float)
    turning = np.maximum(turning_1s, np.r_[turning_1s[1:], turning_1s[-1:]]) if T else turning_1s
    C3_a = _cov_array(f, "sway_cov_live", T)
    C3_g = _cov_array(f, "roll_cov_live", T)
    if gate_chime:
        open_ch_2s, close_ch_2s, cc_any = along.chime_flags(
            f["open_chime"][:T], f["close_chime"][:T], CHIME_EDGES[0])
    else:
        open_ch_2s = close_ch_2s = cc_any = np.zeros(T, bool)

    log_b_live = log_b_base.copy()
    b = b_base.copy()
    r_trk = emissions.RumbleLive(q_rmb) if use_rumble else None
    rumble_offset_live = np.full(T, np.nan) if use_rumble else None
    ar_y_live = np.full(max(T - 1, 0), np.nan) if use_ar_rumble else None
    ar_sd_live = np.full(max(T - 1, 0), float(q_rmb["ar_sd"])) if use_ar_rumble else None

    def _step_one(t: int, al_t: np.ndarray, cal: along.Live | None, r_cur, seen_door: bool,
                  left_first_door: bool, q_jump: float, lb_n_base: np.ndarray, b_n_in: np.ndarray):
        h_t = bool(heard[t])
        ar_f = ar_obs = None
        r_off = np.nan
        lb_n, b_n = lb_n_base, b_n_in
        if r_cur is not None and seen_door and r_cur.delta is not None:
            r_off = r_cur.delta
            if use_ar_rumble:
                obs = r_cur.ar_obs(rumble_x[t], rumble_x[t + 1])
                if obs is not None:
                    ar_obs = obs
                    ar_f = emissions.ar1_rumble_factor(obs[0], ar_u_dmu, obs[1], r_cur.ar_weight)[ar_inv]
            else:
                r_ll = r_cur.emit(rumble_x[t + 1])
                if isinstance(r_ll, np.ndarray):
                    lb_n = lb_n_base + r_ll
                    b_n = np.exp(lb_n - lb_n.max())

        f_all = None
        locked = False
        uf = np.full(3, np.nan)
        unem_f = np.full(3, np.nan)
        yc = np.nan
        v_t = float(al_t @ states.V)
        p_mov = float(al_t[N_ST:].sum())
        cur_is_stop = False
        if ok[t]:
            if cal is None:
                cal = along.Live(dv_rate, acc[t], emissions.ACCEL_OUTLIER)
            f_all, yc_num = cal.step(
                t, (acc[t] + acc[t + 1]) * 0.5, acc[t],
                C3_a[t], C3_g[t], float(turning[t]), float(turn[t]),
                int(phone[t]), int(phone[t - 1]) if t > 0 else int(phone[t]),
                dq[t - 1] if t > 0 else None, bool(open_ch_2s[t]), bool(close_ch_2s[t]), bool(cc_any[t]),
                bool(seen_door), v_t, p_mov, all_dv=h_t,
            )
            locked = cal.locked
            cur_is_stop = cal.is_stop
            uf = cal.u_frame
            unem_f = cal.u_nem_frame
            if locked and v_t > along.CROSS_MIN_V and np.isfinite(yc_num):
                yc = yc_num / v_t

        d_base = Aq_csc.data if ar_f is None else Aq_csc.data * ar_f
        al_no_acc = None
        if (cal is not None and (not cur_is_stop) and turning[t] < along.CALM_TURNING
                and locked and float(al_t[_FAST_MASK].sum()) >= 0.9):
            plain_buf.fill(0.0)
            _sparsetools.csr_matvec(N, N, Aq_csc.indptr, Aq_csc.indices, d_base, al_t, plain_buf)
            if h_t:
                plain_buf[:] *= 1.0 - P_R
                plain_buf[open_chime_st] += P_R * float(al_t.sum())
            a_na = plain_buf * b_n
            s_na = float(a_na.sum())
            if s_na > 0.0:
                al_no_acc = a_na / s_na

        d_full = d_base if f_all is None else d_base * f_all[Aq_dv_at]
        plain_buf.fill(0.0)
        _sparsetools.csr_matvec(N, N, Aq_csc.indptr, Aq_csc.indices, d_full, al_t, plain_buf)
        if h_t:
            plain_buf[:] *= 1.0 - P_R
            if f_all is not None:
                plain_buf[open_chime_st] += P_R * float(al_t @ f_all[re_to_u])
            else:
                plain_buf[open_chime_st] += P_R * float(al_t.sum())

        a_n = plain_buf * b_n
        c_n = float(a_n.sum())
        al_n = a_n / c_n

        # Exact posterior mass in OPEN_CHIME whose current visit originated from a P_REANCHOR jump
        # (handles multi-second re-anchors where P_REANCHOR seeds OPEN_CHIME on frame 1 and
        # OPEN_CHIME -> OPEN_CHIME amplifies it to ~1 over frames 2-3).
        q_stay = q_jump * float(d_full[open_self_idx]) * (1.0 - P_R if h_t else 1.0)
        if h_t:
            q_new = P_R * (float(al_t[jump_states] @ f_all[re_to_u][jump_states])
                           if f_all is not None else float(al_t[jump_states].sum()))
        else:
            q_new = 0.0
        q_jump = (q_stay + q_new) * float(b_n[open_chime_st]) / c_n
        if q_jump > 0.5:
            if cal is not None and cal.n_chime_stops <= 1:
                cal.reset_for_boarding()
            if r_cur is not None and not left_first_door:
                r_cur.forget(1.0)
            q_jump = 0.0

        if cal is not None:
            cal.update_cruise(al_t, al_no_acc, b_n, float(turning[t]), _FAST_MASK, states.V, N_ST)

        p_door = float(al_n[door_states].sum())
        if not seen_door and p_door > 0.8:
            seen_door = True
        elif seen_door and not left_first_door and p_door < 0.2:
            left_first_door = True
        if r_cur is not None and seen_door:
            r_cur.update(rumble_x[t + 1], al_n, handled=bool(phone[t + 1] == phone_state.HANDLED))
        return (al_n, c_n, cal, seen_door, left_first_door, q_jump,
                lb_n, b_n, f_all, locked, ar_obs, r_off, uf, unem_f, yc, cur_is_stop)

    # 1. Online causal forward pass
    cal: along.Live | None = None
    alpha = np.zeros((T, N))
    c = np.zeros(T)
    a0 = prior * b[0]
    c[0] = float(a0.sum())
    alpha[0] = a0 / c[0]
    seen_door = (not gate_chime) or (float(alpha[0, door_states].sum()) > 0.8)
    left_first_door = False
    q_jump = 0.0
    if r_trk is not None and seen_door:
        r_trk.update(rumble_x[0], alpha[0], handled=bool(phone[0] == phone_state.HANDLED))

    D = len(dv_u)
    live = along.LiveTrace(np.ones((T, D)), np.zeros((T, 2)), np.zeros(T, bool),
                           np.zeros((T, 2)), np.full((T, 3), np.nan))
    yaw_cross_filt = np.full(T, np.nan)
    is_stop_live = np.zeros(T, bool)
    u_nem_live = np.full((T, 3), np.nan)
    snaps = [None] * T if has_wheel else None
    if snaps is not None:
        snaps[0] = (None, None if r_trk is None else r_trk.copy(), seen_door, left_first_door, q_jump)

    for t in range(T - 1):
        (al_n, c_n, cal, seen_door, left_first_door, q_jump, lb_n, b_n, f_all, locked, ar_obs, r_off,
         uf, unem_f, yc, cur_stp) = _step_one(
            t, alpha[t], cal, r_trk, seen_door, left_first_door, q_jump, log_b_base[t + 1], b[t + 1])
        alpha[t + 1], c[t + 1] = al_n, c_n
        is_stop_live[t] = cur_stp
        if np.isfinite(unem_f[0]):
            u_nem_live[t] = unem_f
        if use_rumble:
            if np.isfinite(r_off):
                rumble_offset_live[t + 1] = r_off
            if ar_obs is not None:
                ar_y_live[t], ar_sd_live[t] = ar_obs
            elif not use_ar_rumble:
                log_b_live[t + 1], b[t + 1] = lb_n, b_n
        if cal is not None:
            live.u[t], _ = cal.u
            live.y[t] = cal.y
        if np.isfinite(uf[0]):
            live.u_frame[t] = uf
        if f_all is not None:
            live.factor[t] = f_all
        if locked:
            live.known[t] = True
            yaw_cross_filt[t] = yc
        if snaps is not None:
            snaps[t + 1] = (None if cal is None else cal.copy(),
                            None if r_trk is None else r_trk.copy(), seen_door, left_first_door, q_jump)

    msgs_live = hmm.Messages(None, alpha, c, float(np.log(c).sum() + log_b_live.max(axis=1).sum()), b=b)
    ar_live_arg = (ar_dmu, ar_y_live, ar_sd_live, ar_w) if use_ar_rumble else None
    trans_live = _Trans(base, heard_smooth, live.factor, ar=ar_live_arg)

    # 2. Wheel-lag pending tail (for `alpha_now`) and causal stop-time prefix re-projection (`pending_at`)
    def _run_pending_std(t1: int):
        s_end = t1 - WHEEL_LAG if t1 >= WHEEL_LAG else -1
        t_start = s_end + 1
        L = t1 - s_end
        al_p, b_p = np.empty((L, N)), np.empty((L, N))
        f_p: list[np.ndarray | None] = [None] * L
        ar_p: list[tuple[float, float] | None] = [None] * L
        step_start = max(0, s_end)
        M_tail = t1 - step_start
        uf_p = np.full((M_tail, 3), np.nan)
        unem_p = np.full((M_tail, 3), np.nan)
        stp_p = np.zeros(M_tail, bool)
        yc_p = np.full(M_tail, np.nan)
        if s_end < 0:
            a0p = prior * b_prompt[0]
            al_cur = a0p / a0p.sum()
            r0 = emissions.RumbleLive(q_rmb) if use_rumble else None
            sd_p = (not gate_chime) or (float(al_cur[door_states].sum()) > 0.8)
            lfd_p = False
            qj_p = 0.0
            if r0 is not None and sd_p:
                r0.update(rumble_x[0], al_cur, handled=bool(phone[0] == phone_state.HANDLED))
            cal_c = None
            al_p[0], b_p[0] = al_cur, b_prompt[0]
            k0 = 1
        else:
            al_cur = alpha[s_end]
            cal_s, r_s, sd_p, lfd_p, qj_p = snaps[s_end]
            cal_c = None if cal_s is None else cal_s.copy()
            r0 = None if r_s is None else r_s.copy()
            k0 = 0
        for k in range(k0, L):
            st = t_start + k - 1
            (al_cur, _, cal_c, sd_p, lfd_p, qj_p, _, b_out, f_all, _, ar_obs, _,
             uf, unem_f, yc, cur_stp) = _step_one(
                st, al_cur, cal_c, r0, sd_p, lfd_p, qj_p, log_b_prompt[st + 1], b_prompt[st + 1])
            al_p[k], b_p[k], f_p[k], ar_p[k] = al_cur, b_out, f_all, ar_obs
            idx = st - step_start
            uf_p[idx] = uf
            unem_p[idx] = unem_f
            stp_p[idx] = cur_stp
            yc_p[idx] = yc

        def _bwd(y, k):
            st = t_start + k - 1
            obs = ar_p[k]
            af = (emissions.ar1_rumble_factor(obs[0], ar_u_dmu, obs[1], ar_w)[ar_inv]
                  if obs is not None and ar_u_dmu is not None else None)
            return _bwd_one(base, bool(heard_smooth[st]), f_p[k], af, y)

        pw = PendingWindow(s_end=s_end, alpha=al_p, b=b_p, bwd=_bwd,
                           u_frame=uf_p, yaw_cross=yc_p, step_start=step_start)
        return pw, ar_p, stp_p, unem_p

    alpha_now = None
    if has_wheel:
        alpha_now = np.empty_like(alpha)
        for t in range(T):
            alpha_now[t] = _run_pending_std(t)[0].alpha[-1]

    def _run_pending_reproj(t1: int) -> PendingWindow | None:
        """Strictly-causal prefix re-projection over [0..t1], called at detected stops."""
        if has_wheel:
            pw_tail, ar_tail, stp_tail, unem_tail = _run_pending_std(t1)
        else:
            pw_tail = ar_tail = stp_tail = unem_tail = None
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
        if has_wheel and pw_tail is not None:
            n_set = max(0, pw_tail.s_end + 1)
            if n_set > 0:
                al_s = alpha[:n_set]
                v_p[:n_set] = al_s @ states.V
                sd_p[:n_set] = np.sqrt(np.maximum(al_s @ (states.V ** 2) - v_p[:n_set] ** 2, 0.0))
                pmov_p[:n_set] = al_s[:, _MOV_MASK].sum(axis=1)
            al_t_p = pw_tail.alpha
            v_p[n_set:] = al_t_p @ states.V
            sd_p[n_set:] = np.sqrt(np.maximum(al_t_p @ (states.V ** 2) - v_p[n_set:] ** 2, 0.0))
            pmov_p[n_set:] = al_t_p[:, _MOV_MASK].sum(axis=1)
        else:
            al_s = alpha[:L_all]
            v_p[:] = al_s @ states.V
            sd_p[:] = np.sqrt(np.maximum(al_s @ (states.V ** 2) - v_p ** 2, 0.0))
            pmov_p[:] = al_s[:, _MOV_MASK].sum(axis=1)

        ok_p = ok[:L_all]
        a_sm_p, sd_sm_p, u3_signed, lat_a_p = along.smooth_along(
            acc[:L_all], turning_1s[:L_all], turning[:t1], turn[:t1], stp_p, u3_fill,
            v_p, sd_p, pmov_p, ok=ok_p,
            sign_threshold=0.0 if not has_signed else -2.0,
            per_leg_flip=False,
        )
        fac_p = emissions.accel_factor(a_sm_p[:, None], sd_sm_p[:, None], dv_u[None, :])
        ok_step = ok_p[:-1] & ok_p[1:]
        if not ok_step.all():
            fac_p[~ok_step] = 1.0

        b_all_p = np.empty((L_all, N))
        ar_all_p: list[tuple[float, float] | None] = [None] * L_all
        if has_wheel and pw_tail is not None:
            n_set = max(0, pw_tail.s_end + 1)
            if n_set > 0:
                b_all_p[:n_set] = b[:n_set]
            b_all_p[n_set:] = pw_tail.b
            if use_ar_rumble:
                for st in range(max(0, n_set - 1)):
                    if np.isfinite(ar_y_live[st]):
                        ar_all_p[st + 1] = (float(ar_y_live[st]), float(ar_sd_live[st]))
                for k in range(len(ar_tail)):
                    st_frame = n_set + k
                    if st_frame > 0 and ar_tail[k] is not None:
                        ar_all_p[st_frame] = ar_tail[k]
        else:
            b_all_p[:] = b[:L_all]
            if use_ar_rumble:
                for st in range(t1):
                    if np.isfinite(ar_y_live[st]):
                        ar_all_p[st + 1] = (float(ar_y_live[st]), float(ar_sd_live[st]))

        al_out = np.empty((L_all, N))
        a0_r = prior * b_all_p[0]
        al_out[0] = a0_r / float(a0_r.sum())
        buf = np.empty(N)
        for st in range(t1):
            obs = ar_all_p[st + 1]
            af = (emissions.ar1_rumble_factor(obs[0], ar_u_dmu, obs[1], ar_w)[ar_inv]
                  if obs is not None and ar_u_dmu is not None else None)
            d_st = Aq_csc.data if af is None else Aq_csc.data * af
            if ok_step[st]:
                d_st = d_st * fac_p[st][Aq_dv_at]
            buf.fill(0.0)
            _sparsetools.csr_matvec(N, N, Aq_csc.indptr, Aq_csc.indices, d_st, al_out[st], buf)
            if heard_smooth[st]:
                buf[:] *= 1.0 - P_R
                if ok_step[st]:
                    buf[open_chime_st] += P_R * float(al_out[st] @ fac_p[st][re_to_u])
                else:
                    buf[open_chime_st] += P_R * float(al_out[st].sum())
            an = buf * b_all_p[st + 1]
            al_out[st + 1] = an / float(an.sum())

        v_out_p = al_out[:-1] @ states.V
        yc_out = np.full(t1, np.nan)
        ok_yc_p = ok_step & (v_out_p > along.CROSS_MIN_V)
        yc_out[ok_yc_p] = lat_a_p[ok_yc_p] / v_out_p[ok_yc_p]

        def _bwd_reproj(y, k):
            st = k - 1
            obs = ar_all_p[k]
            af = (emissions.ar1_rumble_factor(obs[0], ar_u_dmu, obs[1], ar_w)[ar_inv]
                  if obs is not None and ar_u_dmu is not None else None)
            fp = fac_p[st] if ok_step[st] else None
            return _bwd_one(base, bool(heard_smooth[st]), fp, af, y)

        return PendingWindow(
            s_end=-1, alpha=al_out, b=b_all_p, bwd=_bwd_reproj,
            u_frame=u3_signed, yaw_cross=yc_out, step_start=0,
        )

    # 3. Hindsight 1-pass smoother in the offline gyro frame (`acc_frame`, `frame_q`)
    acc_off = f["acc_frame"][:T].astype(float)
    fq = f["frame_q"][:T].astype(float)
    dq_off = quat_mul(fq[1:], quat_conj(fq[:-1])) if T > 1 else np.empty((0, 4))
    turn_off = along.turned(fq)
    C3_a_off = _cov_array(f, "sway_cov_frame", T)
    C3_g_off = _cov_array(f, "roll_cov_frame", T)
    hz = motion.horizontal(f)
    e1_h, e2_h = hz["e1"][:T], hz["e2"][:T]

    is_stop_off = np.zeros(T, bool)
    u3_off = np.full((T, 3), np.nan)
    u_nem_off = np.full((T, 3), np.nan)
    v_f = alpha @ states.V
    p_mov_f = alpha[:, N_ST:].sum(axis=1)
    cal_off = along.Live(dv_rate, acc_off[0], emissions.ACCEL_OUTLIER) if T > 0 else None
    seen_door_off = not gate_chime
    for t in range(T - 1):
        if not seen_door_off and float(alpha[t, door_states].sum()) > 0.8:
            seen_door_off = True
        cal_off.step(
            t, (acc_off[t] + acc_off[t + 1]) * 0.5, acc_off[t],
            C3_a_off[t], C3_g_off[t], float(turning[t]), float(turn_off[t]),
            int(phone[t]), int(phone[t - 1]) if t > 0 else int(phone[t]),
            dq_off[t - 1] if t > 0 else None, bool(open_ch_2s[t]), bool(close_ch_2s[t]), bool(cc_any[t]),
            seen_door_off, float(v_f[t]), float(p_mov_f[t]), all_dv=False,
        )
        is_stop_off[t] = cal_off.is_stop
        if cal_off.u_nem is not None:
            u_nem_off[t] = cal_off.u_nem_frame
        if cal_off.u_nem is not None and abs(cal_off.s_score) > 0.3:
            u_c = cal_off.u_nem if cal_off.s_score > 0.0 else -cal_off.u_nem
            u3_off[t] = u_c[0] * cal_off.e1 + u_c[1] * cal_off.e2
        elif math.hypot(float(cal_off.early_vec[0]), float(cal_off.early_vec[1])) > 0.6:
            ev = cal_off.early_vec / math.hypot(float(cal_off.early_vec[0]), float(cal_off.early_vec[1]))
            u3_off[t] = ev[0] * cal_off.e1 + ev[1] * cal_off.e2

    has_u_off = bool(np.isfinite(u3_off[:, 0]).any())
    if not has_u_off:
        vu_off = np.isfinite(u_nem_off[:, 0])
        if vu_off.any():
            u3_off[vu_off] = u_nem_off[vu_off]
            has_u_off = True

    yaw_cross = np.full(T, np.nan)
    if has_u_off and T > 1:
        u3_off = along.fill_heading_3d(u3_off, phone, dq_off)
        sd_f = np.sqrt(np.maximum(alpha @ (states.V ** 2) - v_f ** 2, 0.0))
        p_mov_s = alpha[:, _MOV_MASK].sum(axis=1)
        a_smooth, sd_smooth, u3_off, lat_a = along.smooth_along(
            acc_off, turning_1s, turning, turn_off, is_stop_off, u3_off,
            v_f, sd_f, p_mov_s,
            sign_threshold=0.0, per_leg_flip=True, up_override=np.cross(e1_h, e2_h),
        )
        used_smooth = np.ones(T, bool)
        used_smooth[-1] = False
        factors_smooth = emissions.accel_factor(a_smooth[:, None], sd_smooth[:, None], dv_u[None, :])
        u2_h = np.stack([(u3_off * e1_h).sum(axis=1), (u3_off * e2_h).sum(axis=1)], axis=1)
        u2_norm = np.linalg.norm(u2_h, axis=1, keepdims=True)
        u2_h = np.where(u2_norm > 0.1, u2_h / np.maximum(u2_norm, 1e-9), np.array([[1.0, 0.0]]))
    else:
        a_smooth = np.zeros(T)
        sd_smooth = np.hypot(along.ACCEL_SD, along.ACCEL_SD_PER_RAD_S * turning)
        used_smooth = np.zeros(T, bool)
        factors_smooth = None
        u2_h = np.tile([1.0, 0.0], (T, 1))
        lat_a = np.full(T, np.nan)

    al_obj = along.Along(a=a_smooth, sd=sd_smooth, used=used_smooth, u=u2_h,
                         zero=np.zeros((T, 2)), gain=used_smooth.astype(float))

    rumble_offset = None
    log_b_smooth, ar_smooth_arg = log_b_base, None
    if use_rumble:
        rumble_offset = emissions.estimate_rumble_offset(q_rmb, rumble_x, alpha)
        log_b_smooth, ar_smooth_arg = rumble_inputs(rumble_offset)

    trans_s = _Trans(base, heard_smooth, factors_smooth, used_smooth, ar=ar_smooth_arg)
    msgs_s = hmm.messages(log_b_smooth, trans_s, prior)
    path_s = hmm.viterbi(log_b_smooth, trans_s, prior)
    v_s = msgs_s.gamma @ states.V

    ok_yc = used_smooth & (v_s > along.CROSS_MIN_V)
    if ok_yc.any():
        yaw_cross[ok_yc] = lat_a[ok_yc] / v_s[ok_yc]

    return Result(
        v=v_s, v_sd=np.sqrt(np.maximum(msgs_s.gamma @ (states.V ** 2) - v_s ** 2, 0.0)),
        v_filt=v_f, mode_p=states.mode_probs(msgs_s.gamma),
        path_mode=states.MODE[path_s], path_v=states.V[path_s], path_regime=states.REGIME[path_s],
        phone=phone, loglik=msgs_s.loglik, gamma=msgs_s.gamma, alpha=alpha, alpha_now=alpha_now,
        along=al_obj, live=live, yaw_cross=yaw_cross, yaw_cross_filt=yaw_cross_filt,
        msgs=msgs_live, log_b=log_b_live, trans=trans_live,
        tone_ll=parts.get("tone"), wheel_ll=parts.get("wheel"),
        rumble_offset=rumble_offset, rumble_offset_live=rumble_offset_live,
        _pending_fn=cache(_run_pending_reproj),
    )
