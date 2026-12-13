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


@dataclass
class Result:
    v: np.ndarray  # [T] posterior mean speed (smoothed), m/s
    v_sd: np.ndarray  # [T] posterior sd of speed
    v_filt: np.ndarray  # [T] filtered (causal) mean speed
    mode_p: np.ndarray  # [T, 6] smoothed mode probabilities (labels.frames order)
    path_mode: np.ndarray  # [T] Viterbi mode
    path_v: np.ndarray  # [T] Viterbi speed
    path_regime: np.ndarray  # [T] Viterbi regime (states.REGIMES), -1 standing
    phone: np.ndarray  # [T, 3] P(phone resting / held / handled), filtered
    loglik: float
    gamma: np.ndarray = None  # [T, N] smoothed state posteriors (states.py order)
    alpha: np.ndarray = None  # [T, N] filtered state posteriors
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

    @property
    def mode_p_filt(self) -> np.ndarray:
        """[T, 6] filtered mode probabilities."""
        return states.mode_probs(self.alpha)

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


def infer(p: dict, f: dict, use=emissions.ALL) -> Result:
    phone = phone_state.apply(p["phone"], f)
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
    heard = np.zeros(len(f["open_chime"]), bool)  # [t]: the step t -> t + 1 may re-anchor
    any_chime = np.zeros(len(f["open_chime"]), bool)
    if "chime" in use:
        heard[:-1] = f["open_chime"][1:] >= CHIME_EDGES[0]
        any_chime = (f["open_chime"] >= CHIME_EDGES[0]) | (f["close_chime"] >= CHIME_EDGES[0])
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

    trans = _Trans(base, heard)
    msgs = hmm.messages(log_b, trans, prior)
    gamma, loglik = msgs.gamma, msgs.loglik
    if use_rumble:
        # Estimate rumble offset and run a rumble-informed pass BEFORE along.estimate() so
        # the first accelerometer fit doesn't absorb slow-leg errors when vib is absent.
        rumble_offset = emissions.estimate_rumble_offset(q_rmb, rumble_x, gamma, door_only=not has_speed_base)
        if rumble_offset is not None:
            log_b, ar_arg = _rumble_inputs(rumble_offset)
            trans = _Trans(base, heard, ar=ar_arg)
            msgs = hmm.messages(log_b, trans, prior)
            gamma, loglik = msgs.gamma, msgs.loglik
    hz = None
    if "accel" in use:
        hz = motion.horizontal(f)
        h, turning = along.steps(hz["h"][:T], 10.0 ** f["gyro_rms"][:T].astype(float))
        turn = along.turned(f["frame_q"][:T])
    if "accel" in use or use_rumble:
        for _ in range(N_REFINE):
            ar_arg = None
            if use_rumble:
                rumble_offset = emissions.estimate_rumble_offset(q_rmb, rumble_x, gamma)
                log_b, ar_arg = _rumble_inputs(rumble_offset)
            factors = None
            if "accel" in use:
                dv = np.r_[np.diff(gamma @ states.V), 0.0] / states.DT
                al = along.estimate(h, turning, turn, dv, None if al is None else al.zero)
                factors = emissions.accel_factor(al.a[:, None], al.sd[:, None], dv_u[None, :])
            trans = _Trans(base, heard, factors, None if al is None else al.used, ar=ar_arg)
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
    if al is not None:
        # the online filter: the same model, with the direction and the zero as known at
        # each second (along.Live) in place of the whole recording's, and (when rumble is
        # used) a causal per-recording rumble gain offset (emissions.RumbleLive)
        b_base = np.exp(log_b_base - log_b_base.max(axis=1, keepdims=True))
        if use_rumble:
            log_b_live = log_b_base.copy()
            b = b_base.copy()
            r_tracker = emissions.RumbleLive(q_rmb)
            rumble_offset_live = np.full(T, np.nan)
            nr_buf = np.empty(base["K"] * states.N)
            if use_ar_rumble:
                ar_u_dmu, ar_inv = np.unique(np.round(ar_dmu, 5), return_inverse=True)
                ar_y_live = np.full(max(T - 1, 0), np.nan)
                ar_sd_live = np.full(max(T - 1, 0), float(q_rmb["ar_sd"]))
                Aq_csc, Aq_dv_at = base["Aq_csc"], base["Aq_dv_at"]
                Aq_rows, Aq_cols = base["Aq_rows"], base["Aq_cols"]
                is_st_tr = (Aq_rows < states.N_STOPPED) & (Aq_cols < states.N_STOPPED)
        else:
            log_b_live = log_b
            b = msgs.b
            r_tracker = None
        tracker = None  # (not before the live frame can be used: features/frames.py live_ok)
        ok = f["live_ok"][:T]
        turn = along.turned(f["live_q"][:T])
        acc = f["acc_live"][:T].astype(float)
        D, K, N, N_ST = len(dv_u), base["K"], states.N, states.N_STOPPED
        live = along.LiveTrace(np.ones((T, D)), np.zeros((T, 2)), np.zeros(T, bool), np.zeros((T, 2)))
        lq = f["live_q"][:T].astype(float)
        dq = quat_mul(lq[1:], quat_conj(lq[:-1]))  # the phone's turn in the frame over each step
        rests = phone[:, phone_state.RESTING] > 0.5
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
        a = prior * b[0]
        c[0] = a.sum()
        alpha[0] = a / c[0]
        blind = alpha[0]
        if r_tracker is not None:
            no_rumble = alpha[0].copy()
            gate_chime = "chime" in use
            seen_chime = (not gate_chime) or bool(any_chime[0])
            if seen_chime:
                r_tracker.update(rumble_x[0], no_rumble)
        for t in range(T - 1):
            h_t = bool(heard[t])
            ar_f = None
            if r_tracker is not None:
                if gate_chime and any_chime[t + 1] and not seen_chime:
                    seen_chime = True
                    r_tracker.forget(1.0)
                if seen_chime and r_tracker.delta is not None:
                    rumble_offset_live[t + 1] = r_tracker.delta
                    if use_ar_rumble:
                        obs = r_tracker.ar_obs(rumble_x[t], rumble_x[t + 1])
                        if obs is not None:
                            ar_y_live[t], ar_sd_live[t] = obs
                            ar_f = emissions.ar1_rumble_factor(
                                obs[0], ar_u_dmu, obs[1], r_tracker.ar_weight)[ar_inv]
                    else:
                        r_ll = r_tracker.emit(rumble_x[t + 1])
                        if isinstance(r_ll, np.ndarray):
                            log_b_live[t + 1] = log_b_base[t + 1] + r_ll
                            b[t + 1] = np.exp(log_b_live[t + 1] - log_b_live[t + 1].max())
            b_next = b[t + 1]
            al_t = alpha[t]
            if not ok[t]:
                d_ar = Aq_csc.data * ar_f if ar_f is not None else None
                for cur, is_blind in ((blind, True), (al_t, False)):
                    plain_buf.fill(0.0)
                    if d_ar is not None:
                        _sparsetools.csr_matvec(N, N, Aq_csc.indptr, Aq_csc.indices, d_ar, cur, plain_buf)
                    else:
                        _sparsetools.csr_matvec(N, N, M_plain.indptr, M_plain.indices, M_plain.data, cur, plain_buf)
                    if h_t:
                        plain_buf *= 1.0 - P_R
                        plain_buf[open_chime_st] += P_R * float(cur.sum())
                    nxt = plain_buf * b_next
                    if is_blind:
                        blind = nxt / nxt.sum()
                    else:
                        c[t + 1] = nxt.sum()
                        alpha[t + 1] = nxt / c[t + 1]
                if r_tracker is not None:
                    nr_prev = no_rumble
                    plain_buf.fill(0.0)
                    _sparsetools.csr_matvec(N, N, M_plain.indptr, M_plain.indices, M_plain.data, nr_prev, plain_buf)
                    if h_t:
                        plain_buf *= 1.0 - P_R
                        plain_buf[open_chime_st] += P_R * float(nr_prev.sum())
                    nr_a = plain_buf * b_base[t + 1]
                    nr_c = float(nr_a.sum())
                    no_rumble = nr_a / nr_c
                    if h_t:
                        r_tracker.forget(P_R * float(nr_prev[jump_states].sum()) * float(b_base[t + 1, open_chime_st]) / nr_c)
                    if seen_chime:
                        r_tracker.update(rumble_x[t + 1], no_rumble)
                continue
            if tracker is None:
                tracker = along.Live(dv_u / states.DT, acc[t], emissions.ACCEL_OUTLIER)
            if ar_f is None:
                u_buf.fill(0.0)
                _sparsetools.csr_matvec(K * N, N, M_move.indptr, M_move.indices, M_move.data, al_t, u_buf)
                u_m = u_buf.reshape(K, N)
                v_buf.fill(0.0)
                _sparsetools.csr_matvec(K * N, N, M_move.indptr, M_move.indices, M_move.data, blind, v_buf)
                v_m = v_buf.reshape(K, N)
                b_st = b_next[:N_ST]
                u_st = al_t[:N_ST] @ S_stand
                v_st = blind[:N_ST] @ S_stand
                wm_st = u_st * b_st
                wb_st = v_st * b_st
                if not h_t:
                    wb_dv13 = v_m @ b_next
                    s_b = float(wb_dv13.sum()) + float(wb_st.sum())
                    blind_pre = v_m.sum(axis=0)
                    blind_pre[:N_ST] += v_st
                    blind = (blind_pre * b_next) / s_b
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
                    wb_dv += (P_R * b_chime) * np.bincount(re_move_dv, blind[N_ST:], minlength=D)
                    wb_st_h = (1.0 - P_R) * wb_st
                    wb_st_h[open_chime_st] += P_R * float(blind[:N_ST].sum()) * b_chime
                    s_b = float(wb_dv.sum()) + float(wb_st_h.sum())
                    blind_pre = (1.0 - P_R) * v_m.sum(axis=0)
                    blind_pre[:N_ST] += (1.0 - P_R) * v_st
                    blind_pre[open_chime_st] += P_R * float(blind.sum())
                    blind = (blind_pre * b_next) / s_b
                    wm_dv = np.zeros(D)
                    wm_dv[q_to_u] = (1.0 - P_R) * (u_m @ b_next)
                    wm_dv += (P_R * b_chime) * np.bincount(re_move_dv, al_t[N_ST:], minlength=D)
                    wm_st_h = (1.0 - P_R) * wm_st
                    wm_st_h[open_chime_st] += P_R * float(al_t[:N_ST].sum()) * b_chime
                    s_m = float(wm_dv.sum()) + float(wm_st_h.sum())
                    w_agree = (wm_dv / s_m) * (wb_dv / s_b)
                    w_still = (float(wb_st_h[open_chime_st] + wb_st_h[close_chime_st])
                               + float(wb_st_h[open_st]) * (float(wm_st_h.sum()) / s_m)) / s_b
                live.factor[t] = tracker.step((acc[t] + acc[t + 1]) * 0.5, turning[t], turn[t], float(al_t @ states.V),
                                              w_agree, w_still, max(1.0 - float(w_agree.sum()) - w_still, 0.0),
                                              dq[t] if rests[t] and rests[t + 1] else None, all_dv=h_t)
                u_in[t], known_in[t] = (live.u[t - 1], live.known[t - 1]) if t else (0.0, False)
                live.y[t] = tracker.y
                live.u[t], live.known[t] = tracker.u
                f_all = live.factor[t]
                f13 = f_all[q_to_u]
                a_pre = f13 @ u_m
                a_pre[:N_ST] += f13[d0_13] * u_st
                if h_t:
                    f_re = f_all[re_to_u]
                    a_pre *= 1.0 - P_R
                    a_pre[open_chime_st] += P_R * float(al_t @ f_re)
                a = a_pre * b_next
                c[t + 1] = a.sum()
                alpha[t + 1] = a / c[t + 1]
                if h_t:
                    jump_mass = P_R * float(al_t[jump_states] @ f_re[jump_states]) * float(b_next[open_chime_st])
                    tracker.forget(jump_mass / c[t + 1])
            else:
                d_ar = Aq_csc.data * ar_f
                vb = blind[Aq_rows] * d_ar * b_next[Aq_cols]
                vm = al_t[Aq_rows] * d_ar * b_next[Aq_cols]
                wb_dv = np.bincount(Aq_dv_at[~is_st_tr], vb[~is_st_tr], minlength=D)
                wm_dv = np.bincount(Aq_dv_at[~is_st_tr], vm[~is_st_tr], minlength=D)
                wb_st = np.bincount(Aq_cols[is_st_tr], vb[is_st_tr], minlength=N_ST)
                wm_st = np.bincount(Aq_cols[is_st_tr], vm[is_st_tr], minlength=N_ST)
                if h_t:
                    b_chime = float(b_next[open_chime_st])
                    wb_dv = (1.0 - P_R) * wb_dv + (P_R * b_chime) * np.bincount(re_move_dv, blind[N_ST:], minlength=D)
                    wm_dv = (1.0 - P_R) * wm_dv + (P_R * b_chime) * np.bincount(re_move_dv, al_t[N_ST:], minlength=D)
                    wb_st = (1.0 - P_R) * wb_st
                    wb_st[open_chime_st] += P_R * float(blind[:N_ST].sum()) * b_chime
                    wm_st = (1.0 - P_R) * wm_st
                    wm_st[open_chime_st] += P_R * float(al_t[:N_ST].sum()) * b_chime
                s_b = float(wb_dv.sum()) + float(wb_st.sum())
                s_m = float(wm_dv.sum()) + float(wm_st.sum())
                w_agree = (wm_dv / s_m) * (wb_dv / s_b)
                w_still = (float(wb_st[open_chime_st] + wb_st[close_chime_st])
                           + float(wb_st[open_st]) * (float(wm_st.sum()) / s_m)) / s_b
                plain_buf.fill(0.0)
                _sparsetools.csr_matvec(N, N, Aq_csc.indptr, Aq_csc.indices, d_ar, blind, plain_buf)
                if h_t:
                    plain_buf *= 1.0 - P_R
                    plain_buf[open_chime_st] += P_R * float(blind.sum())
                blind = (plain_buf * b_next) / s_b
                live.factor[t] = tracker.step((acc[t] + acc[t + 1]) * 0.5, turning[t], turn[t], float(al_t @ states.V),
                                              w_agree, w_still, max(1.0 - float(w_agree.sum()) - w_still, 0.0),
                                              dq[t] if rests[t] and rests[t + 1] else None, all_dv=h_t)
                u_in[t], known_in[t] = (live.u[t - 1], live.known[t - 1]) if t else (0.0, False)
                live.y[t] = tracker.y
                live.u[t], live.known[t] = tracker.u
                f_all = live.factor[t]
                f13 = f_all[q_to_u]
                d_full = d_ar * f_all[Aq_dv_at]
                plain_buf.fill(0.0)
                _sparsetools.csr_matvec(N, N, Aq_csc.indptr, Aq_csc.indices, d_full, al_t, plain_buf)
                if h_t:
                    f_re = f_all[re_to_u]
                    plain_buf *= 1.0 - P_R
                    plain_buf[open_chime_st] += P_R * float(al_t @ f_re)
                a = plain_buf * b_next
                c[t + 1] = a.sum()
                alpha[t + 1] = a / c[t + 1]
                if h_t:
                    jump_mass = P_R * float(al_t[jump_states] @ f_re[jump_states]) * float(b_next[open_chime_st])
                    tracker.forget(jump_mass / c[t + 1])
            if r_tracker is not None:
                nr_prev = no_rumble
                nr_buf.fill(0.0)
                _sparsetools.csr_matvec(K * N, N, M_move.indptr, M_move.indices, M_move.data, nr_prev, nr_buf)
                nr_pre = f13 @ nr_buf.reshape(K, N)
                nr_pre[:N_ST] += f13[d0_13] * (nr_prev[:N_ST] @ S_stand)
                if h_t:
                    nr_pre *= 1.0 - P_R
                    nr_pre[open_chime_st] += P_R * float(nr_prev @ f_all[re_to_u])
                nr_a = nr_pre * b_base[t + 1]
                nr_c = float(nr_a.sum())
                no_rumble = nr_a / nr_c
                if h_t:
                    nr_jump = P_R * float(nr_prev[jump_states] @ f_all[re_to_u][jump_states]) * float(b_base[t + 1, open_chime_st])
                    r_tracker.forget(nr_jump / nr_c)
                if seen_chime:
                    r_tracker.update(rumble_x[t + 1], no_rumble)
        msgs = hmm.Messages(None, alpha, c, float(np.log(c).sum() + log_b_live.max(axis=1).sum()), b=b)
        log_b_out = log_b_live
        ar_live_arg = (ar_dmu, ar_y_live, ar_sd_live, float(q_rmb["ar_weight"])) if use_ar_rumble else None
        trans = _Trans(base, heard, live.factor, ar=ar_live_arg)

        v_filt = alpha @ states.V
        ok = known_in & (v_filt > along.CROSS_MIN_V)
        yaw_cross_filt[ok] = -_across(live.y, u_in)[ok] / v_filt[ok]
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
        if use_ar_rumble:
            ar_u_dmu, ar_inv = np.unique(np.round(ar_dmu, 5), return_inverse=True)
            ar_y_live = np.full(max(T - 1, 0), np.nan)
            ar_sd_live = np.full(max(T - 1, 0), float(q_rmb["ar_sd"]))
            Aq_csc = base["Aq_csc"]
        alpha, c = np.zeros_like(msgs.alpha), np.zeros(T)
        plain_buf = np.empty(N)
        a = prior * b[0]
        c[0] = a.sum()
        alpha[0] = a / c[0]
        no_rumble = alpha[0].copy()
        door_only = not has_speed_base
        gate_chime = "chime" in use
        seen_chime = (not gate_chime) or bool(any_chime[0])
        if seen_chime:
            r_tracker.update(rumble_x[0], no_rumble, door_only=door_only)
        for t in range(T - 1):
            h_t = bool(heard[t])
            if gate_chime and any_chime[t + 1] and not seen_chime:
                seen_chime = True
                r_tracker.forget(1.0)
            ar_f = None
            if seen_chime and r_tracker.delta is not None:
                rumble_offset_live[t + 1] = r_tracker.delta
                if use_ar_rumble:
                    obs = r_tracker.ar_obs(rumble_x[t], rumble_x[t + 1])
                    if obs is not None:
                        ar_y_live[t], ar_sd_live[t] = obs
                        ar_f = emissions.ar1_rumble_factor(
                            obs[0], ar_u_dmu, obs[1], r_tracker.ar_weight)[ar_inv]
                else:
                    r_ll = r_tracker.emit(rumble_x[t + 1])
                    if isinstance(r_ll, np.ndarray):
                        log_b_live[t + 1] = log_b_base[t + 1] + r_ll
                        b[t + 1] = np.exp(log_b_live[t + 1] - log_b_live[t + 1].max())
            plain_buf.fill(0.0)
            if ar_f is not None:
                _sparsetools.csr_matvec(N, N, Aq_csc.indptr, Aq_csc.indices, Aq_csc.data * ar_f, alpha[t], plain_buf)
            else:
                _sparsetools.csr_matvec(N, N, M_plain.indptr, M_plain.indices, M_plain.data, alpha[t], plain_buf)
            if h_t:
                plain_buf *= 1.0 - P_R
                plain_buf[open_chime_st] += P_R * float(alpha[t].sum())
            a = plain_buf * b[t + 1]
            c[t + 1] = a.sum()
            alpha[t + 1] = a / c[t + 1]

            nr_prev = no_rumble
            plain_buf.fill(0.0)
            _sparsetools.csr_matvec(N, N, M_plain.indptr, M_plain.indices, M_plain.data, nr_prev, plain_buf)
            if h_t:
                plain_buf *= 1.0 - P_R
                plain_buf[open_chime_st] += P_R * float(nr_prev.sum())
            nr_a = plain_buf * b_base[t + 1]
            nr_c = float(nr_a.sum())
            no_rumble = nr_a / nr_c
            if h_t:
                r_tracker.forget(P_R * float(nr_prev[jump_states].sum()) * float(b_base[t + 1, open_chime_st]) / nr_c)
            if seen_chime:
                r_tracker.update(rumble_x[t + 1], no_rumble, door_only=door_only)
        msgs = hmm.Messages(None, alpha, c, float(np.log(c).sum() + log_b_live.max(axis=1).sum()), b=b)
        log_b_out = log_b_live
        ar_live_arg = (ar_dmu, ar_y_live, ar_sd_live, float(q_rmb["ar_weight"])) if use_ar_rumble else None
        trans = _Trans(base, heard, ar=ar_live_arg)
    alpha = msgs.alpha
    return Result(v=v, v_sd=np.sqrt(np.maximum(gamma @ states.V**2 - v**2, 0)), v_filt=alpha @ states.V,
                  mode_p=states.mode_probs(gamma), path_mode=states.MODE[path], path_v=states.V[path], path_regime=states.REGIME[path],
                  phone=phone, loglik=loglik, gamma=gamma, alpha=alpha, along=al, live=live,
                  yaw_cross=yaw_cross, yaw_cross_filt=yaw_cross_filt,
                  msgs=msgs, log_b=log_b_out, trans=trans, tone_ll=parts.get("tone"), wheel_ll=parts.get("wheel"),
                  rumble_offset=rumble_offset, rumble_offset_live=rumble_offset_live)
