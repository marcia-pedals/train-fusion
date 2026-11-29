"""Run the model on one recording's measurements.

    result = infer(params, frames)

Two passes. The along-track acceleration (features/motion.py) comes with an unknown sign
and offset per stretch of resting phone, so:
  1. infer without it;
  2. per stretch, regress the measured acceleration on the inferred change of speed: the
     slope's sign is the phone's direction, the intercept the offset (one EM step for two
     nuisance parameters);
  3. infer again with the acceleration included (and repeat 2-3 once to refine the offset).
  4. if the recording has iOS's attitude: a stretch too short or too quiet for step 2 to
     tell the sign gets it from its compass heading agreeing with the other stretches, and
     its offset from the median residual with the slope held at that sign (the failed fit's
     intercept is the stretch's mean acceleration reading, which is 0 by construction:
     features/motion.py takes gravity as the stretch's mean, and with it the train's mean
     acceleration over the stretch, so standing reads minus that, not 0).

Everything in a pass is exact HMM inference (model/hmm.py). `v_filt` uses only the past
(what an online filter would report at that moment, given the stretch parameters);
`v` and `mode_p` are smoothed over the whole recording; `path` is the Viterbi sequence.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import sparse

from features import motion, phone_state
from model import emissions, hmm, states
from model.fit import CHIME_EDGES

MIN_SLOPE = 0.3  # a stretch whose acceleration doesn't follow the speed changes is left out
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
    stretches: list = field(default_factory=list)  # per resting stretch: sign, offset, slope
    travel_heading: np.ndarray = None  # [T] compass heading of travel, degrees true; nan where unknown
    # (needs iOS's attitude in the recording, a resting phone, and that stretch's sign)
    msgs: hmm.Messages = None  # the last pass's messages, its emissions and transitions,
    log_b: np.ndarray = None  # for questions about paths rather than single frames
    trans: object = None  # (hmm.p_visit)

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

    def p_mode_visit(self, mode: int, t0: int, t1: int, smoothed: bool, frames=None) -> tuple[float, float]:
        """(P(the train is in `mode` at some frame in [t0, t1) (of those `frames` says)), P(it
        never is)), smoothed or filtered (given the measurements up to t1 - 1)."""
        return hmm.p_visit(self.msgs, self.log_b, self.trans, states.MODE == mode, t0, t1, smoothed, frames)

    @property
    def distance(self) -> np.ndarray:
        """[T+1] metres travelled by the start of each frame (smoothed)."""
        return np.r_[0, np.cumsum(self.v * states.DT)]

    @property
    def distance_filt(self) -> np.ndarray:
        return np.r_[0, np.cumsum(self.v_filt * states.DT)]


def _circ_mean(deg):
    r = np.radians(deg[np.isfinite(deg)])
    return np.degrees(np.arctan2(np.sin(r).mean(), np.cos(r).mean())) % 360


def _signs_from_heading(mo: dict, sign: np.ndarray, info: list) -> list[int]:
    """A train doesn't turn round mid-ride: where the regression could not tell which way
    the phone points in a stretch, take the sign that makes its travel heading agree
    (within 90 degrees) with the stretches where it could. Returns the stretches it set."""
    known = [s for s in range(len(sign)) if sign[s]]
    if not known:
        return []
    ref = _circ_mean(np.concatenate([(mo["axis_heading"][mo["stretch"] == s] + (180 if sign[s] > 0 else 0)) for s in known]))
    changed = []
    for s in range(len(sign)):
        if sign[s] == 0:
            h = _circ_mean(mo["axis_heading"][mo["stretch"] == s])
            off = abs((h - ref + 180) % 360 - 180)
            sign[s] = -1.0 if off < 90 else 1.0
            info[s]["sign"], info[s]["sign_from"] = float(sign[s]), "heading"
            changed.append(s)
    return changed


def infer(p: dict, f: dict, use=emissions.ALL) -> Result:
    phone = phone_state.apply(p["phone"], f)
    p_rest = phone[:, phone_state.RESTING]
    mo = motion.extract(f, p_rest)
    log_b = emissions.log_emissions(p, f, phone, use)
    # sparse, by column (model/hmm.py); the acceleration factor only touches its nonzeros
    A = sparse.csc_array(emissions.transition(p))
    # the same without the re-anchor, on A's sparsity pattern (dv_nz and the acceleration
    # factor index A's nonzeros); used for every step into a second with no open chime heard
    cols = np.repeat(np.arange(A.shape[1]), np.diff(A.indptr))
    A_quiet = sparse.csc_array((emissions.transition(p, reanchor=False)[A.indices, cols], A.indices, A.indptr), shape=A.shape)
    heard = np.zeros(len(f["open_chime"]), bool)  # [t]: the step t -> t + 1 may re-anchor
    if "chime" in use:
        heard[:-1] = f["open_chime"][1:] >= CHIME_EDGES[0]
    dv_nz = states.V[np.repeat(np.arange(A.shape[1]), np.diff(A.indptr))] - states.V[A.indices]  # to - from
    prior = emissions.prior()
    T = len(p_rest)
    n_stretch = mo["stretch"].max() + 1
    sign, offset = np.zeros(n_stretch), np.zeros(n_stretch)
    info = []

    def trans(t):
        B = A if heard[t] else A_quiet
        s = mo["stretch"][t]
        if s < 0 or sign[s] == 0 or not np.isfinite(mo["a_long"][t]) or mo["stretch"][min(t + 1, T - 1)] != s:
            return B
        f = emissions.accel_factor(mo["a_long"][t], sign[s], offset[s], p["accel"]["sd"], dv_nz)
        return sparse.csc_array((B.data * f, B.indices, B.indptr), shape=B.shape)

    gamma, alpha, loglik = hmm.forward_backward(log_b, trans, prior)
    if "accel" in use:
        for _ in range(N_REFINE):
            dv = np.r_[np.diff(gamma @ states.V), 0.0] / states.DT
            info = []
            for s in range(n_stretch):
                m = (mo["stretch"] == s) & np.isfinite(mo["a_long"])
                slope, off = np.polyfit(dv[m], mo["a_long"][m], 1)
                sign[s] = np.sign(slope) if abs(slope) >= MIN_SLOPE else 0.0
                offset[s] = off
                info.append({"t0": int(np.flatnonzero(m)[0]), "t1": int(np.flatnonzero(m)[-1]) + 1,
                             "sign": float(sign[s]), "offset": float(off), "slope": float(slope)})
            gamma, alpha, loglik = hmm.forward_backward(log_b, trans, prior)
        if "axis_heading" in mo and (fallback := _signs_from_heading(mo, sign, info)):
            # their offsets: the fit with the slope held at the sign, by the median, not the
            # mean (the mean comes down to the speeds at the stretch's two ends, while standing
            # and steady seconds all read the offset directly); first from a pass without
            # their acceleration, then once more from a pass with it
            for k in range(2):
                if k:
                    gamma, alpha, loglik = hmm.forward_backward(log_b, trans, prior)
                dv = np.r_[np.diff(gamma @ states.V), 0.0] / states.DT
                for s in fallback:
                    m = (mo["stretch"] == s) & np.isfinite(mo["a_long"])
                    offset[s] = np.median(mo["a_long"][m] - sign[s] * dv[m])
                    info[s]["offset"] = float(offset[s])
    msgs = hmm.messages(log_b, trans, prior)
    gamma, alpha, loglik = msgs.gamma, msgs.alpha, msgs.loglik
    travel = np.full(T, np.nan)
    if "axis_heading" in mo:
        for s in range(n_stretch):
            if sign[s]:
                m = mo["stretch"] == s
                travel[m] = (mo["axis_heading"][m] + (180 if sign[s] > 0 else 0)) % 360
    path = hmm.viterbi(log_b, trans, prior)
    v = gamma @ states.V
    return Result(v=v, v_sd=np.sqrt(np.maximum(gamma @ states.V**2 - v**2, 0)), v_filt=alpha @ states.V,
                  mode_p=states.mode_probs(gamma), path_mode=states.MODE[path], path_v=states.V[path], path_regime=states.REGIME[path],
                  phone=phone, loglik=loglik, gamma=gamma, alpha=alpha, stretches=info, travel_heading=travel,
                  msgs=msgs, log_b=log_b, trans=trans)
