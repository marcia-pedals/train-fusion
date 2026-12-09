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

`v_filt` (and `alpha`, `gamma_upto`, `travel_heading_filt`) is what a phone could report at
that moment: one more forward pass in which the direction and the zero are not the whole
recording's but a belief kept up second by second (along.Live), read in the gyro frame
that doesn't look ahead (features/frames.py acc_live). The passes above are not used in it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from common.dsp import quat_conj, quat_mul

from features import motion, phone_state
from model import along, emissions, hmm, states
from labels.frames import CLOSE_CHIME, MOVING, OPEN, OPEN_CHIME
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
    travel_heading: np.ndarray = None  # [T] compass heading of travel, degrees true; nan where unknown
    # (needs iOS's attitude in the recording, and the acceleration in use there: any phone state)
    travel_heading_filt: np.ndarray = None  # the same as known at each second
    # [T] the train's yaw rate (rad/s, positive = turning left) as its sideways acceleration
    # over its speed has it, in any phone state (model/along.py, Curves); nan where the
    # direction isn't known or the speed is under along.CROSS_MIN_V
    yaw_cross: np.ndarray = None
    yaw_cross_filt: np.ndarray = None  # the same as known at each second
    msgs: hmm.Messages = None  # the last pass's messages, its emissions and transitions,
    log_b: np.ndarray = None  # for smoothing given only the measurements up to a frame
    trans: object = None  # (gamma_upto)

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


def infer(p: dict, f: dict, use=emissions.ALL) -> Result:
    phone = phone_state.apply(p["phone"], f)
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
    dv_nz = states.V[cols] - states.V[A.indices]  # to - from
    # the factor depends on the step only through its speed change, of which there are few
    # (~160 among ~30k nonzeros): computed for each once and spread out, every second
    dv_u, dv_at = np.unique(dv_nz, return_inverse=True)
    prior = emissions.prior()
    T = len(phone)
    al = None

    def trans(t):
        B = A if heard[t] else A_quiet
        if al is None or not al.used[t]:
            return B
        f = emissions.accel_factor(al.a[t], al.sd[t], dv_u)[dv_at]
        return sparse.csc_array((B.data * f, B.indices, B.indptr), shape=B.shape)

    gamma, alpha, loglik = hmm.forward_backward(log_b, trans, prior)
    hz = None
    if "accel" in use:
        hz = motion.horizontal(f)
        h, turning = along.steps(hz["h"][:T], 10.0 ** f["gyro_rms"][:T].astype(float))
        turn = along.turned(f["frame_q"][:T])
        for k in range(N_REFINE):
            dv = np.r_[np.diff(gamma @ states.V), 0.0] / states.DT
            al = along.estimate(h, turning, turn, dv, None if al is None else al.zero)
            if k < N_REFINE - 1:
                gamma, alpha, loglik = hmm.forward_backward(log_b, trans, prior)
    msgs = hmm.messages(log_b, trans, prior)
    gamma, loglik = msgs.gamma, msgs.loglik
    travel, travel_filt = np.full(T, np.nan), np.full(T, np.nan)
    yaw_cross, yaw_cross_filt = np.full(T, np.nan), np.full(T, np.nan)
    if al is not None and "att_q" in f:
        travel[al.used] = motion.compass(f["att_q"], f["frame_q"], hz["e1"], hz["e2"], al.u)[:T][al.used]
    path = hmm.viterbi(log_b, trans, prior)
    v = gamma @ states.V
    if al is not None:
        ok = al.used & (v > along.CROSS_MIN_V)
        yaw_cross[ok] = -_across(h - al.zero, al.u)[ok] / v[ok]
    live = None
    if al is not None:
        # the online filter: the same model, with the direction and the zero as known at
        # each second (along.Live) in place of the whole recording's
        b = np.exp(log_b - log_b.max(axis=1, keepdims=True))
        tracker = None  # (not before the live frame can be used: features/frames.py live_ok)
        ok = f["live_ok"][:T]
        turn = along.turned(f["live_q"][:T])
        acc = f["acc_live"][:T].astype(float)
        D = len(dv_u)
        live = along.LiveTrace(np.ones((T, D)), np.zeros((T, 2)), np.zeros(T, bool), np.zeros((T, 2)), np.zeros((T, 3)), np.zeros((T, 3)), np.zeros(T))
        lq = f["live_q"][:T].astype(float)
        dq = quat_mul(lq[1:], quat_conj(lq[:-1]))  # the phone's turn in the frame over each step
        rests = phone[:, phone_state.RESTING] > 0.5
        u_in, known_in = np.zeros((T, 2)), np.zeros(T, bool)
        alpha, c = np.zeros_like(msgs.alpha), np.zeros(T)
        # the transition matrix's nonzeros by kind: standing -> standing (into a chime, into
        # open doors, or other: before the doors open, after they shut), and the belief's jumps
        stands = (states.MODE[A.indices] != MOVING) & (states.MODE[cols] != MOVING)
        chime = stands & np.isin(states.MODE[cols], (OPEN_CHIME, CLOSE_CHIME))
        doors = stands & (states.MODE[cols] == OPEN)
        jumps = np.abs(dv_nz) / states.DT > along.MAX_DV
        a = prior * b[0]
        c[0] = a.sum()
        alpha[0] = a / c[0]
        # The tracker learns from the speed changes on which this filter and the same filter
        # run without the acceleration (`blind`) agree: each speed change counts by the
        # product of what the two give it, and what is left over counts as nothing known.
        # From this filter alone, a zero that has once taken a departure for tilt reads "no
        # speed change" from then on, which the filter believes over everything else, which
        # confirms the zero. From the blind one alone, the last seconds of every stop are
        # taken for braking still (it can't tell a standing train from a slow one), and the
        # direction is argued away at each.
        blind = alpha[0]
        for t in range(T - 1):
            B = A if heard[t] else A_quiet
            pre = alpha[t][A.indices] * B.data
            wb = blind[A.indices] * B.data * b[t + 1][cols]
            blind = np.bincount(cols, wb, minlength=states.N)
            wb /= blind.sum()
            blind /= blind.sum()
            if not ok[t]:
                a = np.bincount(cols, pre * b[t + 1][cols], minlength=states.N)
                c[t + 1] = a.sum()
                alpha[t + 1] = a / c[t + 1]
                continue
            if tracker is None:
                tracker = along.Live(dv_u / states.DT, acc[t], emissions.ACCEL_OUTLIER)
            live.e1[t], live.e2[t], live.zero_sd[t] = tracker.e1, np.cross(tracker.up, tracker.e1), np.sqrt(np.trace(tracker.P) / 2)
            wm = pre * b[t + 1][cols]
            wm /= wm.sum()
            by_dv = lambda w: np.bincount(dv_at[~stands], w[~stands], minlength=D)
            # The train stands, for the zero's purposes (along.Live.step w_still): while a door
            # chime sounds, on the blind filter's word alone (it hears the chime, and this
            # one, once wrong about the zero, reads a standing train as speeding up); between
            # the chimes, where the blind one believes the doors open and this one that the
            # train stands (the blind one alone goes on believing it into a departure whose
            # closing chime it missed, and the zero would follow the reading up)
            agree = (by_dv(wm) * by_dv(wb), wb[chime].sum() + wb[doors].sum() * wm[stands].sum())
            live.factor[t] = tracker.step((acc[t] + acc[t + 1]) / 2, turning[t], turn[t], alpha[t] @ states.V,
                                          *agree, max(1 - agree[0].sum() - agree[1], 0.0),
                                          dq[t] if rests[t] and rests[t + 1] else None)
            u_in[t], known_in[t] = (live.u[t - 1], live.known[t - 1]) if t else (0.0, False)
            live.y[t] = tracker.y
            live.u[t], live.known[t] = tracker.u
            step = pre * live.factor[t][dv_at] * b[t + 1][cols]
            a = np.bincount(cols, step, minlength=states.N)
            c[t + 1] = a.sum()
            alpha[t + 1] = a / c[t + 1]
            tracker.forget(step[jumps].sum() / c[t + 1])  # the belief jumped: it wasn't following the train
        msgs = hmm.Messages(None, alpha, c, float(np.log(c).sum() + log_b.max(axis=1).sum()))

        def trans(t):
            B = A if heard[t] else A_quiet
            return sparse.csc_array((B.data * live.factor[t][dv_at], B.indices, B.indptr), shape=B.shape)

        v_filt = alpha @ states.V
        ok = known_in & (v_filt > along.CROSS_MIN_V)
        yaw_cross_filt[ok] = -_across(live.y, u_in)[ok] / v_filt[ok]
        if "att_q" in f:
            travel_filt[live.known] = motion.compass(f["att_q"][:T], f["live_q"][:T], live.e1, live.e2, live.u)[live.known]
    alpha = msgs.alpha
    return Result(v=v, v_sd=np.sqrt(np.maximum(gamma @ states.V**2 - v**2, 0)), v_filt=alpha @ states.V,
                  mode_p=states.mode_probs(gamma), path_mode=states.MODE[path], path_v=states.V[path], path_regime=states.REGIME[path],
                  phone=phone, loglik=loglik, gamma=gamma, alpha=alpha, along=al, live=live,
                  travel_heading=travel, travel_heading_filt=travel_filt, yaw_cross=yaw_cross, yaw_cross_filt=yaw_cross_filt,
                  msgs=msgs, log_b=log_b, trans=trans)
