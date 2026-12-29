"""Exact inference in a discrete HMM whose transition matrix may differ per step.

    forward_backward   smoothed and filtered state posteriors, log-likelihood
    messages           the same, keeping what smooth_upto needs
    smooth_upto        smoothed posteriors given only the measurements up to a frame
    viterbi            the single most probable state sequence

`trans(t)` returns the [N, N] matrix for the step from frame t to t+1 (rows: from), dense
or a scipy.sparse array: the train's is almost all zeros (a moving state reaches ~50 of
600), and kept in compressed-column form (csc_array) it makes every step cost what its
nonzeros do. Nothing here knows what the states mean.
"""

from dataclasses import dataclass

import numpy as np
from scipy import sparse


@dataclass
class Messages:
    gamma: np.ndarray  # [T, N] smoothed posteriors
    alpha: np.ndarray  # [T, N] filtered posteriors (scaled forward messages)
    c: np.ndarray  # [T] the forward pass's scale factors
    loglik: float
    b: np.ndarray = None  # [T, N] scaled emissions exp(log_b - max)


def messages(log_b: np.ndarray, trans, prior: np.ndarray) -> Messages:
    """log_b [T, N]: log emission likelihoods."""
    T, N = log_b.shape
    b = np.exp(log_b - log_b.max(axis=1, keepdims=True))
    alpha = np.zeros((T, N))
    c = np.zeros(T)
    fast = hasattr(trans, "fwd")
    a = prior * b[0]
    for t in range(T):
        if t:
            a = (trans.fwd(alpha[t - 1], t - 1) if fast else (alpha[t - 1] @ trans(t - 1))) * b[t]
        c[t] = a.sum()
        alpha[t] = a / c[t]
    beta = np.ones((T, N))
    for t in range(T - 2, -1, -1):
        y = b[t + 1] * beta[t + 1]
        beta[t] = (trans.bwd(y, t) if fast else (trans(t) @ y)) / c[t + 1]
    gamma = alpha * beta
    gamma /= gamma.sum(axis=1, keepdims=True)
    loglik = float(np.log(c).sum() + log_b.max(axis=1).sum())
    return Messages(gamma, alpha, c, loglik, b=b)


def forward_backward(log_b: np.ndarray, trans, prior: np.ndarray):
    """Returns (gamma, filtered, loglik)."""
    m = messages(log_b, trans, prior)
    return m.gamma, m.alpha, m.loglik


def smooth_upto(m: Messages, log_b: np.ndarray, trans, t1: int) -> np.ndarray:
    """[t1 + 1, N] P(state at each frame up to t1 | measurements up to t1): the forward pass
    is the one already done; only the backward pass is run again, from t1."""
    gamma, _, _ = smooth_upto_cached(m, log_b, trans, t1)
    return gamma


def smooth_upto_cached(m: Messages, log_b: np.ndarray, trans, t1: int,
                       prev_gamma: np.ndarray | None = None,
                       prev_beta: np.ndarray | None = None,
                       pending=None,
                       prev_valid_upto: int | None = None) -> tuple[np.ndarray, np.ndarray, int]:
    """Like smooth_upto(), also returning the normalized backward messages [t1 + 1, N] and the
    last frame `t_conv` (-1 if none) where the backward message converged to `prev_beta`: all
    frames <= t_conv then match `prev_gamma` and are copied without walking further back.

    If `pending` is given (for frames `t_start..t1` whose wheel lines have not arrived yet),
    those frames and transitions into them use `pending.alpha`, `pending.b`, and `pending.bwd`;
    `prev_gamma` / `prev_beta` are matched on frames `<= prev_valid_upto` (defaults to `pending.s_end`)."""
    N = m.alpha.shape[1]
    gamma = np.empty((t1 + 1, N))
    betas = np.empty((t1 + 1, N))
    beta = np.full(N, 1.0 / N)
    s_end = t1 if pending is None else pending.s_end
    t_start = s_end + 1
    gamma[t1] = m.alpha[t1] if pending is None else pending.alpha[t1 - t_start]
    betas[t1] = beta
    b_all = m.b
    fast = hasattr(trans, "bwd")
    v_upto = s_end if prev_valid_upto is None else prev_valid_upto
    prev_len = 0 if (prev_beta is None or v_upto < 0) else min(len(prev_beta), v_upto + 1)
    t_conv = -1
    for t in range(t1 - 1, -1, -1):
        if pending is not None and t + 1 >= t_start:
            k = (t + 1) - t_start
            y = pending.b[k] * beta
            beta = pending.bwd(y, k)
        else:
            b = b_all[t + 1] if b_all is not None else np.exp(log_b[t + 1] - log_b[t + 1].max())
            y = b * beta
            beta = trans.bwd(y, t) if fast else (trans(t) @ y)
        s = float(beta.sum())
        if s > 0.0:
            beta /= s
        alpha_t = pending.alpha[t - t_start] if (pending is not None and t >= t_start) else m.alpha[t]
        g = alpha_t * beta
        gamma[t] = g / float(g.sum())
        betas[t] = beta
        if t < prev_len and np.max(np.abs(gamma[t] - prev_gamma[t])) < 1e-7 and np.allclose(beta, prev_beta[t], rtol=1e-7, atol=1e-14):
            t_conv = t
            if t > 0:
                gamma[:t] = prev_gamma[:t]
                betas[:t] = prev_beta[:t]
            break
    return gamma, betas, t_conv


def _csc_meta(A):
    starts = A.indptr[:-1]
    n = np.diff(A.indptr)
    empty = n == 0
    nv = len(A.indices)
    s = np.minimum(starts, max(nv - 1, 0))
    cols = np.repeat(np.arange(len(n), dtype=np.int32), n)
    arange_nv = np.arange(nv, dtype=np.int32)
    return A.indices, cols, arange_nv, empty, s


def _best_into_csc(d: np.ndarray, indices: np.ndarray, log_data: np.ndarray,
                   cols: np.ndarray, arange_nv: np.ndarray, empty: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vals = d[indices] + log_data
    nv = len(vals)
    best = np.maximum.reduceat(vals, s) if nv else np.full(len(d), -np.inf)
    best[empty] = -np.inf
    pos = np.where(vals == best[cols], arange_nv, nv)
    first = np.minimum.reduceat(pos, s) if nv else np.zeros(len(d), int)
    i = np.where(empty, 0, indices[np.minimum(first, max(nv - 1, 0))])
    return best, i


def _best_into(d: np.ndarray, A) -> tuple[np.ndarray, np.ndarray]:
    """For every state j: max over i of d[i] + log A[i, j], and the i that gives it."""
    if not sparse.issparse(A):
        m = d[:, None] + np.log(A)
        i = np.argmax(m, axis=0)
        return m[i, np.arange(len(d))], i
    A = sparse.csc_array(A)  # column j's predecessors are indices[indptr[j]:indptr[j + 1]]
    indices, cols, arange_nv, empty, s = _csc_meta(A)
    return _best_into_csc(d, indices, np.log(A.data), cols, arange_nv, empty, s)


def viterbi(log_b: np.ndarray, trans, prior: np.ndarray) -> np.ndarray:
    T, N = log_b.shape
    fast_csc = hasattr(trans, "log_data") and hasattr(trans, "A")
    fast_quiet = fast_csc and hasattr(trans, "log_data_quiet") and hasattr(trans, "Aq_csc") and hasattr(trans, "heard")
    with np.errstate(divide="ignore"):
        d = np.log(prior) + log_b[0]
        back = np.zeros((T, N), dtype=np.int32)
        if fast_quiet:
            meta_h = _csc_meta(trans.A)
            meta_q = _csc_meta(trans.Aq_csc)
            heard = trans.heard
            for t in range(1, T):
                if heard[t - 1]:
                    best, back[t] = _best_into_csc(d, meta_h[0], trans.log_data(t - 1), *meta_h[1:])
                else:
                    best, back[t] = _best_into_csc(d, meta_q[0], trans.log_data_quiet(t - 1), *meta_q[1:])
                d = best + log_b[t]
        elif fast_csc:
            indices, cols, arange_nv, empty, s = _csc_meta(trans.A)
            for t in range(1, T):
                best, back[t] = _best_into_csc(d, indices, trans.log_data(t - 1), cols, arange_nv, empty, s)
                d = best + log_b[t]
        else:
            for t in range(1, T):
                best, back[t] = _best_into(d, trans(t - 1))
                d = best + log_b[t]
    path = np.zeros(T, dtype=int)
    path[-1] = int(np.argmax(d))
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path
