"""Real-time stop / hold timeline widget state machine and 10-fold CV evaluator.

Implements the causal rolling-horizon 10 Hz stop-instance tracker specified in
`docs/stop-timeline.md` and evaluates it across all labelled rides in 10-fold
trip-grouped cross-validation:

  - Rolling-horizon 2.0 s smoother (`RollingSmoother` for streaming/app parity, plus
    exact vectorized `rolling_mode_probs` for fast offline replay).
  - Single coherent Schmitt-trigger event extraction over the frozen prefix (`<= now - L`)
    plus the `L = 20`-tick (`2.0 s`) live tail, eliminating splice seams between discrete
    `0 s` / `1 s` / `2 s` event lists.
  - Stop-instance lifecycle (`IDLE` -> `PENDING` -> `ACTIVE` -> `FROZEN` / merged):
      * Any stop-cycle event can open an instance.
      * Chimeless non-station stops wait `HOLD_CONFIRM_S` (2.0 s) before becoming visible,
        back-dating the start tick to `wheel_stop`.
      * `wheel_start` freezes the bar; high-speed fallback (`FORCE_CLOSE_V` for
        `FORCE_CLOSE_S`) closes if `wheel_start` was missed.
      * Subsequent events within `MERGE_DIST_M` (100 m) — either a door chime or low-speed
        stop (`v_peak < MERGE_MAX_V`, `dt <= MERGE_MAX_DT_S`) — resume the same widget.
  - Evaluation partitions stop instances into `station` vs `hold` (using retroactive
    hindsight PF position + chime flag, with a distance-only ablation also reported),
    greedily matches each labelled station stop / hold to its closest same-type instance,
    and reports FP/FN, FP/hr, and signed + absolute `p10/p50/p90` errors for both
    filtered (0 s) and settled (2 s) start/end times and manual wheel taps.

    python -m model.stop_timeline [--folds 10] [--jobs N]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import math
from pathlib import Path
import pickle

import numpy as np

from common import parallel, paths
from common.recording import Recording
from features import comb, frames, frames10hz
from labels import load as label_load
from labels.frames import CLOSE_CHIME, MOVING, OPEN_CHIME, FrameLabels, frame_labels
from maps import track as trackmod
from model import along, infer as infer1hz, pf as pfmod, states as states1hz, stop_events as se
import json

DT = se.DT  # 0.1 s
HZ = se.HZ  # 10

# Stop-timeline widget hyperparameters (see docs/stop-timeline.md)
SETTLE_LAG_S = 2.0
SETTLE_LAG_TICKS = int(round(SETTLE_LAG_S * HZ))  # 20 ticks
HOLD_CONFIRM_S = 2.0
STATION_TOL_M = 150.0
STATION_P_MIN = 0.50
FORCE_CLOSE_V = 5.0    # m/s
FORCE_CLOSE_S = 3.0    # s consecutive at >= FORCE_CLOSE_V (only after seeing v < 2 m/s or >= 10 s dwell)
FORCE_CLOSE_SLOW_V = 2.0  # m/s: must observe slow/stopped speed (or >= 10 s dwell) before v_fallback arms
FORCE_CLOSE_MIN_AGE_S = 10.0
STATION_CHIME_MAX_M = 400.0  # beyond this distance from any station, even a spurious chime cannot make it a station stop
LOOKBACK = 8  # ticks before the live tail that the 0.5-crossing may be looked for in
MERGE_DIST_M = 100.0   # m travelled since wheel_start
MERGE_MAX_V = 5.0      # m/s peak speed since wheel_start for non-chime merge

# Evaluation matching tolerances
MATCH_GAP_TOL_S = 10.0
MANUAL_MATCH_TOL_S = 10.0

STOP_OPEN_KINDS = frozenset({"wheel_stop", "open_start", "open_end", "close_start", "close_end"})
CHIME_KINDS = frozenset({"open_start", "close_start"})


# ---------------------------------------------------------------------------
# Rolling-horizon 2 s smoother (streaming reference + exact vectorized replay)
# ---------------------------------------------------------------------------

class RollingSmoother:
    """Streaming causal rolling-horizon smoother (exact `P(s_k | y_{0 : now})` for
    `now - L <= k <= now`, permanently freezing `gamma_L[now - L]` as `now` advances).

    This is the reference on-device algorithm for iOS/Android (< 0.05 ms/tick).
    """

    def __init__(self, A: np.ndarray, prior: np.ndarray, lag_ticks: int = SETTLE_LAG_TICKS):
        self.A = np.asarray(A, dtype=np.float64)
        self.prior = np.asarray(prior, dtype=np.float64)
        self.S = len(self.prior)
        self.L = int(lag_ticks)
        self.k = -1
        self._alpha_buf: list[np.ndarray] = []
        self._b_buf: list[np.ndarray] = []

    def step(self, log_b_k: np.ndarray) -> tuple[int, np.ndarray]:
        """Ingest one 10 Hz log-emission vector `log_b_k [S]`.
        Returns `(k_start, tail_mode_probs [<= L + 1, 6])` covering ticks `[k_start .. now]`."""
        self.k += 1
        b = np.exp(log_b_k - float(np.max(log_b_k)))
        if self.k == 0:
            a = self.prior * b
        else:
            a = (self._alpha_buf[-1] @ self.A) * b
        s = float(a.sum())
        a = a / s if s > 0.0 else np.full(self.S, 1.0 / self.S)
        self._alpha_buf.append(a)
        self._b_buf.append(b)
        if len(self._alpha_buf) > self.L + 1:
            self._alpha_buf.pop(0)
            self._b_buf.pop(0)

        m = len(self._alpha_buf)
        k_start = self.k - m + 1
        tail_post = np.empty((m, self.S), dtype=np.float64)
        beta = np.ones(self.S, dtype=np.float64)
        tail_post[m - 1] = self._alpha_buf[m - 1]
        for i in range(m - 2, -1, -1):
            bt = self.A @ (self._b_buf[i + 1] * beta)
            sb = float(bt.sum())
            beta = bt / sb if sb > 0.0 else np.full(self.S, 1.0 / self.S)
            g = self._alpha_buf[i] * beta
            sg = float(g.sum())
            tail_post[i] = g / sg if sg > 0.0 else np.full(self.S, 1.0 / self.S)
        return k_start, se.mode_probs(tail_post)


def rolling_mode_probs(alpha: np.ndarray, b: np.ndarray, A: np.ndarray,
                       lag_ticks: int = SETTLE_LAG_TICKS) -> np.ndarray:
    """Exact vectorized rolling-horizon mode posteriors `mp_lag [lag_ticks + 1, T10, 6]`.

    Entry `mp_lag[d, j]` equals `mode_probs(P(s_j | y_{0 : min(j + d, T10 - 1)}))`.
    At wall-clock tick `now`, the coherent causal posterior for any `j <= now` is
    `mp_lag[min(now - j, lag_ticks), j]` — bit-identical to `RollingSmoother`.
    """
    T, S = alpha.shape
    mp_lag = np.empty((lag_ticks + 1, T, 6), dtype=np.float64)
    mp_lag[0] = se.mode_probs(alpha)
    if lag_ticks <= 0:
        return mp_lag
    beta = np.ones((T, S), dtype=np.float64)
    AT = A.T
    for d in range(1, lag_ticks + 1):
        y = b[1:] * beta[1:]
        nxt = y @ AT
        s = nxt.sum(axis=1, keepdims=True)
        beta[:-1] = np.where(s > 0.0, nxt / np.maximum(s, 1e-300), 1.0 / S)
        beta[-1] = 1.0
        g = alpha * beta
        sg = g.sum(axis=1, keepdims=True)
        post = np.where(sg > 0.0, g / np.maximum(sg, 1e-300), 1.0 / S)
        mp_lag[d] = se.mode_probs(post)
    return mp_lag


# ---------------------------------------------------------------------------
# Incremental Schmitt-trigger extraction on the rolling posterior
# ---------------------------------------------------------------------------

def _step_schmitt(
    mp_win: np.ndarray,
    j_start: int,
    cur: int,
    offset_k: int,
    t_now: float,
    dt: float = DT,
    enter_thresh: float = 0.65,
    exit_thresh: float = 0.35,
) -> tuple[int, list[tuple[int, se.DetectedEvent]]]:
    """Run Schmitt-trigger extraction over `mp_win[j_start:]` (where index `j` corresponds
    to global tick `offset_k + j`). Returns `(final_cur, [(global_k, DetectedEvent), ...])`."""
    out: list[tuple[int, se.DetectedEvent]] = []
    n = len(mp_win)
    p_stop_all = 1.0 - mp_win[:, MOVING]
    for j in range(j_start, n):
        p_row = mp_win[j]
        if float(p_row[cur]) > exit_thresh:
            continue
        k_glob = offset_k + j
        if cur == MOVING:
            p_stop = float(p_stop_all[j])
            if p_stop >= enter_thresh:
                nxt = 1 + int(np.argmax(p_row[1:]))
                t_local = se._crossing_time(p_stop_all, j, dt)
                t_est = offset_k * dt + t_local
                evs: list[se.DetectedEvent] = []
                se._emit_transition_events(cur, nxt, t_est, t_now, p_stop, evs)
                for ev in evs:
                    out.append((k_glob, ev))
                cur = nxt
                continue
        nxt = int(np.argmax(p_row))
        if nxt != cur and float(p_row[nxt]) >= enter_thresh:
            t_local = se._crossing_time(mp_win[:, nxt], j, dt)
            t_est = offset_k * dt + t_local
            evs = []
            se._emit_transition_events(cur, nxt, t_est, t_now, float(p_row[nxt]), evs)
            for ev in evs:
                out.append((k_glob, ev))
            cur = nxt
    return cur, out


# ---------------------------------------------------------------------------
# Stop-instance state machine
# ---------------------------------------------------------------------------

@dataclass
class StopInstance:
    """One real-time stop / hold timeline widget instance emitted by the causal tracker."""
    inst_id: int
    # First-detected (0-lag / initial live) and final settled (2 s lag) timestamps
    t_start_filt: float | None = None      # initial wheel_stop t_est when first detected
    t_start_detect: float | None = None    # wall-clock time when wheel_stop first appeared
    t_start_settled: float | None = None   # settled (2 s lag) wheel_stop t_est
    t_end_filt: float | None = None        # initial wheel_start t_est when first detected
    t_end_detect: float | None = None      # wall-clock time when wheel_start first appeared
    t_end_settled: float | None = None     # settled (2 s lag) wheel_start t_est
    t_first_event: float = math.nan        # earliest event timestamp on the widget (fallback if no wheel_stop)
    t_last_event: float = math.nan         # latest event timestamp on the widget
    t_visible: float = math.nan            # wall-clock time when widget became visible (ACTIVE)
    has_chime: bool = False                # open_start or close_start observed
    start_source: str = "wheel_stop"       # event kind that opened the instance ("wheel_stop", "open_start", ...)
    end_source: str = "open"               # "wheel_start", "v_fallback", or "eof"
    n_merges: int = 0                      # how many times FROZEN resumed into ACTIVE
    events_settled: list[se.DetectedEvent] = field(default_factory=list)
    # Filled retroactively by evaluator (or live by PF)
    dist_to_station_m: float = math.nan
    nearest_station: str = ""
    kind: str = "hold"                     # "station" or "hold"

    @property
    def lo(self) -> float:
        for t in (self.t_start_settled, self.t_start_filt, self.t_first_event):
            if t is not None and math.isfinite(t):
                return float(t)
        return math.nan

    @property
    def hi(self) -> float:
        for t in (self.t_end_settled, self.t_end_filt, self.t_last_event, self.lo):
            if t is not None and math.isfinite(t):
                return float(t)
        return math.nan


@dataclass
class _WorkingInstance:
    inst_id: int
    state: str  # "PENDING" | "ACTIVE" | "FROZEN"
    k_open_min: int  # earliest global tick belonging to this instance
    t_opened_wall: float
    t_visible: float = math.nan
    t_start_filt: float | None = None
    t_start_detect: float | None = None
    t_end_filt: float | None = None
    t_end_detect: float | None = None
    # Frozen events that belong to this instance (immutable once k <= now - L)
    frozen_evs: list[tuple[int, se.DetectedEvent]] = field(default_factory=list)
    # Tracking while FROZEN
    freeze_wall: float = math.nan
    freeze_dist_m: float = 0.0
    freeze_v_peak: float = 0.0
    # High-speed fallback tracking while ACTIVE
    fast_ticks: int = 0
    seen_slow: bool = False
    end_source: str = "open"
    n_merges: int = 0


def simulate_timeline(
    mp_lag: np.ndarray,
    v_1hz_causal: np.ndarray,
    p_near_station_1hz: np.ndarray | None = None,
    *,
    lag_ticks: int = SETTLE_LAG_TICKS,
    hold_confirm_s: float = HOLD_CONFIRM_S,
    force_close_v: float = FORCE_CLOSE_V,
    force_close_s: float = FORCE_CLOSE_S,
    merge_dist_m: float = MERGE_DIST_M,
    merge_max_v: float = MERGE_MAX_V,
) -> list[StopInstance]:
    """Run the causal 10 Hz rolling-horizon stop-timeline state machine over one ride.

    Parameters
    ----------
    mp_lag : `[lag_ticks + 1, T10, 6]`
        Rolling-horizon mode posteriors from `rolling_mode_probs` (strictly causal).
    v_1hz_causal : `[T]`
        Causal 1 Hz filtered speed `alpha_now @ V`; tick `now` reads second `now // 10 - 1`.
    p_near_station_1hz : optional `[T]`
        Causal 1 Hz PF marginal probability of being within `STATION_TOL_M` of a served
        station; when `>= STATION_P_MIN`, allows immediate visibility before a chime.
    """
    L = int(lag_ticks)
    T10 = mp_lag.shape[1]
    T1 = len(v_1hz_causal)
    if T10 == 0:
        return []

    cur_frozen = int(np.argmax(mp_lag[min(L, T10 - 1), 0]))
    k_frozen = 0  # last tick permanently frozen into `mp_lag[L]`

    # Frozen events emitted at ticks <= k_frozen
    all_frozen_evs: list[tuple[int, se.DetectedEvent]] = []
    # Global tick through which past events have already been consumed by archived/discarded instances
    k_consumed = -1
    # Current working instance (or None if IDLE)
    cur_inst: _WorkingInstance | None = None
    finished: list[StopInstance] = []
    next_id = 1

    # Reusable buffer for the rolling tail window `[win_lo .. now]`
    mp_buf = np.empty((L + LOOKBACK + 2, 6), dtype=np.float64)
    force_close_ticks = max(1, int(round(force_close_s * HZ)))

    def _finalize(w: _WorkingInstance, cur_live_evs: list[tuple[int, se.DetectedEvent]],
                  end_source: str | None = None, force_t_end: float | None = None,
                  max_k_excl: int | None = None) -> int:
        """Archive `w` (if ACTIVE/FROZEN) and return the last global tick consumed."""
        live_part = [
            pair for pair in cur_live_evs
            if pair[0] >= w.k_open_min and (max_k_excl is None or pair[0] < max_k_excl)
        ]
        froz_part = [
            pair for pair in w.frozen_evs
            if max_k_excl is None or pair[0] < max_k_excl
        ]
        evs_all = froz_part + live_part
        last_k = max((k_e for k_e, _ in evs_all), default=w.k_open_min)
        if w.state == "PENDING" or not evs_all:
            return last_k
        evs = [e for _, e in evs_all]
        open_evs_f = [e for e in evs if e.kind in STOP_OPEN_KINDS]
        ws_evs = [e for e in open_evs_f if e.kind == "wheel_stop"]
        first_open_ev = ws_evs[0] if ws_evs else (open_evs_f[0] if open_evs_f else evs[0])
        last_wd_k = max((k_e for k_e, e in evs_all if e.kind == "wheel_start"), default=-1)
        last_op_k = max((k_e for k_e, e in evs_all if e.kind in STOP_OPEN_KINDS), default=-1)
        departed_final = (last_wd_k >= 0) and (last_wd_k >= last_op_k)
        wd_final = [e for k_e, e in evs_all if e.kind == "wheel_start" and k_e == last_wd_k] if departed_final else []
        t_start_set = first_open_ev.t_est
        t_end_set = wd_final[-1].t_est if wd_final else force_t_end
        t_end_f = w.t_end_filt if (w.t_end_filt is not None and departed_final) else force_t_end
        t_end_d = w.t_end_detect if (w.t_end_detect is not None and departed_final) else force_t_end
        src = end_source if end_source is not None else (
            "wheel_start" if wd_final else (w.end_source if w.end_source != "open" else "eof")
        )
        finished.append(StopInstance(
            inst_id=w.inst_id,
            t_start_filt=w.t_start_filt,
            t_start_detect=w.t_start_detect,
            t_start_settled=t_start_set,
            t_end_filt=t_end_f,
            t_end_detect=t_end_d,
            t_end_settled=t_end_set,
            t_first_event=min(e.t_est for e in evs),
            t_last_event=max(e.t_est for e in evs),
            t_visible=w.t_visible,
            has_chime=any(e.kind in CHIME_KINDS for e in evs),
            start_source=first_open_ev.kind,
            end_source=src,
            n_merges=w.n_merges,
            events_settled=evs,
        ))
        return last_k

    last_live_evs: list[tuple[int, se.DetectedEvent]] = []

    for now in range(1, T10):
        t_now = (now + 1) * DT  # end of 0.1 s bin `now`
        t_sec = now // HZ
        v_now = float(v_1hz_causal[min(t_sec - 1, T1 - 1)]) if (t_sec >= 1 and T1 > 0) else 0.0
        p_near_st = (
            float(p_near_station_1hz[min(t_sec - 1, T1 - 1)])
            if (p_near_station_1hz is not None and t_sec >= 1 and T1 > 0) else 0.0
        )

        # 1. Advance frozen boundary by 1 tick when `now - L > k_frozen`
        new_k_frozen = now - L
        if new_k_frozen > k_frozen:
            win_lo = max(0, k_frozen + 1 - LOOKBACK)
            win_slice = mp_lag[L, win_lo:new_k_frozen + 1]
            j_s = (k_frozen + 1) - win_lo
            cur_frozen, newly_frozen = _step_schmitt(
                win_slice, j_s, cur_frozen, win_lo, t_now, dt=DT,
            )
            if newly_frozen:
                all_frozen_evs.extend(newly_frozen)
                if cur_inst is not None:
                    for k_ev, ev in newly_frozen:
                        if k_ev >= cur_inst.k_open_min:
                            cur_inst.frozen_evs.append((k_ev, ev))
            k_frozen = new_k_frozen

        # 2. Build coherent rolling tail `[win_lo .. now]` and extract live events
        win_lo = max(0, k_frozen + 1 - LOOKBACK)
        win_len = now - win_lo + 1
        n_pre = max(0, min(k_frozen, now) - win_lo + 1)
        if n_pre > 0:
            mp_buf[:n_pre] = mp_lag[L, win_lo:win_lo + n_pre]
        for j_off in range(n_pre, win_len):
            j_glob = win_lo + j_off
            d = now - j_glob
            mp_buf[j_off] = mp_lag[d, j_glob]

        j_live_start = (k_frozen + 1) - win_lo
        _, live_evs = _step_schmitt(
            mp_buf[:win_len], j_live_start, cur_frozen, win_lo, t_now, dt=DT,
        )
        last_live_evs = live_evs

        # 3. Update stop-instance state machine
        if cur_inst is not None:
            inst_live = [pair for pair in live_evs if pair[0] >= cur_inst.k_open_min]
            inst_evs = cur_inst.frozen_evs + inst_live

            # If rolling smoother erased ALL events of an unsettled instance, dismiss cleanly
            if not inst_evs:
                cur_inst = None
                continue

            has_chime_now = any(e.kind in CHIME_KINDS for _, e in inst_evs)
            open_now = [(k_e, e) for k_e, e in inst_evs if e.kind in STOP_OPEN_KINDS]
            ws_now = [(k_e, e) for k_e, e in open_now if e.kind == "wheel_stop"]

            # Record first-detected (0-lag) instance start if not yet captured
            if cur_inst.t_start_filt is None and open_now:
                first_ev = ws_now[0][1] if ws_now else open_now[0][1]
                cur_inst.t_start_filt = first_ev.t_est
                cur_inst.t_start_detect = t_now

            last_wd_idx = max((i for i, (_, e) in enumerate(inst_evs) if e.kind == "wheel_start"), default=-1)
            last_wd_k = inst_evs[last_wd_idx][0] if last_wd_idx >= 0 else -1
            last_open_k = max((k_e for k_e, e in inst_evs if e.kind in STOP_OPEN_KINDS), default=-1)
            is_departed = (last_wd_k >= 0) and (last_wd_k >= last_open_k)

            if cur_inst.state == "PENDING":
                if is_departed and not has_chime_now:
                    # Brief chimeless blip ended before HOLD_CONFIRM_S -> discard silently
                    k_consumed = max(k_consumed, last_wd_k)
                    cur_inst = None
                    continue
                t_ref_start = ws_now[0][1].t_est if ws_now else inst_evs[0][1].t_est
                if has_chime_now or p_near_st >= STATION_P_MIN or (t_now - t_ref_start) >= hold_confirm_s:
                    cur_inst.state = "ACTIVE"
                    cur_inst.t_visible = t_now

            if cur_inst.state == "ACTIVE":
                if is_departed:
                    cur_inst.state = "FROZEN"
                    cur_inst.end_source = "wheel_start"
                    cur_inst.freeze_wall = t_now
                    cur_inst.freeze_dist_m = 0.0
                    cur_inst.freeze_v_peak = v_now
                    cur_inst.fast_ticks = 0
                    if cur_inst.t_end_filt is None:
                        cur_inst.t_end_filt = inst_evs[last_wd_idx][1].t_est
                        cur_inst.t_end_detect = t_now
                else:
                    if v_now < FORCE_CLOSE_SLOW_V:
                        cur_inst.seen_slow = True
                    # Only arm v_fallback after 1 Hz speed actually dropped to slow (or >= 10 s dwell),
                    # and never while actively inside a door chime (prevents splitting Stop #0 while
                    # 1 Hz v_filt decays down from 30+ m/s on boarding).
                    cur_mode_now = int(np.argmax(mp_buf[win_len - 1]))
                    in_chime_now = cur_mode_now in (OPEN_CHIME, CLOSE_CHIME)
                    armed = cur_inst.seen_slow or (t_now - cur_inst.t_opened_wall) >= FORCE_CLOSE_MIN_AGE_S
                    if armed and (not in_chime_now) and v_now >= force_close_v:
                        cur_inst.fast_ticks += 1
                    else:
                        cur_inst.fast_ticks = 0
                    if cur_inst.fast_ticks >= force_close_ticks:
                        last_k = _finalize(cur_inst, live_evs, end_source="v_fallback", force_t_end=t_now)
                        k_consumed = max(k_consumed, last_k, now)
                        cur_inst = None
                        continue

            elif cur_inst.state == "FROZEN":
                if last_wd_idx < 0:
                    # Rolling smoother erased the departure within settle lag -> seamlessly resume
                    cur_inst.state = "ACTIVE"
                    cur_inst.t_end_filt = None
                    cur_inst.t_end_detect = None
                    cur_inst.end_source = "open"
                    cur_inst.freeze_wall = math.nan
                    cur_inst.freeze_dist_m = 0.0
                    cur_inst.freeze_v_peak = 0.0
                else:
                    cur_inst.freeze_dist_m += max(v_now, 0.0) * DT
                    cur_inst.freeze_v_peak = max(cur_inst.freeze_v_peak, v_now)

                    if last_open_k > last_wd_k:
                        new_evs_after = [p for p in inst_evs if p[0] > last_wd_k]
                        new_has_chime = any(e.kind in CHIME_KINDS for _, e in new_evs_after)
                        can_merge = (
                            cur_inst.freeze_dist_m < merge_dist_m
                            and (new_has_chime or cur_inst.freeze_v_peak < merge_max_v)
                        )
                        if can_merge:
                            cur_inst.state = "ACTIVE"
                            cur_inst.t_end_filt = None
                            cur_inst.t_end_detect = None
                            cur_inst.end_source = "open"
                            cur_inst.freeze_wall = math.nan
                            cur_inst.freeze_dist_m = 0.0
                            cur_inst.freeze_v_peak = 0.0
                            cur_inst.n_merges += 1
                        else:
                            k_split = new_evs_after[0][0]
                            last_k = _finalize(cur_inst, live_evs, max_k_excl=k_split)
                            k_consumed = max(k_consumed, last_k)
                            new_open = [e for _, e in new_evs_after if e.kind in STOP_OPEN_KINDS]
                            new_ws = [e for e in new_open if e.kind == "wheel_stop"]
                            first_new = new_ws[0] if new_ws else (new_open[0] if new_open else None)
                            imm = new_has_chime or p_near_st >= STATION_P_MIN
                            cur_inst = _WorkingInstance(
                                inst_id=next_id,
                                state="ACTIVE" if imm else "PENDING",
                                k_open_min=k_split,
                                t_opened_wall=t_now,
                                t_visible=t_now if imm else math.nan,
                                t_start_filt=first_new.t_est if first_new is not None else None,
                                t_start_detect=t_now if first_new is not None else None,
                                frozen_evs=[p for p in all_frozen_evs if p[0] >= k_split],
                            )
                            next_id += 1
                    elif cur_inst.freeze_dist_m >= merge_dist_m and inst_evs[last_wd_idx][0] <= k_frozen:
                        last_k = _finalize(cur_inst, live_evs)
                        k_consumed = max(k_consumed, last_k)
                        cur_inst = None

        if cur_inst is None:
            # Look for any unconsumed stop-opening event (frozen or live)
            unconsumed_f = [p for p in all_frozen_evs if p[0] > k_consumed]
            unconsumed_l = [p for p in live_evs if p[0] > k_consumed]
            unconsumed = unconsumed_f + unconsumed_l
            open_evs = [p for p in unconsumed if p[1].kind in STOP_OPEN_KINDS]
            if open_evs:
                first_k = open_evs[0][0]
                # Allow retroactively recovered wheel_stop in the settle window before open_start
                k_min = max(k_consumed + 1, first_k - L)
                cand_evs = [p for p in unconsumed if p[0] >= k_min]
                # Don't open if this unconsumed stretch already ended with a chimeless wheel_start
                last_wd_c_k = max((k_e for k_e, e in cand_evs if e.kind == "wheel_start"), default=-1)
                last_op_c_k = max((k_e for k_e, e in cand_evs if e.kind in STOP_OPEN_KINDS), default=-1)
                has_ch_c = any(e.kind in CHIME_KINDS for _, e in cand_evs)
                if last_wd_c_k >= 0 and last_wd_c_k >= last_op_c_k and not has_ch_c:
                    k_consumed = max(k_consumed, last_wd_c_k)
                else:
                    open_c = [e for _, e in cand_evs if e.kind in STOP_OPEN_KINDS]
                    ws_c = [e for e in open_c if e.kind == "wheel_stop"]
                    first_c = ws_c[0] if ws_c else (open_c[0] if open_c else None)
                    imm = has_ch_c or p_near_st >= STATION_P_MIN
                    cur_inst = _WorkingInstance(
                        inst_id=next_id,
                        state="ACTIVE" if imm else "PENDING",
                        k_open_min=k_min,
                        t_opened_wall=t_now,
                        t_visible=t_now if imm else math.nan,
                        t_start_filt=first_c.t_est if first_c is not None else None,
                        t_start_detect=t_now if first_c is not None else None,
                        frozen_evs=[p for p in all_frozen_evs if p[0] >= k_min],
                    )
                    next_id += 1

    # End-of-ride flush
    if cur_inst is not None:
        _finalize(cur_inst, last_live_evs)
    return finished


# ---------------------------------------------------------------------------
# Retroactive station vs hold classification (for offline evaluation)
# ---------------------------------------------------------------------------

def classify_instances_retroactive(
    instances: list[StopInstance],
    res1: infer1hz.Result,
    f1: dict,
    *,
    station_tol_m: float = STATION_TOL_M,
    use_chime_rule: bool = True,
) -> pfmod.HindsightResult:
    """Annotate each `StopInstance` with `dist_to_station_m` and `kind` (`"station"` or `"hold"`)
    using the offline hindsight PF's continuous track position `s_smooth`."""
    hs = pfmod.localise_hindsight(res1, f1)
    tr = trackmod.load()
    T = len(res1.v)
    has_track = hs.loc.path_dir in (0, 1) and len(hs.s_smooth) == T
    stands = tr.stand(trackmod.SOUTH if hs.loc.path_dir == 0 else trackmod.NORTH) if has_track else None

    for inst in instances:
        t_ref = 0.5 * (inst.lo + inst.hi) if (math.isfinite(inst.lo) and math.isfinite(inst.hi)) else inst.lo
        d_m = math.nan
        near_name = ""
        if has_track and stands is not None and math.isfinite(t_ref):
            idx = int(np.clip(round(t_ref), 0, T - 1))
            s_val = float(hs.s_smooth[idx])
            if math.isfinite(s_val):
                dists = np.abs(stands - s_val)
                j = int(np.nanargmin(dists))
                d_m = float(dists[j])
                near_name = str(tr.stations[j])
        inst.dist_to_station_m = d_m
        inst.nearest_station = near_name
        if math.isfinite(d_m):
            near_st = d_m <= station_tol_m
            if use_chime_rule:
                is_station = near_st or (inst.has_chime and d_m <= STATION_CHIME_MAX_M)
            else:
                is_station = near_st
        else:
            is_station = inst.has_chime if use_chime_rule else False
        inst.kind = "station" if is_station else "hold"
    return hs


# ---------------------------------------------------------------------------
# Ground truth & greedy 1-to-1 evaluation
# ---------------------------------------------------------------------------

@dataclass
class GroundTruthStop:
    kind: str  # "station" | "hold"
    lo: float
    hi: float
    place: str = ""
    t_start: float | None = None
    t_end: float | None = None
    t_start_manual: float | None = None
    t_end_manual: float | None = None


def heard_chime_window(f1: dict) -> tuple[float, float] | None:
    """Return `(t_first, t_last)` spanning the first and last actually heard 2-s door chimes
    (`along.chime_flags`), or `None` if no door chime was heard in the recording."""
    oc2, cc2 = along.chime_flags(f1["open_chime"], f1["close_chime"])
    ch = np.flatnonzero(oc2 | cc2)
    if len(ch) == 0:
        return None
    return float(ch[0]), float(ch[-1]) + 1.0


def _ground_truth_stops_and_holds(
    rid: str,
    chime_window: tuple[float, float] | None = None,
) -> tuple[list[GroundTruthStop], list[tuple[float, float]]]:
    stops = label_load.stops(rid)
    holds = label_load.holds(rid)
    modes_ov = label_load.modes(rid)

    gts: list[GroundTruthStop] = []
    ignore: list[tuple[float, float]] = []

    if chime_window is not None:
        t_win0, t_win1 = chime_window
        ignore.append((-1e9, t_win0))
        ignore.append((t_win1, 1e9))
    elif stops:
        t_win0 = float(stops[0].times.min()) - se.MATCH_TOL_S
        t_win1 = float(stops[-1].times.max()) + se.MATCH_TOL_S
        ignore.append((-1e9, t_win0))
        ignore.append((t_win1, 1e9))
    else:
        t_win0, t_win1 = -1e9, 1e9

    def _in_win(t: float | None) -> float | None:
        if t is None or not math.isfinite(t):
            return None
        if chime_window is not None and not (t_win0 <= t <= t_win1):
            return None
        return float(t)

    for st in stops:
        ts = st.times
        if len(ts) == 0:
            continue
        lo, hi = float(ts.min()), float(ts.max())
        if hi < t_win0 or lo > t_win1:
            continue
        gts.append(GroundTruthStop(
            kind="station",
            lo=lo,
            hi=hi,
            place=str(st.station),
            t_start=_in_win(float(st.t_arrive) if np.isfinite(st.t_arrive) else None),
            t_end=_in_win(float(st.t_depart) if np.isfinite(st.t_depart) else None),
            t_start_manual=_in_win(float(st.t_arrive_manual) if np.isfinite(st.t_arrive_manual) else None),
            t_end_manual=_in_win(float(st.t_depart_manual) if np.isfinite(st.t_depart_manual) else None),
        ))

    for h in holds:
        lo, hi = float(h.t_start), float(h.t_end)
        if hi < t_win0 or lo > t_win1:
            continue
        gts.append(GroundTruthStop(
            kind="hold",
            lo=lo,
            hi=hi,
            place=str(h.leg),
            t_start=_in_win(lo),
            t_end=_in_win(hi),
        ))

    for a, b, name in modes_ov:
        if name == "unknown":
            ignore.append((a - 2.0, b + 2.0))

    return gts, ignore


def _overlaps_any_ignore(lo: float, hi: float, ignore: list[tuple[float, float]]) -> bool:
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return True
    mid = 0.5 * (lo + hi)
    return any(a <= mid <= b for a, b in ignore)


def _interval_match_dist(g: GroundTruthStop, p: StopInstance) -> float | None:
    """Return closeness score (seconds) if `(g, p)` can match, else `None`."""
    p_lo, p_hi = p.lo, p.hi
    if not (math.isfinite(p_lo) and math.isfinite(p_hi)):
        return None
    gap = max(0.0, max(g.lo, p_lo) - min(g.hi, p_hi))
    if gap > MATCH_GAP_TOL_S:
        return None
    if g.t_start is not None and p.t_start_settled is not None:
        return abs(p.t_start_settled - g.t_start)
    if g.t_end is not None and p.t_end_settled is not None:
        return abs(p.t_end_settled - g.t_end)
    return abs(0.5 * (p_lo + p_hi) - 0.5 * (g.lo + g.hi))


def evaluate_ride_timeline(
    rid: str,
    instances: list[StopInstance],
    ride_duration_s: float,
    chime_window: tuple[float, float] | None = None,
) -> dict:
    """Greedily match `instances` to labelled station stops and holds (same type only),
    restricted to `chime_window` (between first and last actually heard door chimes)."""
    gts, ignore = _ground_truth_stops_and_holds(rid, chime_window=chime_window)
    if chime_window is not None:
        w0, w1 = chime_window
        eval_instances = [p for p in instances if math.isfinite(p.lo) and math.isfinite(p.hi) and p.hi >= w0 and p.lo <= w1]
    else:
        eval_instances = instances
    out: dict[str, dict] = {
        "_meta": {
            "rid": rid,
            "ride_s": ride_duration_s,
            "n_merges": sum(i.n_merges for i in eval_instances),
            "n_v_fallback": sum(1 for i in eval_instances if i.end_source == "v_fallback"),
        }
    }

    for kind in ("station", "hold"):
        g_list = [g for g in gts if g.kind == kind]
        p_list = [p for p in eval_instances if p.kind == kind]

        pairs: list[tuple[float, int, int]] = []
        for gi, g in enumerate(g_list):
            for pi, p in enumerate(p_list):
                d = _interval_match_dist(g, p)
                if d is not None:
                    pairs.append((d, gi, pi))
        pairs.sort()

        used_g: set[int] = set()
        used_p: set[int] = set()
        start_filt, start_set, start_lat = [], [], []
        end_filt, end_set, end_lat = [], [], []
        man_start_filt, man_start_set, man_start_lat = [], [], []
        man_end_filt, man_end_set, man_end_lat = [], [], []
        n_start_gt = sum(1 for g in g_list if g.t_start is not None)
        n_end_gt = sum(1 for g in g_list if g.t_end is not None)
        n_man_start_gt = sum(1 for g in g_list if g.t_start_manual is not None)
        n_man_end_gt = sum(1 for g in g_list if g.t_end_manual is not None)

        for _, gi, pi in pairs:
            if gi in used_g or pi in used_p:
                continue
            used_g.add(gi)
            used_p.add(pi)
            g = g_list[gi]
            p = p_list[pi]

            if g.t_start is not None:
                if p.t_start_filt is not None:
                    start_filt.append(p.t_start_filt - g.t_start)
                if p.t_start_settled is not None:
                    start_set.append(p.t_start_settled - g.t_start)
                if p.t_start_detect is not None:
                    start_lat.append(p.t_start_detect - g.t_start)
            if g.t_end is not None:
                if p.t_end_filt is not None:
                    end_filt.append(p.t_end_filt - g.t_end)
                if p.t_end_settled is not None:
                    end_set.append(p.t_end_settled - g.t_end)
                if p.t_end_detect is not None:
                    end_lat.append(p.t_end_detect - g.t_end)

            if g.t_start_manual is not None:
                if p.t_start_filt is not None and abs(p.t_start_filt - g.t_start_manual) <= MANUAL_MATCH_TOL_S:
                    man_start_filt.append(p.t_start_filt - g.t_start_manual)
                if p.t_start_settled is not None and abs(p.t_start_settled - g.t_start_manual) <= MANUAL_MATCH_TOL_S:
                    man_start_set.append(p.t_start_settled - g.t_start_manual)
                if p.t_start_detect is not None and abs(p.t_start_detect - g.t_start_manual) <= MANUAL_MATCH_TOL_S:
                    man_start_lat.append(p.t_start_detect - g.t_start_manual)
            if g.t_end_manual is not None:
                if p.t_end_filt is not None and abs(p.t_end_filt - g.t_end_manual) <= MANUAL_MATCH_TOL_S:
                    man_end_filt.append(p.t_end_filt - g.t_end_manual)
                if p.t_end_settled is not None and abs(p.t_end_settled - g.t_end_manual) <= MANUAL_MATCH_TOL_S:
                    man_end_set.append(p.t_end_settled - g.t_end_manual)
                if p.t_end_detect is not None and abs(p.t_end_detect - g.t_end_manual) <= MANUAL_MATCH_TOL_S:
                    man_end_lat.append(p.t_end_detect - g.t_end_manual)

        n_fp = sum(
            1 for pi, p in enumerate(p_list)
            if pi not in used_p and not _overlaps_any_ignore(p.lo, p.hi, ignore)
        )
        out[kind] = {
            "n_gt": len(g_list),
            "n_hit": len(used_g),
            "n_fn": len(g_list) - len(used_g),
            "n_fp": n_fp,
            "n_start_gt": n_start_gt,
            "n_end_gt": n_end_gt,
            "n_man_start_gt": n_man_start_gt,
            "n_man_end_gt": n_man_end_gt,
            "start_filt": start_filt,
            "start_settled": start_set,
            "start_lat": start_lat,
            "end_filt": end_filt,
            "end_settled": end_set,
            "end_lat": end_lat,
            "man_start_filt": man_start_filt,
            "man_start_settled": man_start_set,
            "man_start_lat": man_start_lat,
            "man_end_filt": man_end_filt,
            "man_end_settled": man_end_set,
            "man_end_lat": man_end_lat,
        }
    return out


# ---------------------------------------------------------------------------
# 10-fold CV runner & summary printer
# ---------------------------------------------------------------------------

def _r2(x: float | None) -> float | None:
    return None if (x is None or not math.isfinite(x)) else round(float(x), 2)


def export_ride_and_table_rows(
    rid: str,
    instances: list[StopInstance],
    chime_window: tuple[float, float] | None,
) -> tuple[list[dict], list[dict]]:
    """Build `(ride_meta_instances, stops_table_rows)` for `psf-view`.

    `ride_meta_instances` has every inferred `StopInstance` on the ride (tagged `"paired"`,
    `"fp"`, or `"outside"` relative to `chime_window` and ignore spans) for the ride page's
    `Stop instances` row in the Labels section.

    `stops_table_rows` has one row per matched `(label, instance)` pair (`"paired"`), every
    unmatched label (`"fn"`), and every unmatched in-window instance (`"fp"`) for the
    `#/stops` page.
    """
    gts, ignore = _ground_truth_stops_and_holds(rid, chime_window=chime_window)
    in_win_ids: set[int] = set()
    if chime_window is not None:
        w0, w1 = chime_window
        for p in instances:
            if math.isfinite(p.lo) and math.isfinite(p.hi) and p.hi >= w0 and p.lo <= w1:
                in_win_ids.add(p.inst_id)
    else:
        for p in instances:
            if math.isfinite(p.lo) and math.isfinite(p.hi):
                in_win_ids.add(p.inst_id)

    matched_by_inst: dict[int, GroundTruthStop] = {}
    table_rows: list[dict] = []
    row_seq = 0

    for kind in ("station", "hold"):
        g_list = [g for g in gts if g.kind == kind]
        p_list = [p for p in instances if p.kind == kind and p.inst_id in in_win_ids]

        pairs: list[tuple[float, int, int]] = []
        for gi, g in enumerate(g_list):
            for pi, p in enumerate(p_list):
                d = _interval_match_dist(g, p)
                if d is not None:
                    pairs.append((d, gi, pi))
        pairs.sort()

        used_g: set[int] = set()
        used_p: set[int] = set()
        for _, gi, pi in pairs:
            if gi in used_g or pi in used_p:
                continue
            used_g.add(gi)
            used_p.add(pi)
            g = g_list[gi]
            p = p_list[pi]
            matched_by_inst[p.inst_id] = g
            t0 = min(g.lo, p.lo) if math.isfinite(p.lo) else g.lo
            t1 = max(g.hi, p.hi) if math.isfinite(p.hi) else g.hi
            table_rows.append({
                "row_id": f"{rid}|{row_seq}",
                "ride": rid,
                "kind": kind,
                "status": "paired",
                "place": g.place,
                "t0": _r2(t0),
                "t1": _r2(t1),
                "duration_s": _r2(max(g.hi - g.lo, 0.0)),
                "dist_m": round(p.dist_to_station_m, 1) if math.isfinite(p.dist_to_station_m) else None,
                "has_chime": bool(p.has_chime),
                "merges": int(p.n_merges),
                "start_source": p.start_source,
                "end_source": p.end_source,
                "start_err_filt": _r2(p.t_start_filt - g.t_start) if (g.t_start is not None and p.t_start_filt is not None) else None,
                "start_err_settled": _r2(p.t_start_settled - g.t_start) if (g.t_start is not None and p.t_start_settled is not None) else None,
                "start_lat": _r2(p.t_start_detect - g.t_start) if (g.t_start is not None and p.t_start_detect is not None) else None,
                "end_err_filt": _r2(p.t_end_filt - g.t_end) if (g.t_end is not None and p.t_end_filt is not None) else None,
                "end_err_settled": _r2(p.t_end_settled - g.t_end) if (g.t_end is not None and p.t_end_settled is not None) else None,
                "end_lat": _r2(p.t_end_detect - g.t_end) if (g.t_end is not None and p.t_end_detect is not None) else None,
            })
            row_seq += 1

        # Unpaired ground-truth labels (FN)
        for gi, g in enumerate(g_list):
            if gi in used_g:
                continue
            table_rows.append({
                "row_id": f"{rid}|{row_seq}",
                "ride": rid,
                "kind": kind,
                "status": "fn",
                "place": g.place,
                "t0": _r2(g.lo),
                "t1": _r2(g.hi),
                "duration_s": _r2(max(g.hi - g.lo, 0.0)),
                "dist_m": None,
                "has_chime": None,
                "merges": None,
                "start_source": None,
                "end_source": None,
                "start_err_filt": None,
                "start_err_settled": None,
                "start_lat": None,
                "end_err_filt": None,
                "end_err_settled": None,
                "end_lat": None,
            })
            row_seq += 1

        # Unpaired inferred instances (FP)
        for pi, p in enumerate(p_list):
            if pi in used_p or _overlaps_any_ignore(p.lo, p.hi, ignore):
                continue
            table_rows.append({
                "row_id": f"{rid}|{row_seq}",
                "ride": rid,
                "kind": kind,
                "status": "fp",
                "place": p.nearest_station if (p.nearest_station and math.isfinite(p.dist_to_station_m) and p.dist_to_station_m <= STATION_CHIME_MAX_M) else "",
                "t0": _r2(p.lo),
                "t1": _r2(p.hi),
                "duration_s": _r2(max(p.hi - p.lo, 0.0)),
                "dist_m": round(p.dist_to_station_m, 1) if math.isfinite(p.dist_to_station_m) else None,
                "has_chime": bool(p.has_chime),
                "merges": int(p.n_merges),
                "start_source": p.start_source,
                "end_source": p.end_source,
                "start_err_filt": None,
                "start_err_settled": None,
                "start_lat": None,
                "end_err_filt": None,
                "end_err_settled": None,
                "end_lat": None,
            })
            row_seq += 1

    table_rows.sort(key=lambda r: (r["t0"] if r["t0"] is not None else 0.0))

    ride_meta_insts: list[dict] = []
    for p in instances:
        g = matched_by_inst.get(p.inst_id)
        if g is not None:
            status = "paired"
        elif p.inst_id not in in_win_ids or _overlaps_any_ignore(p.lo, p.hi, ignore):
            status = "outside"
        else:
            status = "fp"
        ride_meta_insts.append({
            "id": int(p.inst_id),
            "kind": p.kind,
            "status": status,
            "place": g.place if g is not None else (p.nearest_station if math.isfinite(p.dist_to_station_m) and p.dist_to_station_m <= STATION_CHIME_MAX_M else ""),
            "lo": _r2(p.lo),
            "hi": _r2(p.hi),
            "t_start_filt": _r2(p.t_start_filt),
            "t_start_detect": _r2(p.t_start_detect),
            "t_start_settled": _r2(p.t_start_settled),
            "t_end_filt": _r2(p.t_end_filt),
            "t_end_detect": _r2(p.t_end_detect),
            "t_end_settled": _r2(p.t_end_settled),
            "start_source": p.start_source,
            "end_source": p.end_source,
            "has_chime": bool(p.has_chime),
            "dist_m": round(p.dist_to_station_m, 1) if math.isfinite(p.dist_to_station_m) else None,
            "merges": int(p.n_merges),
            "start_err_filt": _r2(p.t_start_filt - g.t_start) if (g is not None and g.t_start is not None and p.t_start_filt is not None) else None,
            "start_err_settled": _r2(p.t_start_settled - g.t_start) if (g is not None and g.t_start is not None and p.t_start_settled is not None) else None,
            "end_err_filt": _r2(p.t_end_filt - g.t_end) if (g is not None and g.t_end is not None and p.t_end_filt is not None) else None,
            "end_err_settled": _r2(p.t_end_settled - g.t_end) if (g is not None and g.t_end is not None and p.t_end_settled is not None) else None,
            "events": [{"k": e.kind, "t": _r2(e.t_est), "td": _r2(e.t_detect)} for e in p.events_settled],
        })
    return ride_meta_insts, table_rows


def causal_instances(p10: dict, f10: dict, f1: dict, res1: infer1hz.Result,
                     hold_confirm_s: float = HOLD_CONFIRM_S) -> list[StopInstance]:
    """The stop instances the live tracker finds in one ride, from causal features only."""
    T10 = len(f10["open_p1"])
    A = se.transition_matrix(p10)
    a_c, h_c, pg_c = se.project_accel_causal(f10, f1, res1)
    pf_c, pfc_c, ps_c, ro_c = se.context_1hz_causal(res1, T10)
    ll_c = se.log_emissions(p10, f10, a_c, h_c, pg_c, pf_c, pfc_c, ps_c, ro_c, use_offline_sway=False)
    alpha, b_c = se.forward_filter(ll_c, A, se.initial_prior())
    mp_lag = rolling_mode_probs(alpha, b_c, A, lag_ticks=SETTLE_LAG_TICKS)
    al = res1.alpha_now if res1.alpha_now is not None else res1.alpha
    return simulate_timeline(mp_lag, al @ states1hz.V, lag_ticks=SETTLE_LAG_TICKS, hold_confirm_s=hold_confirm_s)


def _eval_one_ride(args: tuple[str, dict, infer1hz.Result, float, float, Path | None]) -> tuple[dict, dict, list[dict]]:
    from model import ride_view
    rid, p10, res1, hold_confirm_s, station_tol_m, run = args
    f10 = frames10hz.load(rid, check=False)
    f1 = frames.load(rid, check=False, exclude=("tone_spec", "accel_spec"))
    instances = causal_instances(p10, f10, f1, res1, hold_confirm_s)

    chime_win = heard_chime_window(f1)
    if chime_win is not None:
        ride_s = max(chime_win[1] - chime_win[0], 0.0)
    else:
        stops = label_load.stops(rid)
        ride_s = float(stops[-1].times.max() - stops[0].times.min()) if stops else float(len(res1.v))

    # Primary classification: chime (within 400 m) OR dist <= station_tol_m
    classify_instances_retroactive(instances, res1, f1, station_tol_m=station_tol_m, use_chime_rule=True)
    ev_primary = evaluate_ride_timeline(rid, instances, ride_s, chime_window=chime_win)

    table_rows: list[dict] = []
    if run is not None:
        ride_meta_insts, table_rows = export_ride_and_table_rows(rid, instances, chime_win)
        ride_view.write_stop_instances(rid, ride_meta_insts, run)

    # Distance-only ablation: dist <= station_tol_m (reuses computed dist_to_station_m)
    for inst in instances:
        inst.kind = "station" if (math.isfinite(inst.dist_to_station_m) and inst.dist_to_station_m <= station_tol_m) else "hold"
    ev_dist_only = evaluate_ride_timeline(rid, instances, ride_s, chime_window=chime_win)
    return ev_primary, ev_dist_only, table_rows


def run_cv_for_run(
    ids: list[str],
    folds: list[list[str]],
    res1_by_rid: dict[str, infer1hz.Result],
    run: Path | None,
    jobs: int,
    *,
    hold_confirm_s: float = HOLD_CONFIRM_S,
    station_tol_m: float = STATION_TOL_M,
    print_ablation: bool = False,
) -> list[dict]:
    """Fit 10 Hz stop-event HMM per CV fold, run the real-time stop-timeline tracker across
    all held-out rides in parallel, optionally attach `stop_instances` to each ride's
    `meta.json` and write `<run>/stops.json`, and print the CV summary."""
    f10_by_rid = {rid: frames10hz.load(rid, check=False) for rid in ids}
    L = {rid: frame_labels(rid) for rid in ids}
    params_by_rid: dict[str, dict] = {}
    for test_ids in folds:
        test_set = set(test_ids)
        train_ids = [r for r in ids if r not in test_set]
        p10 = se.fit(train_ids, f10_by_rid, res1_by_rid, labels_by_rid=L)
        for rid in test_ids:
            params_by_rid[rid] = p10
    del f10_by_rid, L

    tasks = [(rid, params_by_rid[rid], res1_by_rid[rid], hold_confirm_s, station_tol_m, run) for rid in ids]
    if jobs == 1 or len(ids) == 1:
        results = [_eval_one_ride(t) for t in tasks]
    else:
        with parallel.pool(min(jobs, len(ids))) as ex:
            results = list(ex.map(_eval_one_ride, tasks))

    prim = [r[0] for r in results]
    dist_only = [r[1] for r in results]
    if run is not None:
        all_rows = [row for r in results for row in r[2]]
        (run / "stops.json").write_text(json.dumps(all_rows, separators=(",", ":")))

    print_timeline_summary(
        prim,
        title=f"Stop-timeline CV (primary: chime OR dist <= {station_tol_m:g} m, hold_confirm={hold_confirm_s:g} s)",
    )
    if print_ablation:
        print_timeline_summary(
            dist_only,
            title=f"Stop-timeline CV ablation (distance-only: dist <= {station_tol_m:g} m)",
        )
    return prim


def _pct_str(arr: np.ndarray) -> str:
    if len(arr) == 0:
        return "   n/a     n/a     n/a"
    p10, p50, p90 = np.percentile(arr, [10, 50, 90])
    return f"{p10:+6.2f}s {p50:+6.2f}s {p90:+6.2f}s"


def _abs_pct_str(arr: np.ndarray) -> str:
    if len(arr) == 0:
        return "  n/a    n/a    n/a"
    p10, p50, p90 = np.percentile(np.abs(arr), [10, 50, 90])
    return f"{p10:5.2f}s {p50:5.2f}s {p90:5.2f}s"


def print_timeline_summary(all_evals: list[dict], title: str = "Stop-timeline widget 10-fold CV") -> None:
    tot_s = sum(e["_meta"]["ride_s"] for e in all_evals)
    tot_hr = tot_s / 3600.0
    n_rides = len(all_evals)
    n_merges = sum(e["_meta"]["n_merges"] for e in all_evals)
    n_fb = sum(e["_meta"]["n_v_fallback"] for e in all_evals)

    print("\n" + "=" * 108)
    print(f"{title}  ({n_rides} rides, {tot_hr:.1f} h ride time; merges={n_merges}, v_fallback={n_fb})")
    print("=" * 108)
    print(f"{'type':10s} {'hit/gt':>9s} {'rec':>7s} {'FN':>5s} {'FP':>5s} {'FP/ride':>8s} {'FP/hr':>7s}")
    print("-" * 108)
    for kind in ("station", "hold"):
        n_gt = sum(e[kind]["n_gt"] for e in all_evals)
        n_hit = sum(e[kind]["n_hit"] for e in all_evals)
        n_fn = sum(e[kind]["n_fn"] for e in all_evals)
        n_fp = sum(e[kind]["n_fp"] for e in all_evals)
        rec = n_hit / n_gt if n_gt else 0.0
        print(f"{kind:10s} {n_hit:4d}/{n_gt:<4d} {rec:7.1%} {n_fn:5d} {n_fp:5d} "
              f"{n_fp / max(n_rides, 1):8.2f} {n_fp / max(tot_hr, 1e-6):7.2f}")

    print("\nTiming errors for matched (label, instance) pairs  [signed: pred - gt; abs: |pred - gt|]:")
    print(f"{'type':8s} {'edge':8s} {'mode':12s} {'n':>5s}   {'signed p10/p50/p90':>23s}   {'abs p10/p50/p90':>20s}")
    print("-" * 108)
    for kind in ("station", "hold"):
        for edge, f_key, s_key, l_key in (
            ("start", "start_filt", "start_settled", "start_lat"),
            ("end", "end_filt", "end_settled", "end_lat"),
        ):
            for label, key in (("filt (0s)", f_key), ("settled (2s)", s_key), ("detect lat", l_key)):
                arr = np.array([v for e in all_evals for v in e[kind][key]], dtype=np.float64)
                print(f"{kind:8s} {edge:8s} {label:12s} {len(arr):5d}   {_pct_str(arr)}   {_abs_pct_str(arr)}")
        print("-" * 108)

    # Manual-tap comparisons (station stops)
    print("\nManual wheel-tap timing errors  [pred - manual]:")
    print(f"{'edge':18s} {'mode':12s} {'n':>5s}   {'signed p10/p50/p90':>23s}   {'abs p10/p50/p90':>20s}")
    print("-" * 108)
    for edge, f_key, s_key, l_key in (
        ("arrive (manual)", "man_start_filt", "man_start_settled", "man_start_lat"),
        ("depart (manual)", "man_end_filt", "man_end_settled", "man_end_lat"),
    ):
        for label, key in (("filt (0s)", f_key), ("settled (2s)", s_key), ("detect lat", l_key)):
            arr = np.array([v for e in all_evals for v in e["station"][key]], dtype=np.float64)
            print(f"{edge:18s} {label:12s} {len(arr):5d}   {_pct_str(arr)}   {_abs_pct_str(arr)}")


def main() -> None:
    import pipeline as main_pipe

    ap = argparse.ArgumentParser(description="10-fold CV evaluation of real-time stop / hold timeline widget")
    ap.add_argument("--folds", type=int, default=main_pipe.DEFAULT_FOLDS)
    ap.add_argument("--jobs", type=int, default=parallel.default_jobs())
    ap.add_argument("--hold-confirm", type=float, default=HOLD_CONFIRM_S)
    ap.add_argument("--station-tol", type=float, default=STATION_TOL_M)
    ap.add_argument("--recompute-1hz", action="store_true")
    args = ap.parse_args()

    ids = paths.labelled_ids()
    frames.build_all(ids, False, args.jobs)
    comb.build_steady_all(ids, False, args.jobs)
    frames10hz.build_all(ids, False, args.jobs)

    L = {rid: frame_labels(rid) for rid in ids}
    folds = main_pipe.assign_folds(ids, L, args.folds)
    res1_by_rid = se._load_or_fit_1hz(ids, folds, args.jobs, use_cache=not args.recompute_1hz)

    print(f"evaluating stop-timeline widget on {len(ids)} rides ({args.jobs} workers)...", flush=True)
    run_cv_for_run(
        ids, folds, res1_by_rid, run=None, jobs=args.jobs,
        hold_confirm_s=args.hold_confirm, station_tol_m=args.station_tol,
        print_ablation=True,
    )


if __name__ == "__main__":
    main()
