# Real-time stop & hold timeline widget

Design specification for the live in-app **stop / hold timeline** widget driven by the
10 Hz stop-event HMM (`phone-sensor-fusion/model/stop_events.py`) and the 1 Hz
Rao-Blackwellized particle-filter localiser (`phone-sensor-fusion/model/pf.py`), together
with the offline evaluation harness (`phone-sensor-fusion/model/stop_timeline.py`).

## 1. User experience & widget states

When the train stops, a horizontal timeline widget appears showing the stop unfolding in
real time:

- **Left anchor tick**: `wheel_stop` time (or the first observed stop-cycle event if
  `wheel_stop` was missed or the recording started mid-stop).
- **Growing bar**: extends to the right with wall-clock time `now` while the train is
  stopped, showing live elapsed stop duration.
- **Event ticks**: `open_start`, `open_end`, `close_start`, `close_end`, and
  `wheel_start` appear along the bar as they are detected, and settle smoothly over the
  following `2.0 s` as the rolling fixed-lag smoother incorporates fresh sensor frames.
- **Widget kind** — three live states (two visual layouts):
  1. **Station stop (localised)**: shows the station name and a **scheduled departure**
     tickmark from the active GTFS trip/pattern.
     - If `t_sched >= t_wheel_stop` (on time or early), the axis spans continuously from
       `t_wheel_stop` through `max(now, t_sched)`.
     - If `t_sched < t_wheel_stop` (running late), place `t_sched` to the left of
       `t_wheel_stop` separated by a compact **axis cut** (`//`) of fixed width so that
       large delays (e.g. 5–15 min late) never compress the live stop events into a few
       pixels.
  2. **Station stop (unlocalised)**: a door chime (`open_start` or `close_start`) was
     heard before the PF locked onto a station. Uses the station-stop layout without a
     scheduled departure tick; upgrades seamlessly to **Station stop (localised)** as
     soon as the PF locks (often on that very door chime).
  3. **Hold**: chimeless stop away from any served station (e.g. signal hold). Uses the
     hold layout with no scheduled departure tick.

### In the apps

The iOS app (`ios/TrainRecorder/Inference/StopEvents.swift`, `StopWidget.swift`) and the
Android app (`StopEvents.kt`, `StopWidget.kt`) have a simpler widget than the one above:

- Only stops at stations are shown; holds are found but ignored. The widget takes the place of
  the Trip tab's line between two stations while the train stands at one, and stays, as it
  ended, until 10 s after the wheels start.
- The bar is max(1 minute, scheduled departure - start + 15 s) wide, and grows once the stop
  outlasts it. The wheels stopping and starting are bare ticks; the doors beginning to open or
  close and the scheduled departure are ticks with an icon under them; the bar is coloured from
  each chime's start to its end. The only time in figures is how long the train has stood. A
  scheduled departure from before the train arrived is left out.
- In the stops table the dwell is the stop instance's length, and the departure (and delay) is
  the start of the last door closing, or without one the instance's end. A row brings up its
  stop's widget.
- It classifies a stop (section 4) once a second, not per tick, until the wheels start.

The model's parameters are `stop_events` in `params/all.json`, fitted on every labelled ride by
`python -m model.stop_events --final` (`python -m pipeline --final` does it too) and exported
to the apps by `python -m app.export`. `python -m app.compare` checks an app's ticks and stop
instances against `stop_timeline.causal_instances`.

## 2. Rolling-horizon 10 Hz posterior (replacing 3-list splicing)

Rather than running three separate Schmitt-trigger event extractors (`0 s`, `1 s`, `2 s`)
and splicing their discrete event lists at `now - 1 s` and `now - 2 s` — which can
duplicate an event (when `filt` is slightly later than `lag1s`), drop an event across the
seam (when `filt` is slightly earlier), or produce unpaired events — the live runtime
maintains **one coherent causal posterior sequence** `post_now[0 .. now]` with horizon
`L = 20` ticks (`2.0 s`):

- **Frozen prefix (`k <= now - L`)**: once a tick is `>= 2.0 s` old, its posterior
  `gamma_2s[k] = P(s_k | y_{0 : k + L})` is fixed permanently and never changes again.
- **Live tail (`now - L < k <= now`)**: on each new 0.1 s tick `now`:
  1. Advance the 10 Hz forward filter one step: `alpha[now]`, `b[now]`.
  2. Run `L` backward steps inside a ring buffer of size `L + 1` from `k = now` back to
     `k = max(0, now - L)`:
     ```
     beta[now] = 1
     for k = now - 1 down to max(0, now - L):
         beta[k] = normalize(A @ (b[k + 1] * beta[k + 1]))
         post_now[k] = normalize(alpha[k] * beta[k])
     post_now[now] = alpha[now]
     ```
  3. Write `gamma_2s[now - L] = post_now[now - L]` into the frozen prefix.

**Cost & properties:**
- With `N_STATES = 37` and `L = 20`, each 0.1 s update performs `20 × 37 × 37 ≈ 27,000`
  multiply-adds (`< 0.05 ms` on a mobile CPU) and uses `< 15 KB` of ring-buffer state.
- At every wall-clock instant `now`, `post_now` is an exact, continuous Bayesian posterior
  with zero boundary seams at `now - 1 s` or `now - 2 s`.
- An event at `k` is first seen at lag `0` (equivalent to `10hz_filt`), improves smoothly
  every 0.1 s over the next `2.0 s`, and locks permanently at `10hz_lag2s`.

## 3. Event extraction on the rolling posterior

At each tick `now` (while a stop is active or near the tail of the ride), run the single
Schmitt-trigger extractor (`enter_thresh = 0.65`, `exit_thresh = 0.35`, causal linear
0.5-crossing interpolation) from a checkpoint `k_ckpt <= now - L` (frozen mode state just
before the active stop, or `max(0, now - L - 10)` while cruising) forward to `now`:

- Because extraction runs on one coherent `post_now` mode-probability curve, every
  transition stays properly paired (`wheel_stop` precedes `wheel_start`, `open_start`
  precedes `open_end`, `close_start` precedes `close_end`).
- Any event with `k <= now - L` is **settled** and immutable; any event in
  `(now - L, now]` is **live** and may shift slightly or disappear if the next `<= 2 s`
  of sensor data overturns it.

## 4. Stop-instance lifecycle state machine

Each widget corresponds to one **stop instance** moving through four states:
`IDLE` → `PENDING` → `ACTIVE` → `FROZEN` (and back to `ACTIVE` on merge, or silently
discarded from `PENDING`).

### Constants

| Constant | Value | Role |
|---|---:|---|
| `SETTLE_LAG_S` | `2.0 s` | Rolling-horizon smoothing window (`L = 20` ticks at 10 Hz) |
| `HOLD_CONFIRM_S` | `2.0 s` | Continuous stand dwell before showing a chimeless non-station Hold widget |
| `STATION_TOL_M` | `150 m` | Distance from a served station platform for pre-chime station classification |
| `STATION_P_MIN` | `0.50` | PF marginal probability threshold for live near-station classification |
| `FORCE_CLOSE_V` | `5.0 m/s` | 1 Hz `v_filt` threshold for high-speed fallback closure if `wheel_start` is missed |
| `FORCE_CLOSE_S` | `3.0 s` | Consecutive seconds at `>= FORCE_CLOSE_V` (armed only after `v < 2.0 m/s` or `>= 10 s` dwell, and never during an active door chime) |
| `STATION_CHIME_MAX_M` | `400 m` | Beyond this distance from any station (when PF is confident), even a spurious chime cannot classify a mid-leg hold as a station stop |
| `MERGE_DIST_M` | `100 m` | Maximum odometry distance after `wheel_start` eligible to resume the same widget |
| `MERGE_MAX_V` | `5.0 m/s` | Maximum peak 1 Hz speed since `wheel_start` for non-chime merge |

### Transitions

1. **Opening (`IDLE` → `PENDING` or `ACTIVE`)**:
   - **Any** stop-cycle event (`wheel_stop`, `open_start`, `open_end`, `close_start`,
     `close_end`) can open an instance — not only `wheel_stop`. This preserves boarding
     stops (no `wheel_stop`) and the ~1.6% of stops where `wheel_stop` is missed while
     `open_start` succeeds.
   - **Immediate visibility (`ACTIVE`)** if **either**:
     - a door chime event (`open_start` / `close_start`) is present, **or**
     - the PF places `>= STATION_P_MIN` (`0.50`) probability mass within `STATION_TOL_M`
       (`150 m`) of a station served by the particle's pattern.
   - **Deferred visibility (`PENDING`)** otherwise (chimeless stop away from a served
     station — i.e., a Hold candidate):
     - Stay hidden while `now - t_start < HOLD_CONFIRM_S` (`2.0 s`).
     - If the rolling smoother erases the stop or emits `wheel_start` before
       `HOLD_CONFIRM_S` elapses, discard silently (eliminating brief `< 2 s` braking and
       handling flicker without spamming Hold popups).
     - Once continuously stopped for `HOLD_CONFIRM_S`, promote to `ACTIVE` and back-date
       the left tickmark to the already-settled `wheel_stop` timestamp.

2. **Live updates & retroactive erasure (`ACTIVE`)**:
   - On each 0.1 s tick, refresh the instance's live events from the rolling-horizon
     extraction over `[k_start_ckpt, now]`.
   - Record the **first-detected (0-lag)** timestamp of `wheel_stop` and `wheel_start`
     alongside the **current (settling → 2 s settled)** timestamp for telemetry/eval.
   - If the instance has no settled events (`all events > now - L`) and the rolling
     smoother erases **all** of its events (a false trigger overturned within `2 s`),
     dismiss the widget cleanly.

3. **Freezing the bar (`ACTIVE` → `FROZEN`)**:
   - When `wheel_start` is emitted (and remains present in the rolling extraction), stop
     advancing the bar at `t_wheel_start` and enter `FROZEN`.
   - **High-speed fallback**: if `wheel_start` was missed, force-close the instance once
     1 Hz `v_filt >= FORCE_CLOSE_V` (`5.0 m/s`) holds for `FORCE_CLOSE_S` (`3.0 s`)
     outside an active door chime — armed only after `v_filt < 2.0 m/s` has been observed
     (or `>= 10 s` into the stop) so `v_filt` decaying down from 30+ m/s at boarding
     never splits Stop #0.

4. **Resuming / merging (`FROZEN` → `ACTIVE`)**:
   - While `FROZEN`, track distance travelled `Δd` and peak speed `v_peak` since
     `wheel_start`.
   - If the rolling smoother erases `wheel_start` within `2.0 s`, immediately revert to
     `ACTIVE` with no `wheel_start` tick.
   - Otherwise, if a new stop-cycle event arrives while `Δd < MERGE_DIST_M` (`100 m`)
     **and** either:
     - the new event is a door chime (`open_start` / `close_start`), **or**
     - `v_peak < MERGE_MAX_V` (`5.0 m/s`),
     resume the **same** widget (`ACTIVE`), dropping the superseded `wheel_start` tick
     if `Δd < 15 m` (spurious departure flicker) or keeping a creep marker if the train
     actually moved forward on the platform.
   - Once `Δd >= MERGE_DIST_M` (or a non-mergeable stop event arrives), archive the
     `FROZEN` instance permanently and return to `IDLE` (or open a new instance).

5. **Station vs Hold classification**:
   - **Live app**:
     - Compute the PF marginal probability across all particles $i$ and Rao-Blackwellized
       patterns $m$:
       $$P_{\text{served\_station}} = \sum_{i, m} w_i \, w_{i, m} \, \mathbf{1}\!\left[\min_{o : \text{serves}(m, o)} |u_{\text{train}, i} - u_{\text{stand}}(d_i, o)| \le \text{STATION\_TOL\_M}\right]$$
       Using the marginal over all particles and patterns (never only the argmax pattern)
       ensures branch-point stations where Local and Limited patterns diverge are still
       classified as station stops.
     - If `P_served_station >= 0.50`: **Station (localised)** (with scheduled departure
       tick for the top station).
     - Else if `has_chime` (`open_start` / `close_start` observed) **and** PF is either
       unlocalised (`s_sd >= 200 m`) or within `STATION_CHIME_MAX_M` (`400 m`) of a
       station: **Station (unlocalised)** (upgrades to localised as soon as PF locks).
     - Else: **Hold**.
   - **Why `STATION_TOL_M = 150 m` + `has_chime`?** On Caltrain, real stops on a platform
     sit within ~150 m of the stand and nearly all open doors (`has_chime = True`),
     whereas signal holds outside station throats can sit ~175–270 m from a platform with
     no door chime. Combining `has_chime` with a tight `150 m` stand radius cleanly
     separates holds right outside a throat from actual platform stops.

## 5. Offline evaluation (`phone-sensor-fusion/model/stop_timeline.py`)

Run 10-fold trip-grouped CV over all labelled rides:

```bash
python -m model.stop_timeline
```

For each held-out ride, the evaluator runs the **exact causal rolling-horizon state
machine** tick-by-tick at 10 Hz (`0 .. T10 - 1`) using only causal 10 Hz features and
causal 1 Hz context (`res1.alpha_now[t - 1]`), recording for every emitted stop instance:

- `t_start_filt`, `t_start_detect` (initial 0-lag `wheel_stop` estimate and UI trigger
  time), `t_start_settled` (final 2 s settled `wheel_stop` estimate);
- `t_end_filt`, `t_end_detect` (initial 0-lag `wheel_start` estimate and UI freeze time),
  `t_end_settled` (final 2 s settled `wheel_start` estimate);
- `has_chime`, and retroactive station distance from the offline hindsight PF
  (`pf.localise_hindsight`'s `s_smooth`), classifying each instance as **`station`** if
  `has_chime` or `dist_to_station <= 150 m`, else **`hold`** (also reporting a
  distance-only ablation for comparison).

Each ground-truth labelled `station` stop (`stops.csv`) and `hold` (`holds.csv`) is
greedily 1-to-1 matched to its closest stop instance of the same type within
`MATCH_GAP_TOL_S`, evaluating strictly between the **first and last actually heard door
chimes** (`along.chime_flags(open_chime, close_chime)`) and ignoring `modes.csv`
`unknown` spans (excluding pre-boarding and post-alighting off-train segments).

Reported metrics (partitioned by **`station`** vs **`hold`**):
- **Detection**: hits / GT, recall, false negatives (FN), false positives (FP), and
  false positives per hour of ride time.
- **Start (`wheel_stop`) and End (`wheel_start`) timing error** — both **filtered (0 s)**
  and **settled (2 s)**, plus UI detection latency (`t_detect - t_true`):
  - signed error `p10 / p50 / p90` (`pred - gt`),
  - absolute error `p10 / p50 / p90` (`|pred - gt|`).
- **Manual-tap timing error** (`pred - manual` and `|pred - manual|`, `p10 / p50 / p90`)
  for both filtered (0 s) and settled (2 s) against `t_arrive_manual` and
  `t_depart_manual`.
