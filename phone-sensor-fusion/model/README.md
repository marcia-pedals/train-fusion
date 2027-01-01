# Model

Two small HMMs, one on top of the other.

## Layer 1: mode, regime and speed, once per second (`states.py`, `emissions.py`, `infer.py`)

Hidden state = (mode, regime, speed), 612 states:

- **moving** at one of 152 speeds, 0.25 … 38 m/s, in one of four **regimes**: braking,
  coasting, accelerating, or emergency braking (`ebrake`, a rare persistent hard-braking
  regime covering −2.50 … −1.00 m/s² so sustained emergency stops pay the rarity penalty
  once instead of losing to the accelerometer outlier floor every second);
- or standing, in one of four modes visited in a cycle: **stopped, doors closed →
  door-open chime → doors open → door-close chime → stopped, doors closed** → moving
  (merging the 6-mode labels' `PRE` and `POST`).

Transitions (per second):

- moving: the next second's regime is drawn from P(regime | regime, speed), then the speed
  changes by a step drawn from P(step | that regime, speed); a step that reaches 0 means
  stopping into "stopped, doors closed". Both are tables per speed, learned from the speed
  labels (below);
- standing: leave each chime mode with probability 1 / (its learned mean duration); from
  "stopped, doors closed" pull away accelerating with a positive step (1 / 300 s,
  `fit.CLOSED_WAIT_S`) or enter the door-open chime (`P_DOOR_OPEN = 0.002`/s); leave
  "doors open" at 1 / 1200 s (`fit.LONG_WAIT_S`). A train can be held for many minutes,
  and with the learned wait means (2–21 s) every second of a long hold counted against
  standing: one that the sensors can't tell from slow motion (phone in a hand) read as
  moving. Fixed long waits keep a waiting second nearly free (~0.001–0.003 nats) while
  letting a door chime or a departure end the wait cleanly;
- re-anchoring: from *any* state straight into a heard door chime (`P_REANCHOR = 10⁻⁶`/s,
  open or close). This lets a door chime override a wrong belief (in hindsight smoothing
  and `smooth_upto`, restricted to the first door-chime cluster at boarding so later stops
  cannot bypass braking and poison the accelerometer zero fit).

There is no "not on the train" state. Whether the rider is aboard is labelled
(`presence.csv`) but not modelled: the recordings hold under a minute of
off-train time each, too little to learn what a platform looks like to the sensors, and a
hand-built state (scored as "the best on-train explanation minus a margin") only worked by
calling every mid-ride start "off the train" until the next stop. So before a recording's
first door chime and after its rider steps off, the output means nothing.

Measurements, all conditionally independent given the state:

| measurement | depends on | form | used when |
|---|---|---|---|
| door-open / door-close chime presence | mode | 3 categories × (in that chime's mode / not) | always |
| audio line spectrum | speed | `features/comb.py` tables at the motor-tone partials, scaled per second so that it only says *which* speed, never *whether* moving; on the spectrum with its steady lines taken out (`features/README.md`) | always |
| accelerometer line spectrum | speed | same, wheel-rotation partials; one pooled table fitted across resting and held frames | phone resting or held |
| rumble level | mode (stopped) & speed (moving), plus step-to-step change | AR(1) residual around a learned relative curve (separate means for doors-open vs closed-door standing, anchored at 0 dB doors-open), with flat outlier floor; per-recording gain offset estimated robustly for smoothing and causally (`RumbleLive`) for filtering; weight calibrated to preserve steady-state precision `1 / (τ σ²)` while boosting transition evidence by `1 / (1 − φ)²` | always |
| vibration level (2–10 Hz) | speed | Gaussian + flat outlier floor, discounted for autocorrelation | phone resting (in a hand it measures the hand) |
| along-track acceleration | the speed *change* over the second | Gaussian around Δv, with an outlier share; its sd grows with how fast the phone is turning (0.05 m/s² still, + 0.15 per rad/s); multiplies the transition | always: phone resting, held or handled |

The Gaussian level terms are raised to a power < 1 (1 ÷ the autocorrelation time of their
residuals, learned): an HMM takes successive seconds as independent evidence, and a loud
stretch of track is not thirty independent reports of speed.

The regime is what gives the dynamics a memory. Without it every second's step was drawn
afresh, so a train braking for a stop could turn into one accelerating for nothing; a single
measurement that favoured a higher speed for a while (a tonal sound read as the motor tone,
with the phone being handled and the other sensors off) could pull it there. In the labels a
train goes from braking to accelerating, or back, only through some seconds of coasting, and
below line speed it hardly coasts: switching regime is rare, and switching straight from
braking to accelerating never happens. The learned tables say so, and such paths now cost
what they should. The viewer's dynamics page draws all of it.

Inference is exact: forward-backward for posteriors (`v`, `mode_p`), the forward pass alone
for what a live filter would say (`v_filt`), Viterbi for one consistent sequence (stops are
read off that). Distance is the running sum of posterior-mean speed.

The along-track acceleration (`along.py`) is read off the accelerometer in the gyro frame
(`features/README.md`): axes that don't turn with the phone, so it is there in a hand, in a
pocket, and while the rider walks to a seat or to the door. Two things about it aren't
known beforehand: the train's horizontal travel direction `u` (which turns only with track
curves and slow gyro drift), and gravity `g_hat` in the gyro frame (which drifts slowly and
steps when the phone is turned over).

**The filter (`along.Live`)** runs directly alongside the single forward HMM pass (no
shadow blind HMM, no 24-direction particle filter), read in the causal gyro frame
(`acc_live`, `live_q`, `sway_cov_live`):

- **Gravity pinning on door chimes**: confirmed 2-second door-open/door-close chimes pin
  `g_hat` on calm stops (`turning < 0.25 rad/s`), keeping pre-chime platform gravity across
  boarding and tracking stop-to-stop drift rate on held phones. Between stops, a 1-D
  cross-track gravity update keeps the lateral zero honest on straight track, a kinematic
  speed-bound guard prevents runaway along-track drift, and a single peak-confirmed
  fast-cruise check (`update_cruise`, active only when `P(v >= 12 m/s) >= 0.9` and the
  non-accel emissions show a clear spectral peak within 3 m/s of current speed) pulls
  drifted along-track gravity back during long legs.
- **Unsigned axis from carbody sway**: while moving (`v >= 5 m/s`) and calm, the
  2-D horizontal projection of 0.5–1.5 Hz acceleration sway (`sway_cov_live`, perpendicular
  to the track) accumulates into a nematic tensor that identifies the unsigned track axis
  without depending on other speed sensors.
- **Forward sign**: settled by the calm-stop departure burst (when freshly pinned at a calm
  stop) and by the braking deceleration into calm door-chime stops.
- **Likelihood factor**: before axis and sign lock, a stateless 24-direction isotropic ring
  2-D Gaussian factor still detects departures and braking magnitudes; once locked, a 1-D
  along-track Gaussian factor multiplies the HMM transitions.

**Causal stop-time prefix re-projection (`infer.py` `Result.pending_at`).** At each stop
`t1` detected by the causal station layer, `pending_at(t1)` re-projects the prefix `0..t1`
strictly causally (using only measurements up to `t1` and respecting `WHEEL_LAG`): any
pre-lock heading frames are back-filled through resting curves (`along.fill_heading_3d`),
3-D gravity and residual drift are smoothed anchored at calm stops (`along.smooth_along`),
the axis sign is verified against speed changes, and the prefix is stepped forward so Leg 1
and every subsequent leg are measured with the best heading and gravity known by that stop.

**Hindsight (`v`, `mode_p`, `path`)** runs one forward-backward + Viterbi pass in the
offline gyro frame (`acc_frame`, `frame_q`, `sway_cov_frame`): `along.Live`
collects the stop mask and heading trace, `fill_heading_3d` and `smooth_along` smooth 3-D
gravity, residual along-track drift, and cross-track zero across the whole recording, and
one exact HMM pass produces the smoothed posteriors.

**Curves.** A train at speed v turning at w rad/s accelerates sideways at v × w, and its
direction turns at w in the gyro frame. With the phone resting, `dq` rotates the sway
axis and heading directly with the track. Sideways acceleration over speed above
`CROSS_MIN_V` (10 m/s) is reported as a yaw rate in any phone state (`Result.yaw_cross`,
`Result.yaw_cross_filt`), which the station layer takes where the gyro's can't be used
(`stations.YAW_CROSS_SD`).

Recordings without OS-calibrated `device_motion` have raw gyro bias ~6 mrad/s: the filter
leaves the acceleration out until the phone has lain still for ten seconds
(`features/frames.py` `live_ok`).

## Layer 2: which station (`pf.py`, legacy `stations.py`)

The pipeline uses a **1 Hz Rao-Blackwellized particle filter** (`pf.py`) coupled with
Layer 1 (`infer.py`, when `localise=True`). (`stations.py` is kept for `app/export.py`
until the phone apps port the particle filter.)

**Online (`pf.OnlinePF`, driven inside `infer.py`)**:

- **State**: a shared `[C, K]` cluster-particle cloud (`_PFCloud`) carries
  `(direction, u_train, delta, scale, vis_ord, pass_ord)` plus Rao-Blackwellized GTFS
  stop-pattern weights `log_w_pat[C, K, M]`. `delta in [-85, +85] m` tracks the phone's
  longitudinal offset within the consist; `scale` tracks slowly wandering online odometry
  scale.
- **Initialization**: on the first confirmed door chime, seeds 52 `(station, direction)`
  clusters stratified in `delta` (40 particles/cluster, capped at 200/cluster once pruned).
- **1 Hz emissions & speed feedback**:
  - *Yaw*: coarse-to-fine Gaussian-smoothed map curvature (`CurvaturePyramid`) whose scale
    adapts to per-cluster particle spread, scored against strictly causal resting gyro yaw
    (`pf.causal_yaw_rate`) or held-phone cross-track yaw (`yaw_cross`). Once locked onto a
    tight cluster on resting gyro yaw, marginalizes over active speeds to feed yaw back into
    Layer 1's filtered speed belief.
  - *Compass heading*: bounded 1 Hz EMA update gated by `MIN_MAG_ACCURACY` and capped by
    `HEADING_P_BAD` so a static backwards compass never overrides distance and yaw.
  - *Door chimes & silent stops*: confirmed door chimes (`OPEN_CHIME + CLOSE_CHIME`) snap
    particles onto downstream stations with `P_CHIME_OFF_STATION = 10⁻⁸` (strong real-stop
    evidence); long chimeless stands (`>= 25 s` right on an unpassed platform) split
    probabilistically between a real silent stop and a closed-door signal hold.
- **Strict causality & 1-leg rewind**: respects `WHEEL_LAG` via a settled stream (`s = t - WHEEL_LAG`)
  and wheel-free prompt roll (`s..t`). Four seconds into each arriving door-chime stop,
  re-projects Layer 1 causally (with `smooth_along` and rumble-offset refresh) and replays
  only the last leg from the previous stop's particle checkpoint.

**Offline hindsight (`pf.localise_hindsight`)**:

- Extracts at most one candidate stop per contiguous smoothed standing or confirmed 2-s
  door-chime interval, tagged with whether a chime occurred.
- Tracks each surviving discrete stop sequence as its own `[C, K]` cluster with
  deterministic exact expansion over next-station and false-stop options at every stop
  (zero genetic drift between competing paths, exact `P(path | all data)`), returning a
  `stations.Localisation` plus continuous 1 Hz `s_smooth` and posterior `delta_smooth`.

### Legacy stop-level HMM (`stations.py`)

Hidden state at each stop layer 1 finds (`stations.stops`: the first door chime heard for
1 s, then each time the train has stood for 10 s after at least 20 s moving) =
(station, direction). Transition to any station further
along. Start: uniform over 26 stations × 2 directions. Forward pass = the belief after each
stop given the past; between stops, position = that station ± distance since.

What a transition a → b is weighed by:

| measurement | compared with | needs |
|---|---|---|
| the leg's distance from layer 1 | map distance a..b: the relative error a Gaussian core plus Laplace outliers, both centred on 0 (below) | nothing: always used |
| yaw rate through the leg | speed × map curvature along a..b | the gyro's with the phone resting; else the sideways acceleration's (Layer 1, Curves), at half the weight |

After the distance + yaw HMM runs, recordings with fused attitude get a **post-hoc compass
update** (in any phone state, outside the HMM): Layer 1's already-computed travel direction
(`res.along.u_frame` in hindsight, `res.live.u_frame` causally) is turned into true compass
degrees (`features/motion.py` `compass_frame()`). Two guards protect against uncalibrated
or backwards compasses on steel electric trains:

1. **Sensor accuracy gate** (`MIN_MAG_ACCURACY`): drop frames where magnetometer calibration
   accuracy is below medium (`< 1`).
2. **Bounded single-shot Bayes update** (`HEADING_SD` = 30°, `HEADING_P_BAD` = 0.1): each
   stop's belief over `(station, direction)` is updated once outside the HMM using the
   arrival heading match at the current stop, capped by `HEADING_P_BAD` so distances and yaw
   override even a static backwards compass.

**A recording without fused attitude simply contributes nothing for it**: rides without
device motion get the distance + yaw beliefs unchanged.

Not every stop layer 1 finds is a stop at a station: a hold at a signal, or other
trains' noise on a platform taken for motion. Each stop may be false (prior 5 % each, so a
run of them costs that per stop); the leg then runs on to the next one, and the false stops
fall anywhere along it. Open ends (false stops before the first real stop or after the last)
are also bounded by the remaining track length to the line's end (with a small floor
`TERMINUS_TOL_M` at a terminus), so a hypothesis near a terminus cannot stay alive by calling
kilometres of travel past the end of the line false. A
false stop splits a leg into two that fit no pair of stations, while the leg run on
through it fits one; that is how it shows. Only the distances decide this: the span's
total is what its distance gives it, yaw only shares it out among station pairs, and compass
heading stays outside the HMM altogether so it never votes on whether a stop was real or
false. The belief at each stop
is given that it was at a station; `p_real_filt` and `p_real` say how likely that was, from the
stops so far and from all of them.

A leg's relative distance error d / map − 1 is π N(0, σ²) + (1 − π) Laplace(0, b) with
π = 0.7, σ = 0.3 % and b = 4 % (`LEG_CORE`, `LEG_SD`, `LEG_OUTLIER_B`): a core of legs
measured well and a few far off. A Gaussian alone is far too narrow in the tails. The
shape is the one the viewer's leg errors page fits; the values are set by hand. Yaw
shares out the full distance weight (both core and moderate-error Laplace legs, within
`LEG_PRUNE` = 20 nats of the best by distance), keeping a small yaw-free fallback
(`YAW_FREE_FALLBACK` = 5 %) so severely stretched outlier legs whose curves misalign still
survive; both terms normalize to the distance total so yaw never biases `p_real`.

A leg that fits no pair of stations for another reason (a wrong distance) doesn't wipe the
belief out either: with probability 10⁻⁶ a leg is "unexplained" and may be any hop ahead.

The split into two layers is exact as long as the map says nothing about speed (speed
limits are ignored) and layer 1's stops are right or false (a stop it missed reads as a
station passed). A joint (position, speed, mode) grid
would lift both conditions at ~10⁵ states; nothing in the data so far asks for it.

## Fitting (`fit.py`)

Everything is counted or averaged from labelled seconds: no gradient descent, no EM, no
hyper-parameter search.

The dynamics: each labelled second gets a regime from the labelled speed change over the
5 s around it (beyond ±0.15 m/s²: braking or accelerating; within: coasting). Then, per
regime and at every speed of the grid, each speed borrows from its neighbours through a
Gaussian kernel whose width is the narrowest that holds 300 labelled seconds (the
nearest-neighbour bandwidth rule): about 1 m/s where data is plentiful, up to 10 m/s where
it is scarce (coasting below line speed).

- The step tables are centred on a local-linear fit of the mean speed change (a line
  through the nearby seconds, weighted by the kernel, read off at that speed), held flat
  past the speeds where the regime's data runs out; only their shape, each second's
  deviation from the centre, is pooled from the neighbours. Simply counting the nearby
  steps flattened the curves wherever the kernel was wide (full traction read 0.95 m/s²
  at low speed instead of 1.03).
- The switching tables are kernel-weighted counts of the next second's regime.

A Dirichlet prior of 10 pseudo-seconds of the regime's data at any speed fills in what
the kernel can't. Every block has a prior worth a few pseudo-observations, so a
training set with no resting phone, or no hand-held one, still gives a complete model.
`params/all.json` (fitted on every labelled ride) is the whole fitted model, readable, and
checked in. The cross-validation fits go to `data/phone-sensor-fusion/params/`
(`fold-<k>.json`, or `without-<id>.json` with `--loo`) instead.

Set by hand rather than learned (each is a named constant with its reason next to it): the
escape probabilities, the mean length of a wait at a stop, the outlier shares and floors, the
acceleration's noise and its zero's wander (`along.py`), the station layer's distance error, yaw
and heading sds, drift gate and weights, the chime pseudo-count.

One thing in the fitting is less clean than it looks:

- The motor-tone tables are partly fitted to speed labels that were themselves traced from
  the motor tone (the 14 `tone` legs). Those tables will look better on such labels than
  they are. The cross-validated distances don't have this problem (the test ride's audio
  and labels are never seen), but it does mean the tables may be over-confident.

## Evaluation (`evaluate.py`, `schemas.py`, `../pipeline.py`)

Cross-validation (default 10-fold, stratified by phone state and grouping overlapping
recordings of the same trip into the same fold; `--folds K` or `--loo` to override): fit
on the training folds, infer on each held-out ride, and score it against its labels. The
labels only cut the ride up: each labelled stop gets a window (its labelled times ± 5 s),
and a leg runs from one labelled stop to the next.

Per leg, once with the filter (each second's speed given the measurements up to it) and
once smoothed (the whole ride): the **distance error**, speed summed from one labelled
door opening to the next, against the map distance between the two stations; and the
**start** and **stop errors**, when the model has the train pull away from the first stop
and come to a stand at the second, against the labelled wheel times (filtered: by the
filter's P(moving), so it includes how late the filter is; smoothed: on the most likely
path; a filter that still has the train moving when the doors open is late stopping, by
however long that lasts, and not early starting). Only where a wheel time is labelled, and those labels have their limits: with the
phone lying still they were read off the accelerometer (±0.5 s), and on a ride in a hand
throughout they are an earlier model's own, so there the errors say how far two models
differ, not how wrong either is.

Per ride:

- the station layer run **causally** (`stations.localise(causal=True)`): stops read
  off the filtered modes (`stations.stops`: nothing until a door chime has been heard
  for 1 s, which is the first; then once the train has stood for 10 s after at least 20 s
  moving, whatever the doors do), and at each one the layer is run again on speeds smoothed over
  everything heard up to then (`Result.v_upto`), so each leg is measured knowing how it
  ended. It hears of a stop 10 s into the stand, and by then what comes after no longer
  changes the leg, so those distances are the smoothed ones. After each stop it says where
  the train last stopped (`now_filt`); against the last labelled stop and the ride's
  direction (while the ride is at a stop, from its first labelled time (the first stop:
  the start of the recording) until the train is known to have left it (its labelled departure, else the first labelled moving second,
  else the next stop's labels, else the end of the recording), that stop and the one before
  both count: the localiser hears of a stop some time into it), **time to fix** is from leaving the first labelled stop until that belief
  first reaches 0.9, and **lost** is the time after that it spends below 0.5. The belief
  only changes at its stops so far.
- the station layer in **hindsight**, given the whole ride (`stations.localise()`): its stops,
  and which seconds of a leg count as standing (no distance), from the smoothed P(moving)
  rather than the first layer's Viterbi path, which as one path can stand where the train
  was creeping in. Its **most likely path** (`Localisation.path`) is its
  Viterbi decode, which says which of its stops were real, and where, all at once (thresholding
  `p_real` stop by stop need not give one consistent story). Labelled stops with no
  stop in the path within 5 s of their labelled times at their station, in the ride's
  direction (**missing**; the first stop's window reaches back to the start of the
  recording and the last's on to its end), and stops in the path that find no labelled
  stop that way (**spurious**): a stop at the right time but the wrong station is both.
  **P(path)** (`Localisation.path_p`) is how likely the model finds the whole path,
  every call in it right at once: its Viterbi score over the forward pass's total. It
  needs no labels, so it says how sure the localiser is on any ride; on labelled ones,
  it should match how often paths are right.

`pipeline.py` writes them to `data/phone-sensor-fusion/eval/` as `legs.parquet` and
`rides.parquet` (columns in `schemas.py`, declared with the repo's schema language) and the
thresholds to `meta.json`; with `--ablate` every row again for each variant. The viewer
(`../viewer/`) shows them.

"Filtered" uses nothing from after its second: the acceleration's direction and zero are
the tracker's (Layer 1 above), and the live localiser's heading is the tracker's direction
as known at that second. (Two small things still look ahead: the heading at a stop is taken
up to 15 s past it, and the yaw rate's bias is its median over the resting stretch.)

`ride_view.py` writes, from the same inference, what the viewer's ride page shows
(`data/phone-sensor-fusion/rides/<id>/`). `model/plot.py` draws speed, mode and phone state
against the labels.

## 10 Hz stop-event HMM & stop-timeline widget (`stop_events.py`, `stop_timeline.py`)

`stop_events.py` couples a 37-state 10 Hz phase-structured HMM to Layer 1's gyro frame,
gravity/axis tracker, rumble offset, and high-speed/stopped context to detect the six
stop-cycle events (`wheel_stop`, `open_start`, `open_end`, `close_start`, `close_end`,
`wheel_start`) at 0.1 s resolution across causal filter, short fixed-lag smoothers
(1–3 s), and full-ride smoother.

`stop_timeline.py` evaluates the real-time **stop / hold timeline widget** built on top
of a rolling-horizon 2 s smoother (`docs/stop-timeline.md`).

`python -m model.stop_events --final` fits it on every labelled ride into `params/all.json`
(`stop_events`), for the app; `python -m pipeline --final` does so after the 1 Hz fit.
