# Model

Two small HMMs, one on top of the other.

## Layer 1: mode, regime and speed, once per second (`states.py`, `emissions.py`, `infer.py`)

Hidden state = (mode, regime, speed), 461 states:

- **moving** at one of 152 speeds, 0.25 … 38 m/s, in one of three **regimes**: braking,
  coasting, or accelerating (how the speed changed over the last second);
- or standing, in one of five modes visited in order: **stopped, doors not yet open →
  door-open chime → doors open → door-close chime → stopped, doors closed** → moving.

Transitions (per second):

- moving: the next second's regime is drawn from P(regime | regime, speed), then the speed
  changes by a step drawn from P(step | that regime, speed); a step that reaches 0 means
  stopping. Both are tables per speed, learned from the speed labels (below);
- standing: leave each mode with probability 1 / (its mean duration); from
  "stopped, doors closed" pull away accelerating, with a positive step. The chimes' durations are learned; the three
  waits (before the doors open, doors open, after they close) are set to a mean of 1200 s
  (`fit.LONG_WAIT_S`). A train can be held for many minutes, and with the learned means
  (2-21 s) every second of a long hold counted against standing: one that the sensors can't
  tell from slow motion (phone in a hand) read as moving. At 1200 s a waiting second costs
  ~0.001 nats, and ending the wait ~7 nats once, which a chime or a departure pays easily;
- rare escapes: pull away again without the doors having opened (1 %/s), doors re-open
  (0.2 %/s), and from *any* state straight into the door-open chime (10⁻⁶/s). The last one
  is what lets a chime override a wrong belief (in hindsight smoothing and `smooth_upto`,
  restricted to the first door-open chime cluster at boarding so later stops cannot bypass
  braking and poison the accelerometer zero fit).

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
| accelerometer line spectrum | speed | same, wheel-rotation partials; tables per phone state (borrowed from the other state if the training data had none) | phone resting or held |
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

The along-track acceleration (`along.py`) is read off the horizontal acceleration in the
gyro frame (`features/README.md`): axes that don't turn with the phone, so it is there in a
hand, in a pocket, and while the rider walks to a seat or to the door. Two things about it
aren't known beforehand: which horizontal direction the train is heading in (it turns only
as the track does and as the frame drifts), and the zero (gravity leaking sideways through
the frame's tilt error; it wanders slowly, and steps when the phone is turned over).
For the smoothed estimates, `infer.py` runs once without the acceleration, then twice more,
each time first finding:

- the direction: the horizontal acceleration regressed on the believed change of speed, in
  a window of some minutes around each moment (after un-rotating resting-phone curve yaw
  from `resting_turn()`, then rotating back, so sharp curves turn `u` immediately rather
  than smearing across the 5-minute window). The slope's length says how much of the
  believed speed change shows (0.98–1.0 with the phone resting or in a hand); where it is
  under 0.3 the acceleration isn't used;
- the zero: what is left after the believed speed change (and resting-phone lateral curve
  acceleration `CROSS_GAIN` × v × w), smoothed as a random walk (a
  Kalman smoother) that may step by 0.05 m/s² per radian the phone was turned, with a wider
  believed-acceleration uncertainty (`ZERO_DV_SD_INIT`) on the first un-accelerated pass so
  a first-pass speed error doesn't bend the zero. Seconds in
  which the phone is being turned say little about it: there the first pass is least
  reliable, and a zero fitted to them takes a train's braking for tilt (as when a rider
  gets up while the train brakes into a stop).

Seconds whose believed speed change no train could make (the belief jumping before the
first door chime) are left out of both: a few of them otherwise outweigh minutes of real
speed changes and flatten the direction's fit for minutes around them.

**The filter** can't use those: they are fitted to the whole recording. It gets its own
forward pass, in which the direction and the zero are a belief kept up second by second
(`along.Live`), read in the gyro frame that doesn't look ahead (`acc_live`):

- the direction is one of 24, each with a probability. The acceleration shows at full size,
  so only the angle is unknown, and a train pulling away from a stand can only speed up:
  the first departure settles it, sign included. Until then the reading still says *how
  much* the speed is changing, which is enough to see a departure;
- the zero is a Gaussian (a Kalman filter), kept by tilting the vertical the readings are
  taken across; it walks and steps as above;
- each second the filter says how likely each speed change is from everything else; the
  tracker returns how likely the reading is under each (the direction and the zero summed
  out: the less is known of them, the less the reading says), and updates its belief.

What the tracker may learn from took the most care; each rule is there because a ride went
wrong without it:

- **Not from the filter it feeds, alone.** A zero that has once taken a departure for tilt
  reads "no speed change" from then on; the filter believes that over the motor tone, and
  the standing train it then believes in confirms the zero. So a second filter runs
  alongside without the acceleration, and a speed change counts by the product of what the
  two give it. (The second alone is no good either: it can't tell a standing train from a
  slow one, takes the end of every stop for braking still, and argues the direction away.)
- **The zero is pinned where the train certainly stands**: while a door chime sounds, and
  between the chimes if both filters have it standing. Not while it stands with the doors
  shut: nothing else tells that from the first seconds of pulling away, and such seconds
  count as nothing known. If the gyro frame ever drifts far enough that the outlier density
  beats the tight stopped density at open-door stops (`|y|` past ~0.4 m/s²), persisting as an
  outlier (or inverted hemisphere) for `ZERO_RECOVER_S` consecutive open-door seconds while
  not being handled (`turning < ZERO_RECOVER_MAX_TURNING`) inflates the zero covariance back
  to `ZERO_START_SD`², snaps `up` if inverted, forgets stale heading if `|y| > ZERO_RECOVER_FORGET_Y`,
  and raises an adaptive drift walk (capped at `ZERO_WALK_MAX`, halving after each clean leg)
  so the zero recovers at the next stop and stays honest on genuinely drifting phones.
- **Loosely**: for the direction and the zero a reading counts as good to 0.15 m/s², not
  0.05. With 0.05 the few hundredths of a cruise steer the direction about, and the braking
  that follows reads as across the track.
- **The direction is given up only when the filter's belief jumps** (it had been following
  a platform's noise, not the train), and end for end a little every second, so that a
  sign learnt wrong is put right by the next departure.

**Curves.** A train at speed v turning at w rad/s accelerates sideways at v × w, and its
direction turns at w in the gyro frame. Sideways it reads 0.3-0.7 m/s² somewhere on every
ride, as much as a braking, and is above 0.1 for 9-20 % of the time a train moves; against
a resting phone's gyro and labelled speeds it is 0.9 of v × w (r 0.93-0.96 on most rides,
0.03 m/s² left over). The tracker uses it (`along.py`, Curves):

- with the phone resting, the gyro has w itself: the direction is kept fixed in the phone's
  own axes (turned as the phone's attitude in the frame turns), and each candidate direction
  subtracts its own sideways acceleration (`CROSS_GAIN` × v × w, with cross-track variance
  for track cant and speed uncertainty) before updating the direction and the zero—so curves
  work even before the direction is known and actively help identify it;
- when not resting, the direction follows curves through the angular random walk
  (`AXIS_WALK`), while both the random walk and end-for-end forgetting (`SIGN_FORGET`)
  freeze while the train stands with its doors open; the sideways reading over the believed
  speed above 10 m/s is still reported as a yaw rate that needs no resting phone
  (`Result.yaw_cross`), which the station layer takes where the gyro's can't be used
  (`stations.YAW_CROSS_SD`).

Taken out again, each for changing nothing or for the worse when removed one at a time: a
term for the curves as noise across the track, a loosening of the zero at readings that fit
nothing, and a separate case for standing with the doors shut. Kept, because a ride gets
worse without each: the hand-held turning above, the end-for-end forgetting, the loosening
of the direction at readings that fit nothing.

On leg distances none of this shows (the tables' numbers move by 0.1 at most); the live
localiser's median time to fix goes from 306 to 207 s, and P(path) from 0.892 to 0.905.
The numbers below and in the top README are with it.

Against the same filter given the whole recording's direction and zero (and against the
acceleration read only where the phone lies still, before all this), in the top README's
table. It is ahead of the second and behind the first, most on each ride's first leg (the
phone is carried on and put down while the train pulls away, the zero isn't known, and no
door chime has pinned it) and with the phone in a hand.

Two recordings from before the app recorded iOS's motion data have no rotation rate with
the bias taken out, and theirs is 6 mrad/s: the filter leaves the acceleration out until
the phone has lain still for ten seconds (`features/frames.py` `live_ok`), which on the
one that was in a hand throughout is most of the ride.

## Layer 2: which station (`stations.py`)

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
(`res.along.u` in hindsight, `res.live.u_frame` causally) is turned into true compass
degrees (`features/motion.py` `compass()` / `compass_frame()`). Three layers guard against
uncalibrated or drifting compasses on steel electric trains:

1. **Sensor accuracy gate** (`MIN_MAG_ACCURACY`): drop frames where magnetometer calibration
   accuracy is below medium (`< 1`).
2. **Gyro-frame drift gate** (`features/motion.py` `compass_drift()`, `HEADING_MAX_DRIFT` =
   60° in a 5-minute sliding window): magnetic north rotated into the gyro frame stays fixed
   through hand rotations and track curves; once its 5-minute span exceeds 60°, compass is
   latched off for the rest of the ride.
3. **Bounded single-shot Bayes update** (`HEADING_SD` = 30°, `HEADING_P_BAD` = 0.1): each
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
checked in. The leave-one-out fits are named after recordings, so they go to
`data/phone-sensor-fusion/params/without-<id>.json` instead.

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

Leave one ride out, fit on the rest, infer on it, and score it against its labels. The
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
