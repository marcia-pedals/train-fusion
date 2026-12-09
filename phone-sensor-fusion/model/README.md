# Model

Two small HMMs, one on top of the other.

## Layer 1: mode, regime and speed, once per second (`states.py`, `emissions.py`, `infer.py`)

Hidden state = (mode, regime, speed), 613 states:

- **moving** at one of 152 speeds, 0.25 … 38 m/s, in one of four **regimes**: braking,
  coasting, or accelerating at part or at full traction (how the speed changed over the
  last second);
- or standing, in one of five modes visited in order: **stopped, doors not yet open →
  door-open chime → doors open → door-close chime → stopped, doors closed** → moving.

Transitions (per second):

- moving: the next second's regime is drawn from P(regime | regime, speed), then the speed
  changes by a step drawn from P(step | that regime, speed); a step that reaches 0 means
  stopping. Both are tables per speed, learned from the speed labels (below);
- standing: leave each mode with probability 1 / (its mean duration); from
  "stopped, doors closed" pull away accelerating (at part or full traction, as often as
  the labels do), with a positive step. The chimes' durations are learned; the three
  waits (before the doors open, doors open, after they close) are set to a mean of 1200 s
  (`fit.LONG_WAIT_S`). A train can be held for many minutes, and with the learned means
  (2-21 s) every second of a long hold counted against standing: one that the sensors can't
  tell from slow motion (phone in a hand) read as moving. At 1200 s a waiting second costs
  ~0.001 nats, and ending the wait ~7 nats once, which a chime or a departure pays easily;
- rare escapes: pull away again without the doors having opened (1 %/s), doors re-open
  (0.2 %/s), and from *any* state straight into the door-open chime (10⁻⁶/s). The last one
  is what lets a chime override a wrong belief.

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
| rumble level | speed (0 = standing) | Gaussian around a learned curve, plus a flat floor for levels that fit nothing | always |
| vibration levels (2 bands) | speed | same | phone resting (in a hand they measure the hand: on the held curves, fitted, a still hand read like a train at 30 m/s) |
| along-track acceleration | the speed *change* over the second | Gaussian around sign × Δv + offset, with an outlier share; multiplies the transition | phone resting |

The Gaussian level terms are raised to a power < 1 (1 ÷ the autocorrelation time of their
residuals, learned): an HMM takes successive seconds as independent evidence, and a loud
stretch of track is not thirty independent reports of speed.

The regime is what gives the dynamics a memory. Without it every second's step was drawn
afresh, so a train braking for a stop could turn into one accelerating at full traction
for nothing; a single measurement that favoured a higher speed for a while (a tonal sound
read as the motor tone, with the phone being handled and the other sensors off) could pull
it there. In the labels a train goes from braking to accelerating, or back, only through
some seconds of coasting, and below line speed it hardly coasts: switching regime is rare,
and switching straight from braking to traction never happens. The learned tables say so,
and such paths now cost what they should.

Accelerating comes in two kinds, so it is two regimes. Full traction is a narrow curve (about
1 m/s² up to 12 m/s, falling to 0.36 m/s² at line speed); part traction runs below it (about
0.65 m/s² at low speeds, 0.15 m/s² under the curve higher up). Full traction is very sticky;
part traction is mostly the build-up to it at low speed and the easing off near line speed,
and a coast goes into part traction, hardly ever straight into full. The viewer's dynamics
page draws all of it.

Inference is exact: forward-backward for posteriors (`v`, `mode_p`), the forward pass alone
for what a live filter would say (`v_filt`), Viterbi for one consistent sequence (stops are
read off that). Distance is the running sum of posterior-mean speed.

The along-track acceleration has two nuisance parameters per stretch of resting phone (which
way the phone points, and a zero offset). `infer.py` runs once without it, regresses the
measured acceleration on the inferred change of speed per stretch (the slope comes out at
±0.9–1.0 on a ride with the phone resting), and runs again with it.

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
| yaw rate through the leg | speed × map curvature along a..b | phone resting |
| compass heading of travel | the track's heading along a..b, for that direction (sd 30°: it settles north- or southbound and barely votes on position); each leg's heading may be off altogether (20 %) | iOS's attitude in the recording, phone resting |
| pressure altitude through the leg | the track's elevation along a..b, up to a free offset per leg (sd 3.5 m) | a barometer in the recording |

The compass can drift: on one ride it turned 150° over the ride while iOS rated its
calibration high throughout, and heading, trusted, put the train going the wrong way.
Hence the chance that a leg's heading is off and says nothing.

Heading is also compared with the track's heading at each candidate station at the stop
itself. **A recording without a sensor simply contributes nothing for it**: rides
that have neither attitude nor barometer get exactly the beliefs they
got before these terms existed (checked: layer 1 identical, layer 2 within 3 × 10⁻⁶).

The travel heading comes from the phone's attitude and the along-track axis, and needs the
sign of the along-track acceleration (which end of the axis faces forward); that still
comes from layer 1's regression. Where the regression can't tell (a short or quiet
stretch) and the recording has an attitude, the sign is taken from that stretch's heading
agreeing with the others: a train doesn't turn round mid-ride. Its offset then comes from
the median of (acceleration − sign × speed change) over the stretch, re-estimated once
after a pass with that stretch's acceleration in. The failed regression's intercept would
be about 0, because `a_long` averages to 0 over its stretch by construction. A train
standing still reads minus the stretch's mean acceleration, up to 0.2 m/s² on a stretch
that spans a departure.

Not every stop layer 1 finds is a stop at a station: a hold at a signal, or other
trains' noise on a platform taken for motion. Each stop may be false (prior 5 % each, so a
run of them costs that per stop); the leg then runs on to the next one, and the false stops
fall anywhere along it. A
false stop splits a leg into two that fit no pair of stations, while the leg run on
through it fits one; that is how it shows. Only the distances decide this: the span's
total is what its distance gives it, and yaw, heading and barometer just share it out
among station pairs. (With them voting too, a ride whose heading fits the track badly
everywhere was best explained by calling most of its stops false.) The belief at each stop
is given that it was at a station; `p_real_filt` and `p_real` say how likely that was, from the
stops so far and from all of them. With this prior and the compass one above both at 0,
this is the layer as it was before.

A leg's relative distance error d / map − 1 is π N(0, σ²) + (1 − π) Laplace(0, b) with
π = 0.7, σ = 0.3 % and b = 4 % (`LEG_CORE`, `LEG_SD`, `LEG_OUTLIER_B`): a core of legs
measured well and a few far off. A Gaussian alone is far too narrow in the tails. The
shape is the one the viewer's leg errors page fits; the values are set by hand. Yaw, heading
and the barometer only share out the core's weight: they compare the track with positions
from the odometry stretched onto the leg, which a leg measured badly puts in the wrong
places, so each pair's outlier weight is what the distance alone gives it. The heavy tails
give every station pair some weight; yaw, heading and the barometer are only worked out for
the pairs within `LEG_PRUNE` (20 nats) of the best by distance.

A leg that fits no pair of stations for another reason (a wrong distance) doesn't wipe the
belief out either: with probability 10⁻⁶ a leg is "unexplained" and may be any hop ahead.

The split into two layers is exact as long as the map says nothing about speed (speed
limits are ignored) and layer 1's stops are right or false (a stop it missed reads as a
station passed). A joint (position, speed, mode) grid
would lift both conditions at ~10⁵ states; nothing in the data so far asks for it.

## Fitting (`fit.py`)

Everything is counted or averaged from labelled seconds: no gradient descent, no
hyper-parameter search (one small EM, below).

The dynamics: each labelled second gets a regime from the labelled speed change over the
5 s around it (beyond ±0.15 m/s²: braking or accelerating; within: coasting), and the
accelerating seconds are split into part and full traction by a two-component Gaussian
mixture over that acceleration, whose means, sds and shares vary with speed (EM, each step
kernel-smoothed over speed). Then, per regime and at every speed of the grid, each speed
borrows from its neighbours through a Gaussian kernel whose width is the narrowest that
holds 300 labelled seconds (the nearest-neighbour bandwidth rule): about 1 m/s where data
is plentiful, up to 10 m/s where it is scarce (coasting below line speed, part traction
above 20 m/s).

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
escape probabilities, the mean length of a wait at a stop, the outlier shares and floors, the station layer's distance error, yaw,
heading and barometer sds and weights, the chime pseudo-count.

Two things in the fitting are less clean than they look:

- The motor-tone tables are partly fitted to speed labels that were themselves traced from
  the motor tone (the 14 `tone` legs). Those tables will look better on such labels than
  they are. The cross-validated distances don't have this problem (the test ride's audio
  and labels are never seen), but it does mean the tables may be over-confident.
- The acceleration noise sd can only be fitted against speed labels that didn't come from
  the accelerometer: 400 s of data.

## Evaluation (`evaluate.py`, `schemas.py`, `../pipeline.py`)

Leave one ride out, fit on the rest, infer on it, and score it against its labels. The
labels only cut the ride up: each labelled stop gets a window (its labelled times ± 5 s),
and a leg runs from one labelled stop to the next.

Per leg, once with the filter (each second's speed given the measurements up to it) and
once smoothed (the whole ride): the **distance error**, speed summed from one labelled
door opening to the next, against the map distance between the two stations.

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

The layer-1 acceleration's per-stretch sign and offset come from the whole ride even for
the filter (see Layer 1 above), so "filtered" is causal given those.

`ride_view.py` writes, from the same inference, what the viewer's ride page shows
(`data/phone-sensor-fusion/rides/<id>/`). `model/plot.py` draws speed, mode and phone state
against the labels.
