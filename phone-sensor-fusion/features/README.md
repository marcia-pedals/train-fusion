# Features

Turn a recording into one row of measurements per second. Three stages, each using only
what the previous ones produced:

| stage | module | learned? | output per second |
|---|---|---|---|
| 1 | `frames.py` | no | door-chime presence (open, close); audio line spectrum; accelerometer line spectrum; rumble level; vibration level (2–10 Hz); gyro RMS; mean acceleration and rotation; the acceleration in the gyro frame, the phone's attitude in it, and per-second 3×3 covariances of 0.5–1.5 Hz acceleration sway and 1.0–3.0 Hz gyro roll (twice: for hindsight, and without looking ahead). If the recording has it: fused attitude and magnetometer accuracy |
| 2 | `phone_state.py` | no: thresholds on gyro RMS | phone resting / held / handled |
| 3 | `motion.py` | no | the horizontal acceleration in the gyro frame, in any phone state (the model finds the train's along-track acceleration in it); the yaw rate, where the phone is resting |
| – | `comb.py` | yes: which lines are ∝ speed, and likelihood-ratio tables | log-likelihood of each candidate speed, from a line spectrum with its steady lines taken out |

Stage 1 is cached in `data/phone-sensor-fusion/features/<id>.frames.npz`; the rest is cheap
and computed when needed. `frames.build()` writes it, and with it the viewer's audio spectrogram
(`spectrogram.py`, the only other thing drawn from the audio), which it also redraws when
the spectrogram's settings change; `python -m features.frames` or `python -m pipeline
--features` rebuilds both, several recordings at a time (`--jobs`, default one per core). Each module's docstring has the details; the essentials:

**Door chimes** (`frames.py`). A partial is present if its band is ≥ 12 dB above the
spectrum 100–400 Hz to either side; a chime is present if two of its three partials are.
The measurement is the fraction of the second for which that holds.
A door-open frame doesn't count if 1100 and 3300 Hz are also present: a 1100 Hz tone's even
harmonics land on all three open-chime partials (on one ride, a short tone while braking into a
stop, which the filter took for doors opening at 28 m/s). The chime has nothing at the odd
multiples of 1100 Hz: over every labelled open chime, 1100 Hz is at most 13 dB above its
neighbours and 3300 Hz at most 4.5 dB, against 51 and 28 dB in that tone. The veto takes out 3
of the 35,000 frames inside labelled chimes. Leave one out: that ride's live localiser lost
433 → 386 s; no other ride moves by more than 0.2 points.

**Line spectra** (`frames.py`). Power spectrum in dB minus its running median over frequency
(±80 Hz for audio, ±1.5 Hz for the accelerometer): the smooth spectrum shape goes, narrow
lines stay. Max-pooled over a few bins so that a line that moves within the second isn't lost.

**Steady lines taken out** (`comb.py`, `steady_removed`). Before the tables see a line
spectrum, each bin loses what it recently held: the excess power over the floor, minus its
80th percentile over seconds t−12 … t−3 (audio) or t−34 … t−5 (accelerometer), clipped at 0.
A line that stays put goes after a few seconds: a hum while
the train stands, a platform's tones, a hand's tremor. Without this, such a line reads as
motion at whatever speed puts a partial on it, for as long as it lasts (on one ride, a hum
through a three-minute hold read as 37 m/s until the doors opened). A line that moves, the
tone while the speed changes, keeps its level. So does one moving slowly: the gap before the
window is wider than the ±6 Hz pooling at the tone's slowest rate of change under traction.
The percentile, not a mean, because such hums flicker and a mean leaves half of them in; not a
maximum, because one loud second would then take out a real tone for ten. The motor tone at
a steady speed goes too: through a cruise the speed is carried by the dynamics. Leave one
out, against no subtraction: 90th-percentile leg distance error 11.1 → 4.8 % filtered and
4.2 → 2.2 % smoothed, worst leg (smoothed) 304 → 63 %.

**Speed from lines** (`comb.py`). Fitted from speed labels: (1) the ratios frequency ÷ speed
at which lines appear (the peaks of the ratio spectrum; 26.4, 52.7 and 58.1 Hz per m/s for
audio), and (2) per ratio and speed band, a table of log p(prominence | partial here) −
log p(prominence | no partial), with `on`'s pseudo-count scaled down by the band's `off / on`
sample ratio (`len(DETUNE)`) so empty high-prominence tail cells sit at 0 rather than
`+log(len(DETUNE))`, made non-decreasing in prominence by isotonic regression.
Applied, it sums the tables at ratio × v for every candidate speed v. Where a partial is
never visible (the motor tone below 10 m/s) the table comes out flat by itself.

**Phone state** (`phone_state.py`). Resting / held / handled from each second's log10
low-pass AC gyroscope RMS (`frames.gyro_ac_rms`, a causal 4th-order Butterworth low-pass at
10 Hz rejecting 20–40 Hz surface rocking resonances, then subtracting each second's 3-axis
mean so hardware DC gyro bias and steady train-curve yaw drop out) against two thresholds
(`-1.7` and `-0.6`).
Instantaneous and causal, with no transition lag when the phone is picked up or put down.
It decides what else is believed: the yaw rate and the vibration level describe the train
only when the phone is resting, and the wheel lines have tables per state. The train's
acceleration doesn't depend on it (below).

**The gyro frame** (`frames.py`, `acc_frame`). The accelerometer's readings turned back by
the rotation the gyroscope has measured since the recording started (its rates integrated,
bias removed), so that they are all in one set of axes that stays put however the phone is
held, turned over or carried. In those axes gravity is a near-constant vector, and the
train's acceleration shows as it does for a phone lying on a table: against speed labels,
the horizontal acceleration follows the labelled speed change at full size (slope about 1)
with a residual of 0.03-0.07 m/s² in a still hand, the same as lying still, and 0.1-0.45
while the phone is being handled. (iOS's own fused "user acceleration" keeps only 20-40 %
of it, `exploration/README.md` 11: its gravity estimate follows the accelerometer within
seconds, and a train accelerates for a minute.) The frame drifts only as fast as the gyro's
errors add up. `python -m exploration.gyro_frame` measures this.

In the same gyro frame, `vibration_covs()` also computes per-second 3×3 covariances of
causal 2nd-order Butterworth bandpass-filtered acceleration in 0.5–1.5 Hz (`sway_cov_*`,
lateral carbody sway perpendicular to the track) and rotation rate in 1.0–3.0 Hz
(`roll_cov_*`, carbody roll about the track axis), which `model/along.py` uses to find the
train's horizontal axis from the IMU alone.

There are two of them. `acc_frame` takes the gyro's bias out as its median over the
recording's quietest seconds, which looks ahead; the smoothed estimates use it. `acc_live`
doesn't look ahead, for the model's filter: where the recording has OS-calibrated
`device_motion["rot"]`, `live_gyro_rate()` tracks its implied gyro bias (`g - rot`) causally
over pairs of consecutive quiet seconds (initializing from the median of the first
`LIVE_BIAS_INIT` quiet seconds so a single transient startup reading cannot lock out the
jump gate, then capping how fast the estimate moves and ignoring discrete jumps) and
integrates raw `g` minus that tracked bias, falling back to `rot` until initialized.
Integrating raw `g` avoids both OS filter lag during sharp
handling knocks and discrete OS recalibration plateaus that otherwise tilt the gyro frame,
while still following slow thermal drift. Without `device_motion` (two early recordings), the
bias is the median over the still seconds so far, and the frame isn't used before there have
been ten (`live_ok`): the bias is 6 mrad/s, which turns the frame by a degree every three
seconds, and a phone carried onto a train isn't still for minutes. (The median over the
quietest seconds *so far* is no substitute: while the phone is carried it is off by tens of
mrad/s.)

**Motion** (`motion.py`). `horizontal()`: the acceleration in the gyro frame minus its mean
over ten minutes (gravity), across the vertical: two numbers per second, in any phone
state. The train's acceleration is in it along one direction, about a zero that wanders;
both are for the model to find (`model/along.py`). `extract()`, per stretch of resting
phone: vertical = mean accelerometer reading; yaw rate = rotation about the vertical minus
its median (in a hand the hand's turning swamps the track's, so this yaw rate stays a
resting phone's measurement; the model has another from the train's sideways acceleration,
`model/README.md`, Curves).

## Causality

Everything in stage 1 and 2 needs at most the current second (the accelerometer spectrum: a
5 s window centred on it), so it can run live. Taking out steady lines uses only seconds
before the current one. Of the two gyro frames, `acc_live` uses only the past. Stage 3
does not: the vertical is the mean over ten minutes around each second (or over a whole
resting stretch). The model's filter doesn't use stage 3's acceleration: it takes
`acc_live`, `sway_cov_live` and `roll_cov_live`, and tracks its own vertical, travel axis
and sign as it goes (`model/along.py` `Live`). The yaw rate's bias (its median over a
resting stretch) still looks ahead.

## What isn't pulling its weight

The vibration levels do matter on resting rides (removing them degrades hindsight stop
detection and causes the live localiser to lose its fix). The accelerometer line spectrum
(wheel rotation, `wheel` in the model) is used whenever the phone is resting or held, with
tables fitted per phone state.
