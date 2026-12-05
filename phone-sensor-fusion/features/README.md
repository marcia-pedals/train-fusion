# Features

Turn a recording into one row of measurements per second. Three stages, each using only
what the previous ones produced:

| stage | module | learned? | output per second |
|---|---|---|---|
| 1 | `frames.py` | no | door-chime presence (open, close); audio line spectrum; accelerometer line spectrum; rumble level; vibration levels; gyro RMS; mean acceleration and rotation. If the recording has them: pressure altitude, iOS's attitude |
| 2 | `phone_state.py` | yes: 3-state HMM on gyro RMS | P(phone resting / held / handled) |
| 3 | `motion.py` | no | along-track acceleration and yaw rate, where the phone is resting; with an attitude, the compass heading of the along-track axis |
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
harmonics land on all three open-chime partials (on ride J, a short tone while braking into a
stop, which the filter took for doors opening at 28 m/s). The chime has nothing at the odd
multiples of 1100 Hz: over every labelled open chime, 1100 Hz is at most 13 dB above its
neighbours and 3300 Hz at most 4.5 dB, against 51 and 28 dB in that tone. The veto takes out 3
of the 35,000 frames inside labelled chimes. Leave one out: ride J's live localiser lost
433 → 386 s; no other ride moves by more than 0.2 points.

**Line spectra** (`frames.py`). Power spectrum in dB minus its running median over frequency
(±80 Hz for audio, ±1.5 Hz for the accelerometer): the smooth spectrum shape goes, narrow
lines stay. Max-pooled over a few bins so that a line that moves within the second isn't lost.

**Steady lines taken out** (`comb.py`, `steady_removed`). Before the tables see a line
spectrum, each bin loses what it held over the last 10 s: the excess power over the floor,
minus its 80th percentile over seconds t−12 … t−3 (audio) or its mean over t−14 … t−5
(accelerometer), clipped at 0. A line that stays put goes after a few seconds: a hum while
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
log p(prominence | no partial), made non-decreasing in prominence by isotonic regression.
Applied, it sums the tables at ratio × v for every candidate speed v. Where a partial is
never visible (the motor tone below 10 m/s) the table comes out flat by itself.

**Phone state** (`phone_state.py`). Resting / held / handled from the log gyro RMS: Gaussian
per state, sticky transitions, forward filter. It decides what else is believed: the IMU
describes the train only when the phone is resting, and so do the vibration levels (the
model uses them for a resting phone only).

**Motion** (`motion.py`). Per stretch of resting phone: vertical = mean accelerometer
reading; along-track axis = principal axis of the horizontal acceleration; yaw rate =
rotation about the vertical minus its median. The along-track acceleration has an unknown
sign and a small offset per stretch, which the model estimates.

## Causality

Everything in stage 1 and 2 needs at most the current second (the accelerometer spectrum: a
5 s window centred on it), so it can run live. Taking out steady lines uses only seconds
before the current one. Stage 3 uses whole stretches for the vertical
and the along-track axis; live, those become running estimates that settle after the first
station-to-station cycle, or come from the magnetometer once there is one.

## What isn't pulling its weight

The vibration levels change no result. The accelerometer line spectrum (wheel rotation,
`wheel` in the model) is used whenever the phone is resting or held, with tables fitted per
phone state; with one ride of each kind, cross-validation can only ever apply tables
borrowed from the other state, so its measured benefit (hand-held ride: leg error 3.2 % →
2.1 %) is a lower bound on a properly fitted one, and its small cost on the resting ride
may be the borrowing.
