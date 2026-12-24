# phone-sensor-fusion

Where is the train, how fast is it going, and is it at a platform, from nothing but a phone
riding on it: the microphone, accelerometer and gyroscope recorded by the
[recorder app](../docs/recorder.md). No GPS, no network.

Built from labelled rides on Caltrain's electric trains, with the phone either lying on a
surface or held in a hand. Newer recordings also carry magnetometer and fused
device-motion data; the station layer uses compass heading (from the fused attitude) when a
recording has it.

## The accelerometer, in any phone state

The train's acceleration is read from the accelerometer whatever the phone is doing: lying
still, in a hand, or carried to a seat or to the door. The readings are turned into axes
that the gyroscope keeps still ([features/README.md](features/README.md), the gyro frame),
and the model finds the train's direction and the zero in them
([model/README.md](model/README.md), Layer 1). Before, it was read only where the phone lay
still. Leave one ride out, every labelled leg. Smoothed, before → after:

| | before | after |
|---|---|---|
| leg distance error, mean / 90th percentile / worst | 1.5 / 2.4 / 42 % | 1.0 / 1.9 / 8 % |
| ... legs with the phone in a hand | 1.3 / 2.8 / 3.8 % | 1.1 / 2.2 / 3.2 % |
| ... each ride's first leg (boarding, walking to a seat), mean | 1.9 % | 1.1 % |
| ... each ride's last leg (getting up, walking to the door), mean | 3.3 % | 2.1 % |
| wheels start, median / 90th percentile error, phone in a hand | 0.9 / 2.3 s | 0.7 / 2.0 s |
| wheels start, phone resting | 0.8 / 1.4 s | 0.4 / 1.0 s |
| wheels stop, phone in a hand | 0.7 / 2.0 s | 0.3 / 1.0 s |
| stops missing, spurious (of 202) | 3, 3 | 0, 0 |

The filter (what a phone could show at each second). The middle column is not something a
phone can do: it is the filter handed the direction and the zero fitted to the whole
recording, and is there to show what looking ahead was worth. The last finds them as it
goes ([model/README.md](model/README.md), Layer 1, "The filter"):

| | before | whole recording's direction and zero | found as it goes |
|---|---|---|---|
| leg distance error, mean / 90th percentile / worst | 2.3 / 5.1 / 34 % | 1.2 / 2.2 / 19 % | 1.8 / 4.0 / 26 % |
| ... legs with the phone resting | 1.9 / 3.9 / 34 % | 1.0 / 1.9 / 9 % | 1.2 / 2.3 / 10 % |
| ... legs with the phone in a hand | 3.7 / 7.1 / 34 % | 1.9 / 3.3 / 19 % | 4.0 / 9.9 / 26 % |
| ... each ride's first leg, mean / median | 7.3 / 4.0 % | 2.2 / 1.0 % | 4.5 / 1.2 % |
| ... each ride's last leg, mean | 3.1 % | 2.1 % | 2.5 % |
| wheels start, median / 90th percentile error, phone resting | 1.6 / 3.8 s | 0.7 / 1.6 s | 0.6 / 1.2 s |
| wheels start, phone in a hand | 9.0 / 17 s | 1.0 / 3.0 s | 2.5 / 16 s |
| wheels stop, phone resting | 1.2 / 3.0 s | 0.8 / 2.6 s | 1.3 / 3.2 s |
| wheels stop, phone in a hand | 1.5 / 3.0 s | 0.9 / 2.0 s | 1.1 / 3.0 s |
| live localiser: median time to fix; rides never fixed | 391 s; 2 | 198 s; 0 | 195 s; 1 |
| ... time lost; confidently wrong | 202 s; 164 s | 0; 0 | 0; 0 |

So, found as it goes: with the phone lying still, most of what the whole recording's gave,
and departures seen as early; with the phone in a hand, no better than before on distance,
though the typical departure is seen 6 s sooner. It is a tenth of a second *later* than before
to believe a resting train has stopped: the zero has drifted over the leg, and isn't pinned
again until the doors open. The filter also reads the curves in the sideways acceleration
(`model/README.md`, Curves): it turns the direction with them, and gives the station layer
a yaw rate in any phone state. That is what brought its time to fix from 306 to about 200 s; the
distances didn't move.

(The wheel times in a hand are partly an earlier model's own, `model/README.md`,
Evaluation; the distances are against the map.) Not done: the app's port.

## What doesn't work yet

- **The model doesn't know about not being on the train.** Every recording starts before
  boarding and ends after getting off. Steady platform tones sit exactly where the motor tone is at
  36 m/s, so until the first door chime the model believes it is on a fast train, and it
  can find a false stop on a platform. The first door-open chime re-anchors it
  (`P_REANCHOR`; only in a second where the chime is heard). When the rider is on the train is *labelled*
  (`presence.csv` in the labels, now about 25 minutes of off-train time), so an off-train
  state can be learned; a hand-built one was tried and removed (it could only be made to
  work by reporting every mid-ride start as "off the train").
- **Online (filter-only) estimates with the phone in a hand** lose the train for tens of
  seconds at a time when speech covers the tone at low speed. Smoothing repairs it; a fixed-lag smoother would be the online answer.
- **The hand-held ride reads long without the wheel lines.** Part of it is the tone constant differing between
  the two trainsets (wheel wear?); the rest is unexplained.
- **Wheel-rotation lines with the phone in a hand** use held tables fitted on the hand-held
  rides (two so far). Left out of training, one of them leaves too little held data, and its
  fold borrows tables from resting phones, which hurts it in cross-validation.
- **A long stand with the phone in a hand** can still read as creeping at a few m/s (one ride's
  longest hold: about 3.4 m/s, up to 8, for most of the three minutes in a hand, which makes
  that leg about 40 % long; it was 7.5 m/s and 75 % before the waits got a 1200 s mean and
  the vibration levels stopped counting in a hand). The motor tone says nothing below
  10 m/s, and its lines and the wheel lines pick up speech and handling: nothing tells
  standing from slow enough.
- **A leg with nothing to read the speed from** (no motor tone in view, as on that ride's leg
  after its long hold) runs at the dynamics' cruise, which can be far too fast; it then
  meets the stop from a speed no likely braking curve gets down from, and jumps to rest at
  the door-open chime (before the re-anchor needed a heard chime, it "stopped" early
  through a door cycle nobody heard, and crept the rest of the way).
- **Switches and level crossings** show nothing in one-second vibration levels.

## To come back to when there is more data

- **Magnetometer as a low-speed sensor.** How fast the magnetic field changes follows
  speed below 10 m/s, where the motor tone is silent, and the rotation-proof version
  (field strength only) might work in a hand. Found on two resting-phone rides; not in the
  model. Needs: a hand-held ride with the magnetometer, and two rides over the same track
  to see whether the field also repeats by place.
  [exploration/README.md](exploration/README.md), finding 9; `python -m exploration.magnet_speed`.
- **Heading and barometer are in the station layer but only tested with the phone lying
  still.** The barometer term would work in a hand, where yaw and heading don't; no
  hand-held ride has one. Not built: the door pressure step as a door detector, heading
  for a recording started inside the train, the barometer as a position clue before the
  first stop.
- **Wheel-rotation lines with the phone in a hand**: held tables come from two hand-held
  rides, and a hand adds lines of its own (a steady 4-5 Hz one on one ride). Needs a third
  to fit and test them properly.
- **An off-train state**, learnable now that `presence.csv` holds about 25 minutes of
  off-train time.

## Layout

The pipeline is five folders, each with its own README, used in this order:

| | | |
|---|---|---|
| [`exploration/`](exploration/README.md) | scripts that look at the raw recordings, and what they found | nothing downstream imports it |
| [`maps/`](maps/README.md) | the Caltrain line as a 1-D track model from OpenStreetMap: stations, curvature, switches, crossings | `maps/data/` checked in |
| [`labels/`](labels/README.md) | manual and semi-automatic ground truth: stations, door chimes, wheel stop/start, on/off the train, phone handling, speed | the labels themselves are in `~/data/train-fusion/recordings/labels/<recording>/`, not checked in |
| [`features/`](features/README.md) | measurements per second, from deterministic signal processing to small learned classifiers | cached in `data/phone-sensor-fusion/features/` |
| [`model/`](model/README.md) | the HMM over (mode, speed), the station layer on top, fitting, evaluation | `params/all.json` (fitted on every ride) checked in; the cross-validation fits go to `data/` |

`app/` exports the fitted model for the phone app's online inference, with what this
pipeline's online model believes about each recording, and checks the app's port against it
([docs/recorder.md](../docs/recorder.md)). [`viewer/`](viewer/README.md) is a web app with the evaluation's per-ride and per-leg
tables, and each ride in detail: spectrograms, the model's beliefs and the audio on one time axis. `common/` has the recording loader (the only code that reads the raw files) and paths;
`pipeline.py` runs features → fit → infer → evaluate; `tests/` checks the inference code
against brute force.

```
recording ──► features/frames ──► features/phone_state ──► features/motion ─┐
 (audio,        raw per-second      resting / held /         horizontal      │
  accel,        measurements        handled                  accel, yaw      ▼
  gyro)              │                                                   model/infer ──► model/stations
                     └── features/comb (learned: speed from spectral lines) ─►  mode, speed,     station,
labels ──► model/fit ──► params/*.json ─────────────────────────────────────►  distance         position
maps ────────────────────────────────────────────────────────────────────────────────────────────►
```

## Running it

Inside the repo's nix shell (`direnv allow`; or prefix commands with `bin/psf-dev`), from
this directory. Recordings are in `~/data/train-fusion/recordings/raw/<id>/` and labels in
`~/data/train-fusion/recordings/labels/<id>/`, shared by every worktree (`common/paths.py`):
`just sync-recordings` fetches both from the bucket (and uploads new labels). What the code
computes goes to the worktree's own `../data/phone-sensor-fusion/`.

```sh
python -m pipeline              # features if missing, then leave-one-recording-out: fit, infer, evaluate; kept as a run (--name)
python -m pipeline --ablate     # ... also with each measurement removed / alone
python -m pipeline --jobs 4     # ... 4 recordings / folds at a time (default: one per core; a fold's worker holds every ride's features)
python -m pipeline --final      # fit on every labelled recording -> params/all.json
python -m model.plot            # result plots -> data/phone-sensor-fusion/model/<id>.cv.png
python -m model.schemas && (cd viewer && npm install && npm run dev)   # the results viewer, http://127.0.0.1:3040 (just psf-view: on the tailnet)
python -m pytest -q tests
```

(`just psf [--ablate|--final]` and `just psf-view` from the repo root do the same.)

To add a recording: label it ([labels/README.md](labels/README.md): about ten minutes with
the proposal scripts when the chimes are clean), then rerun the pipeline.

Rebuilding the map (only if OpenStreetMap changed): `python -m maps.fetch_osm && python -m maps.build_track`.

## Design choices that keep later steps open

- **Magnetometer, barometer.** A new sensor is a new array in `features/frames.py` and a
  new emission term in `model/emissions.py` (heading against the track's heading at the
  believed position, pressure against elevation). The station layer already carries the
  position needed to look those up; `maps/data/profile.csv` already has heading (elevation
  is not downloaded yet). Nothing else changes. Two things were deliberately *not* built
  because a magnetometer makes them easy: anything for curves with the phone in a hand,
  and a compass prior on which way the train is heading (the filter finds that from the
  first departure, `model/along.py` `Live`; a heading would give the axis before it).
- **Online, on the phone.** All per-second features need at most a few seconds of signal;
  the phone-state classifier is an instantaneous threshold on gyro-energy; the HMM has 461
  states and its forward step is one 461 × 461 matrix product per second (sparse: a state
  can reach about 40 others); the station layer updates once per stop.
  `v_filt` in the results is what a live filter would have reported: the acceleration it
  uses is read in a gyro frame that doesn't look ahead, with gravity pinned at calm
  door-chime stops and the travel axis identified from carbody vibration anisotropy and
  departure/braking cues (`model/along.py` `Live`), running directly alongside the single
  forward HMM pass (no shadow blind HMM and no 24-direction particle filter). At each stop
  detected by the causal station layer, `Result.pending_at()` causally re-projects the
  prefix up to that stop so earlier legs benefit from the refined heading and gravity.
- **Labels can't leak into the test.** Speed labels use the map (each leg is scaled to its
  map distance), so the map distance of a *test* leg is never seen by the model that is
  tested on it: models are always fitted on other recordings.
