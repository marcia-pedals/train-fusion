# The phone recorder (`ios/`)

A one-screen iPhone app for recording a train ride from the inside: audio (to hear the
door chimes and the traction motors) plus raw accelerometer, gyroscope and magnetometer
samples and the barometer, all
with timestamps that convert to exact clock time. One button starts and stops a recording;
after each one the app asks whether to upload it (through the backend, to
`gs://train-fusion-recordings/raw/`), and it can share each ride's Train Measurements
(asked when the first recording starts). Signing in is optional; it links what's shared to the
account. What the app does about accounts, uploads, Train Measurements and keeping recordings is
in [accounts-and-uploads.md](accounts-and-uploads.md); the backend's API in [api.md](api.md).
Recording carries on with the app in the background and the phone locked.

The recordings are used by [phone-sensor-fusion/](../phone-sensor-fusion/README.md), which infers the
train's stops, speed and position from them. `just sync-recordings` downloads them to
`~/data/train-fusion/recordings/raw/<bucket dir>/`, shared by every worktree (and syncs their
labels, `recordings/labels/` there, both ways).
The bucket dir is the recording id plus the backend's suffix, `<id>-<8 hex>`, for uploads
made since uploads went through the backend; plain `<id>` for older ones.

## Screens

Three, behind a tab bar:

- **Measure**: what the model believes right now (next section), under a thin header.
  The header has "Not recording" and 00:00, or "Recording" and the elapsed time, beside
  the record (stop) button. With nothing going on the middle of the screen says "Tap ⦿ to
  start." (the button's symbol, not its colour). While the sample ride is on the phone, a
  button at the top, "Not on train? Play sample ride", plays it back (not while recording). If microphone access was refused there's
  a banner saying rides can't be recorded, with Open Settings, looked at again whenever the
  app comes to the front. Starting a recording asks only for the microphone: the barometer
  is opt-in, from Settings. While recording, and the first row is the train ("Enter
  trip and car number"; tap for a sheet with trip number, car number and upper / lower /
  vestibule, whose Save refuses numbers that can't be right; tap again to edit or clear;
  it goes into `meta.json` and the model doesn't use it). When a recording is being
  replayed it has two lines: a progress bar with elapsed / total time and which recording
  it is; and previous stop, play / pause, next stop and the replay speed (1× to 64×, or as
  fast as it goes). "Stop" means a stop the model found (below); with none left in that
  direction the buttons go to the beginning or the end. The model only runs forwards, so
  going back replays from the start, flat out, to the place (a second or two). Tapping the
  Measure tab again leaves replay.

  Under the status line are four tabs: Trip, Sensors, Belief and **Labels**, what the rider
  says about the ride. Labels has the car typed in (with Edit), then a button, "Wheel
  start/stop", to tap as the wheels start or stop turning, and a table of the times tapped
  (the moment the finger came down), newest first, each with the station nearest to where the
  train was then, and a delete button (confirmed first). Where it was is from the current
  belief: the distance run, fixed at the stops. The nearest station can be one the train runs
  through. Until the station is fairly sure it
  says –. The model uses none of it. When
  a recording is replayed the tab shows what was saved, with nothing to change it: the car,
  and all the times at once, each with its station from the ride's saved trajectory.

  The beliefs are shown for a rider, not a statistician, in four compact cards. Each
  keeps its size whether or not it has anything to show yet (a greyed-out skeleton stands
  in), so the screen doesn't jump as fixes arrive:
  1. one line for what the train is doing: "Listening for door chimes…" until the first
     door chime, opening or closing (before that the model can't tell a platform from a
     train), then the speed with its 90 % interval and an arrow for the most likely of
     braking (red, down), coasting (blue, level) and accelerating (green, up), or the
     doors' state, or "Train stopped";
  2. where it is: north- or southbound, the last station and the next with the train
     between them and the distance from each, and how sure it is in a word, with the
     runner-up segment beside it while it isn't confident. From the wheels stopping at a
     station until 10 s after they start again, the **stop widget** is there instead, the same size: the
     station's name, a bar of time with a tick where the wheels stopped or started, where the
     doors began to open or close (an icon under it, and the bar coloured while the chime
     sounds) and at the scheduled departure (a clock), and how long the train has stood
     (docs/stop-timeline.md, "In the iOS app");
  3. icons for how good the information is: the phone (lying still / held / being moved),
     the motor tone, the along-track acceleration, and the wheel vibration. Green good,
     yellow fair, red missing, grey not in play. Tap for each one's state and a number;
  4. the last four stops, newest first: station, and when the doors opened and closed (the
     start of each chime). Stations are named by working back from the current fix along
     the measured leg lengths, so the table stays a skeleton until the fix is confident.
- **Settings**: miles and mph, or kilometres and km/h; **Phone Data**: Keep Recordings
  (None, Last 3, All); **Sharing**: Measurements (Ask, Always, or Never),
  Recordings (Ask or Never), and Delete Shared Data, a screen of its own
  so it isn't tapped by accident, with "Delete all shared Train Measurements" and "Delete
  all shared Full Recordings" (each confirmed; done by hand within 30 days); the account
  (sign in with Apple, Google or an email link; sign out; delete account); on a phone with a
  barometer, **Advanced**: Record Barometer; the privacy policy; and last, the app's version and build number. Record
  Barometer is the app's own setting (off to begin with), turned on and off there.
  Recordings get the barometer only with it on and Motion & Fitness access given, and never
  ask for access themselves: turning it on asks, the first time. On without access, a
  warning under it says the barometer isn't recorded, with a link to the app's page in iOS
  Settings, where Motion & Fitness is turned on.
- **History**: the rides on the phone (`Application Support/rides.json`; a ride outlives its
  recording), then, under "Shared, not on this phone", rides deleted from the phone that
  still have something shared. When there are both, each is a section that folds away
  (tap its header); the first starts open, the second folded. A row is titled by the day and where the
  model heard the ride start and end with the short station names ("Jan 5 · Millbrae → San Jose"; "Jan 5 · Unknown
  ride" if it named no stop), then the time and size (while the recording is on the phone), then what's
  shared, in words ("Not Shared", "Shared: Measurements", "Shared: Measurements,
  Recording"), followed by anything under way ("Sharing Recording 43%", "Couldn't share
  Measurements"). Tapping a row opens the ride, titled like the row: over everything one line,
  its time and car (if typed in, with where in it), then two tabs, opening
  on Trip.
  **Trip**: Play back while the recording is on the phone (Stop playback for the ride being
  played back), then the same stops table as the Measure tab's Trip tab, with only the stops
  the model found (none of the trip's other stops), made from what the
  ride kept of the model's final belief (its stops, station confidence, and the trip and
  schedule from meta.json's `inferred`; the trip typed in, if any, in place of the inferred
  one; the trip isn't a button here: it can't be changed). **Settings**: **Sharing**, a row each for
  Train Measurements and Full Recording with its state in words and Share (asking first, as
  in [accounts-and-uploads.md](accounts-and-uploads.md)) or Unshare (confirmed first; asks
  for that ride's to be deleted); then **Phone Data**: Delete Full Recording
  (with its size, and "Keeps the ride in History") and Delete Ride. A ride
  that's only shared offers just Unshare. Deleting
  from the phone brings what's shared up to date at once, so the ride shows under "Shared,
  not on this phone" if anything of it is shared. Replay plays a finished recording back through the
  model (while recording, Play back says to stop the recording first), to watch the beliefs without being on a train.

  What's shared is kept on the phone (rides.json; the rides not on the phone in
  `shared-elsewhere.json`, made from the server's copy of their measurements) and brought
  up to date from the server (`GET /v1/measurements`, `GET /v1/uploads`, with the device
  secret and the account if signed in) when History appears, when it's pulled down and
  when the app comes to the front. Anything marked for deletion shows as not shared;
  sharing it again undoes that.

## Online inference (experimental)

While recording, the app runs `phone-sensor-fusion`'s model on the live sensors and shows
its belief about the last second, using only the past: speed (a number and the whole
distribution), what the train is doing (moving, or where in the stop cycle), what the phone
is doing (resting / held / handled), and where on the line it thinks it is (station and
direction after each stop, and distance since). Nothing is shown until a door chime, opening
or closing, has been heard: before that the phone may not be on a train at all.

The belief is about the second that has just ended. One measurement arrives late: the
accelerometer's line spectrum (wheel-rotation lines) uses a 5 s window centred on its
second, so it is ~3 s behind. The engine therefore keeps a *settled* belief, 3 s back, that
has every measurement, and each second steps a copy of it forward through the seconds
since with everything else that is already in; that copy is what is shown. Stops, leg
distances and the station layer advance with the settled belief.

Stops and stations are the pipeline's, run as it runs them causally
(`phone-sensor-fusion/model/stations.py`, `localise(causal=True)`): the first stop is when
a door chime has been heard for a second; after it, a stop is counted once the train has
stood for 10 s after moving for 20 s, whatever the doors do. At each stop the filter's
beliefs since the first stop are smoothed given everything up to then (a backward pass),
and the station layer is run again over every stop so far on the speeds that gives. Any stop
may be false (a hold at a signal): the layer says how likely each was at a station, and
names each stop after the most likely explanation of them all. Between stops the position is
the last real stop's station plus the distance since.

`ios/TrainRecorder/Inference/` is a Swift re-implementation: `Features.swift` (per-second
measurements, with Accelerate for the FFTs), `Along.swift` (the along-track acceleration's
tracker, and the reading of the ride so far again at each stop), `Rumble.swift` (the rumble's gain offset, learnt as the ride goes), `Engine.swift`
(phone state, the HMM's forward step, stops, the smoothing at each stop), `Heading.swift` (the compass heading of travel), `Stations.swift` (the station
layer), `Patterns.swift` (the stop patterns it weighs, from the timetable), `LiveDial.swift` (the acceleration dial between beliefs), `Drivers.swift` (live and
replay) and `ReplaySources.swift` (a recording's files as a replay's input, and the dump of
a replay). The fitted model and the track come from `model.json` in the bundle, and the
timetable from `gtfs.json` (the newest static GTFS feed in the shared data directory, cut
down to each trip's name, service, route, and stations with their scheduled times), both
written by `just ios-model`. The station layer's stop patterns are the trips running within
an hour of when the ride started; with no `gtfs.json`, on a day the feed has no trips, or
for the sample ride, it weighs only the all-stations fallback either way. Once the position
is confident, the app guesses which of those trips it is (`RideTimetable.trip`): among the
trips of stop patterns not ruled out, those not scheduled to leave a stop more than 2.5
minutes after its doors closed, the latest; the Trip tab then shows how far each departure
was off the schedule, and the stops still to come. Each stop's departure is the start of
the door-close chime and its dwell from the start of the door-open chime to that; where a
chime wasn't heard, they are taken from when the train stood and moved instead, marked
"?"; while the train is still there, they count up as if it left now. Nothing else is shared with the Python code, on purpose (see
AGENTS.md).

Cost: one second of data takes a few milliseconds to process, done once a second on a
utility-priority queue; the sensor callbacks only append to buffers. Each stop costs more:
the filter over the ride so far again, the backward pass over it and the station layer over every stop so far, both
growing as the ride goes on. The filter's beliefs since the first stop are kept for that,
about 18 MB an hour.

The model is the pipeline's, step for step: the train's acceleration is read in any phone
state, from the accelerometer turned into a frame that the gyro keeps still, along a
heading and about a gravity that the tracker finds as it goes, from the door chimes (the
train stands) and how the carbody shakes (which way the track runs); at each stop the ride
so far is read again with the heading and gravity as they are known by then; the yaw rate
comes from the sideways acceleration that goes with it; and at each stop the compass heading of the direction the
tracker believes, over the half minute the train arrived in, is set against the track's
(`phone-sensor-fusion/model/README.md`). The phone's state (resting, held, handled) is the
second's gyro level against two thresholds. The rumble's level is relative to standing:
each recording's gain offset (phones and pockets differ by several dB) is learnt from the
first door cycle on, from seconds the filter is sure of and the phone isn't being handled,
and the rumble then weighs each
step by how it changed (an AR(1) residual) rather than each second by its level. The
smoothing at each stop lets only the first door-open chime re-anchor the belief. There is
no barometer in it (the app still records one).

One thing the online version can't have as the offline pipeline does: the gyro's yaw rate
while the phone rests leaves out the ends of the resting stretch, and stretches too short;
the pipeline knows where a stretch ends, the app only how far it has got. Without it
(`-causal`, below) the app and the pipeline agree throughout, but for rounding.

### The acceleration dial

Under the sensors' lines (tap the row of icons) is a dial of what the acceleration's tracker
believes, drawn as if the screen were a window onto the floor: a direction on it is that
direction in the train, however the phone is turned (for a phone held upright, the top of
the dial is away from whoever holds it).

- The rim: how likely each direction is the train's front. An even glow: nothing known;
  two opposite arcs: the axis, but not which end is the front; one arc: known.
- The line: the train's axis, dashed until the front is known.
- The patch at the centre: where zero acceleration may be (two standard deviations). It
  shrinks as the tracker learns how the phone is tilted.
- Two vectors from the centre with a dot at each head: the acceleration now, along the
  train's axis and across it. Speeding up, the first points at the front. The rings are at
  0.5 and 1 m/s².

The belief changes once a second. Between beliefs `LiveDial` follows the phone's turning
(the rotation rate, tied to the gyro frame at each belief) and reads each accelerometer
sample on the latest belief's frame, smoothed over 0.3 s; the dial is drawn 30 times a
second. So the vectors are not what the model used (that is the belief's own reading, over
two seconds and with the curve's part handled). A replay does the same from the recording's
samples, shown over the time each second is given. Each sample costs a few multiplications.

### The other charts

On the Sensors tab, beside the dial: the latest second's vibration level (2 to 10 Hz,
from the accelerometer) and the rumble (from the audio), each a bar filled to its
reading, with a dashed line where the belief expects it and a band of one sd about that.
A bar the filter didn't weigh that second is greyed (the vibration level counts only while
the phone rests; the rumble only once its offset has locked on). Under them, the two line
spectra the combs read: Sound (the motor tone) and Vibrations (the wheel lines), drawn
either raw (the power spectrum in dB) or cleaned (what the comb scores: over the local
floor, steady lines out), each 4 bins to a bar (their maximum). Dashed orange lines are
where the comb expects its lines at the filter's speed for the second the spectrum
describes (the Vibrations one is ~3 s behind; none while the train more likely stands).
The switch only changes the bars drawn: the lines are the model's either way.

On the Belief tab, above the station and stop-pattern cards: P(state) (the stop cycle's
five states, then accelerating, cruising and braking) and P(speed) at the filter's
0.25 m/s, both on a fixed scale of 0 to 1.

### The sample ride

The first time the app runs it puts a **sample ride** in History, "Sample: San Francisco →
Palo Alto", so the app can be tried without a train (by the store's
reviewers too). It's generated as it plays (`Inference/SampleRide.swift`), so the real
feature extraction and filter run on it as on a recording. Only the stop list and each
stop's dwell are hard-coded (made up); the rest comes from simple models and noise. The
train runs as fast as the speed limits allow, with an electric train's acceleration and
braking; the limits are the line's 79 mph, curves (from the map's curvature, at the
sideways acceleration a canted curve allows) and 25 mph leaving 4th & King. Positions,
heading and curvature come from the map in `model.json`, and from those the
door chimes, motor tone and rumble, wheel lines and vibration, the carbody's sway and roll
(about as strong as real rides'), and the accelerometer, gyro
and attitude of a phone lying flat. Same seed every time, so it replays the same.

On the phone it's just a `meta.json` with `"sample": true` (and the stops, for History).
It can be played back and deleted like any ride (it isn't put back), and never shared.
Each launch rewrites its meta.json (keeping its date), so its stops follow the generator.

### Checking it against the pipeline

```sh
just ios-model            # in the nix shell: model.json, gtfs.json + reference features
bin/ios-replay-cli        # on the Mac, no Xcode: the inference as a command-line program
just ios                  # generate the Xcode project
bin/ios-sim-replay        # outside the nix shell: build, load the recordings, replay, compare
```

Both scripts replay every recording in the shared data directory flat out and run
`python -m app.compare` on the dumps: feature-by-feature agreement with the Python
pipeline; the app's beliefs (filtered speed, the acceleration's direction, stops, the
station layer at each stop and its stop patterns, the stations of all of them at the end) against the pipeline's
online model; then, for labelled recordings, the app's online speed, leg distances and
stations against the labels and the map.

- `bin/ios-replay-cli` builds `Inference/` (all but `Drivers.swift`) with `ios/replay-cli/main.swift`
  for the Mac and runs that: the same feature extraction, engine and replay input as the
  app, without the app around them. `bin/ios-replay-cli sample` runs the sample ride.
- `bin/ios-sim-replay` builds the app, copies the recordings into the simulator's copy of
  it and replays each there (launch arguments `-autoreplay <id> -replayspeed max -dump`).

With `--causal` both replay without the gyro's yaw rate (`-causal`) and compare with the
pipeline run the same way, also on the app's own features (which the dump includes): there
the two should agree but for rounding, which checks the port of the model apart from the
port of the features. `--exact` does the same without acceleration, yaw and heading at
all. To watch instead, open the app in the simulator and press a recording's replay button
in History.

A replay puts the audio on the recording's clock as the pipeline does: by
`audio_timing.csv.gz`, with silence where capture stopped, and with the encoder's delay
where the recording states one.

The model isn't on the phone-loading path yet: `model.json` and `gtfs.json` are simply
built into the app (so the timetable is as fresh as the last build),
and replay only sees recordings that are in the app's own Documents folder.

## Setup

```sh
just ios-config   # once the backend is deployed (docs/deploy.md): ios/Config.xcconfig (gitignored)
just ios          # generate the Xcode project (xcodegen) and open it; then run on the phone
```

`ios/project.yml` is the source of truth for the Xcode project; the `.xcodeproj` is
generated and not checked in. Re-run `just ios` after adding files, or after `just ios-config`.

The app holds no credential: uploads go through the backend, which hands out signed URLs
(docs/api.md). `Config.xcconfig` only says where the backend is, and Identity Platform's
API key (restricted to this app's bundle id) and Google client id for sign-in, and the public
site's host (the privacy policy link, `infra/hosting.tf`). Without it
the app records and replays as usual but can't upload or sign in.

Build from a shell outside the nix dev shell: its linker breaks Xcode's link step.

## A recording

`Documents/recordings/<id>/` on the phone (also visible in the Files app, and in Finder
with the phone plugged in), uploaded as `gs://train-fusion-recordings/raw/<id>-<8 hex>/`. `<id>` is
the start time in UTC, e.g. `20261115T181502Z`.

| File | |
|---|---|
| `audio_000.m4a` | AAC-LC, mono, 96 kbit/s, 48 kHz (the phone's own mic, no gain control or voice processing). ~45 MB/hour |
| `audio_timing.csv.gz` | `segment,frame,frames,uptime_s`: one row per captured buffer (~0.1 s): frame `frame` of `audio_<segment>.m4a` was captured at `uptime_s` |
| `accel.csv.gz` | `uptime_s,x_g,y_g,z_g`: raw accelerometer, 100 Hz, in g (gravity included) |
| `gyro.csv.gz` | `uptime_s,x_rad_s,y_rad_s,z_rad_s`: raw gyroscope, 100 Hz |
| `mag.csv.gz` | `uptime_s,x_ut,y_ut,z_ut`: raw magnetometer, 100 Hz, in µT. Uncalibrated: the earth's field plus the phone's own bias and anything magnetic nearby |
| `baro.csv.gz` | `uptime_s,pressure_kpa,relative_altitude_m`: barometer, about 1 Hz. The altitude is iOS's, relative to the start of the recording. Empty unless Record Barometer (Settings, Advanced) is on and "Motion & Fitness" access was given |
| `device_motion.csv.gz` | iOS's own fusion of the motion sensors, 100 Hz (below) |
| `clock.csv` | `uptime_s,unix_s,ntp_offset_s,ntp_round_trip_s`: how uptime maps to clock time (below) |
| `meta.json` | device, app version, start/end, audio format and input, sample counts, and `ride`: what the rider typed in about the train (`trip_number`: the trip the rider overrode the inferred one with, or null; `car_number`, or null; `car_position`: `unspecified` / `upper` / `lower` / `vestibule`; `car_end`, which end of the car along the line, missing from older recordings: `unspecified` / `north` / `middle` / `south`), or null; `wheel_start_stop_uptime_s`, when the rider tapped that the wheels started or stopped (which of the two isn't said), in order, missing from older recordings; and `inferred` (below). Uploaded last: if it's in the bucket, everything is |

`meta.json`'s `inferred` is what the app's model believed when the recording was stopped
(null if it wasn't stopped properly, or the model never ran): `stops`, one per stop it
found (above), each with `stopped_uptime_s` (when the train started standing),
`doors_opened_uptime_s` and `doors_closed_uptime_s` (the start of each chime; null where
none was heard), `station`, its best guess (null where it takes the stop for one not at a
station), and `scheduled_departure_unix_s`, when the trip was scheduled to leave that
station (the trip typed in over the inferred one if there is one, else the inferred trip;
null without a trip, or for a station not on it), and `instance`, the stop to about 0.1 s
(docs/stop-timeline.md; null if it wasn't found at that resolution, missing from older
recordings): `started_uptime_s`, `ended_uptime_s` (null if the train was still there) and
`events` (`kind`: `wheel_stop`, `open_start`, `open_end`, `close_start`, `close_end`,
`wheel_start`; `uptime_s`); `direction`; `station_confidence`, the probability it gave the last station
stop's station and the direction; `trip`, the scheduled trip it took the train to be
(`status`: `found`, with its `name`, or why there is none: `missing` (no schedule for the
day), `not_yet_known`, `unknown_pattern`, `none_fits`). Recordings from before `trip` and `scheduled_departure_unix_s` were saved
don't have them; some recordings from before `scheduled_departure_unix_s` have instead
`schedule`, the inferred trip's stations and when it was scheduled to leave each
(`station`, `departure_unix_s`). Recordings made with earlier versions of the app have a stop per
door opening heard, without `stopped_uptime_s`.
It's a convenience (History's titles come from it), not ground truth: the model in the app
changes, and the recording can always be replayed through a newer one.

`device_motion.csv.gz` is what iOS itself makes of the motion sensors (`CMDeviceMotion`).
It isn't just a function of the raw files: iOS has been estimating the gyroscope's and the
magnetometer's biases since long before the recording started, which a recording of a phone
lying still can't reproduce. Columns after `uptime_s`:

- `qx,qy,qz,qw`: the attitude quaternion as `CMAttitude` reports it, relative to the frame
  named in `meta.json` (`motion.device_motion_reference_frame`; normally
  `xMagneticNorthZVertical`: x to magnetic north, z up). Check the rotation's direction
  against the gravity columns before relying on it;
- `rot_*_rad_s`: rotation rate with the gyro bias removed;
- `gravity_*_g`, `user_accel_*_g`: the accelerometer reading split into gravity and the rest;
- `mag_*_ut`, `mag_accuracy`: the magnetic field with the phone's own bias removed, and how
  good iOS thinks that calibration is (-1 uncalibrated, 0 low, 1 medium, 2 high);
- `heading_deg`: compass heading of the phone's y axis, 0–360 from magnetic north.

On a train the steel and the traction currents disturb the magnetic field, so heading and
the attitude's yaw can be off; `mag_accuracy` is the hint.

Axes are the phone's (x right, y up, z out of the screen), so they depend on how the
phone is lying.

Usually there is one audio segment. If capture is cut off and resumes (a phone call, a
change of audio route), a new segment file starts; `audio_timing.csv.gz` says when each
one's frames were captured, so a gap is visible rather than silently closed up.

## Timestamps

Every sample is stamped with **uptime**: seconds on the phone's monotonic clock, the one
the sensors and the audio hardware stamp their own data with. It has nothing to do with
the time of day, and never jumps. `clock.csv` ties it to clock time, in two steps:

- every row: at `uptime_s`, the phone's system clock read `unix_s` (every 10 s);
- rows with `ntp_offset_s`: an NTP exchange (time.apple.com) at that moment found true
  time to be `unix_s + ntp_offset_s`, to within about `ntp_round_trip_s / 2`. Measured
  three times at the start, every 2 minutes, and at the end, whenever there's a network.

So for a sample at uptime `u`: **true unix time = u + (unix_s + ntp_offset_s − uptime_s)**,
using an NTP row (the one with the smallest round trip is the most accurate; they should
all agree to within their round trips, and comparing them over a ride shows any drift of
the monotonic clock, typically a few ms per hour). With no NTP rows (no network for the
whole recording), use `unix_s − uptime_s` from any row: the phone's own clock, usually
within a few tens of ms but unverified.

For audio: frame `n` of a segment was captured at the `uptime_s` of its buffer's row plus
`(n − frame) / sample_rate`. Decode the `.m4a` with something that honours the MP4 edit
list (ffmpeg, and so librosa / torchaudio / PyAV, do), so that decoded sample 0 is frame 0;
a decoder that ignores it yields 2112 extra samples (44 ms) at the front. `meta.json`'s
`audio.input_latency_s` is the hardware's reported capture latency, if you want to
subtract it (a few ms).

`meta.json` also has `*_first_sample_latency_s`: how long after its own timestamp the
first sample of each stream reached the app. A few ms to ~0.1 s means the stream's
timestamps are on the uptime clock as assumed.

## What can go wrong

- **Killed mid-recording** (crash, or out of battery; swiping the app away is handled):
  the sensor and clock files are fine up to the last few seconds (`gzip -dc` complains
  about the truncated end but outputs the data), but the last audio segment is unplayable
  (an `.m4a` needs its closing index). The list shows such a recording as "not stopped properly".
- **Uploads** run in a background URL session, so they finish with the app closed; what's in
  flight is in `Application Support/uploads.json`. A failed upload can be retried: objects
  already in the bucket are skipped, never replaced. In the bucket a recording is
  `raw/<id>-<8 hex>/` (the backend adds the suffix so two phones can't collide).
- Deleting in the app deletes from the phone only.

## The Android app

`android/` is a port of this app to Android: the same screens, the same recordings and the
same online model, against the same backend. Its recordings are in this format, converted
as they're written (Android's sensors use other units and signs), so everything above holds
for them, but that `accel` and `gyro` are asked for at 400 Hz
(and come at a rate of the sensor's own near it, often 400 to 500 Hz) rather than at 100 Hz, and with a few additions to `meta.json`: `platform: "android"` and the Android
version and device instead of `ios_version`; `motion.sensors`, `motion.timestamp_clocks`
and `motion.accel_gyro_requested_rate_hz`; `audio.segments[].encoder_delay_frames` (the priming the .m4a's
edit list skips, measured on the phone), `audio.silenced` (stretches when another app had
the microphone and Android gave this one silence) and `audio.timestamps`. What differs and
why: [android/README.md](../android/README.md).
