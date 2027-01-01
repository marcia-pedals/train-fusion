# The Android recorder (`android/`)

A port of the iPhone recorder (`../ios`, [docs/recorder.md](../docs/recorder.md)) to Android:
the same three screens, the same recordings (file for file, column for column), the same
online model, the same consent questions, accounts, uploads and settings, against the same
backend ([docs/api.md](../docs/api.md)). Where Android can't do what iOS does, or does it
differently, it's listed under [Differences from the iOS app](#differences-from-the-ios-app).

**Status:** tried on one phone so far. The first test build (version code 1) recorded, but
crashed when a recording was stopped, leaving it "not stopped properly"; version code 2
fixes that. The rest of [First things to check on a phone](#first-things-to-check-on-a-phone)
is still to be confirmed on a phone. On a laptop it builds, its tests pass (including a
whole recording, start to stop, with stand-ins for the microphone and encoder), and its
screens render as intended ([Tests](#tests)).

## Layout

| | |
|---|---|
| `core/` | Plain Kotlin (JVM), no Android: the port of the model (`inference/`: model.json and gtfs.json, the DSP, the features, the HMM, the acceleration's tracker and the station layer, replay), the recording format (`recording/`: the .m4a writer, gzip CSV, NTP, rides), and the backend client (`backend/`: the API, uploads, Identity Platform's REST API). Runs and is tested on a laptop. |
| `app/` | The Android app: capture (`recording/`), rides, uploads and the account (`store/`), replay (`replay/`), and the screens in Jetpack Compose (`ui/`). |
| `tools/` | Checking the port and the backend client without a phone (below). |
| `bin/android-config` | Writes `config.properties` (gitignored) from terraform, like `just ios-config`. |
| `bin/android-keystore` | Fetches the shared signing key from Secret Manager ([Signing](#signing)). |

How the iOS files map:

| iOS (`ios/TrainRecorder/`) | Android |
|---|---|
| `Inference/Model, DSP, Features, Engine` | `core/…/inference/Model, Dsp, Features, Engine` |
| `Inference/Along, Heading, Rumble, Patterns, Stations, StopEvents, LiveDial` | `core/…/inference/Along, Heading, Rumble, Patterns, Stations, StopEvents, LiveDial` |
| `Inference/Drivers` (replay), `Inference/ReplaySources` | `core/…/inference/Replay` (with `FileSource`, `ReplayDump`) + `app/…/replay/ReplayPlayer` |
| `replay-cli` (`bin/ios-replay-cli`) | `core/…/tools/ReplayTool` (`./gradlew :core:replay`) |
| `Inference/SampleRide` | `core/…/inference/SampleRide` (the same ride from the same seed) |
| `Inference/Drivers` (live) | `app/…/recording/LiveInference` |
| `Recorder, AudioCapture, MotionCapture, Clock, GzipWriter` | `app/…/recording/Recorder, AudioCapture (+ AacEncoder), MotionCapture, ClockLog`; `core/…/recording/Files, Ntp, M4aWriter` |
| `RecordingStore` | `core/…/recording/Ride` + `app/…/store/RideStore` |
| `Uploader, Backend` | `core/…/backend/Uploads, Api` + `app/…/store/Uploader` (WorkManager) |
| `Account, Keychain, AppSettings` | `core/…/backend/Identity` + `app/…/store/Account`, `app/…/platform/Platform` |
| `ContentView, BeliefView, StopWidget, BeliefCharts, HistoryScreen, SettingsScreen, UploadConsent` | `app/…/ui/MainScreen, BeliefView, StopWidget, BeliefCharts, HistoryScreen, SettingsScreen, Consent` (+ `Form`: the grouped-list pieces an iOS `Form` gives for free) |

As on iOS, the model's port is a re-implementation and shares nothing with the Python code
but `model.json` ([AGENTS.md](../AGENTS.md)): the build copies `../ios/TrainRecorder/model.json`
and `gtfs.json` (the timetable the station layer's stop patterns and the trip come from), both
written by `just ios-model`, into the app, so both apps always carry the same model and
timetable.

## Building

Needs a JDK (17 or newer) and the Android SDK (platform 36): Android Studio has both, or
`sdkmanager "platforms;android-36" "build-tools;36.0.0"`.

```sh
bin/android-config           # from android/, once the backend is deployed: config.properties
./gradlew :app:assembleDebug # app/build/outputs/apk/debug/app-debug.apk
./gradlew :app:installDebug  # onto the phone adb sees
```

Without `config.properties` the app records and replays as usual but can't upload or sign in.
With only the API's host in it (`API_HOST=…`), it uploads and shares Train Measurements
without accounts; signing in also needs the shared key ([Signing](#signing)) and the
settings in [Setting up sign-in](#setting-up-sign-in).

### Signing

Every build that goes on a phone, debug or release, is signed with one **shared key**, kept
in Secret Manager (`infra/secrets.tf`). Android installs an update only over a copy signed
with the same key, and Google sign-in only works from builds whose key it knows, so with
one key anyone's builds install over anyone else's and sign in.

```sh
bin/android-keystore    # from android/: signing.jks and keystore.properties (gitignored)
```

It needs `gcloud` logged in as one of the project's owners or someone in
`android_signers` (`infra/terraform.tfvars`), and prints the key's SHA-1. The key was made
once, by `bin/android-keystore --create`; never make another: losing or replacing it means
every tester uninstalls (deleting their recordings and device secret) to move to the new one.

Without `keystore.properties` the build is signed with this computer's own debug key. That's
fine for a phone only you install on, but it won't install over a build signed with the
shared key (or the other way round) without uninstalling first, and it can't sign in.

### Test builds for others

A tester needs an APK (the Play bundle below doesn't install by itself):

```sh
./gradlew :app:assembleRelease   # app/build/outputs/apk/release/app-release.apk, about 4 MB
```

- Sign it with the shared key ([Signing](#signing)).
- Raise `versionCode` in `app/build.gradle.kts` for every build you hand out. Recordings and
  shared Train Measurements carry it (`app_version`, e.g. `0.1-android (2)`), so a problem
  can be traced to its build.
- The release build shortens names, and its crash reports need that build's mapping to be
  read ([When it crashes](#when-it-crashes)). Release builds (`assembleRelease` and
  `bundleRelease`) copy it to `~/data/train-fusion/android-mappings/` (under
  `$TRAIN_FUSION_SHARED` if that's set), as `<version code>-<start of R8's map id>.txt.gz`.
  Don't delete those of builds people have.
- `./gradlew :app:assembleDebug` makes an unshrunk APK (about 65 MB) whose crash reports
  read as they are.

To install, open the APK on the phone (letting the browser or file manager install unknown
apps), or `adb install -r app-release.apk`. `just android-upload` (where `gcloud` is logged
in) puts it at **https://train-fusion.web.app/android-beta.apk**, a link that downloads the latest
uploaded build: a public bucket (`infra/android.tf`), so anyone with the link can install it.

### Setting up sign-in

Done once, by whoever runs the backend ([docs/deploy.md](../docs/deploy.md), "Android"),
after the shared key exists. The app's package is `io.github.marcia_pedals.trainfusion`.

1. **The certificates.** In `infra/terraform.tfvars`, `android_cert_sha1s`: the shared key's
   SHA-1 (`bin/android-keystore` prints it), and later Google Play's app signing key's (Play
   Console → App integrity), which is what Play's copies are signed with. Then
   `just tf apply` makes an API key for Identity Platform restricted to the app with those
   certificates (`google_apikeys_key.android`, `infra/api.tf`: the iOS key only works from
   the iOS app). The app sends its package and certificate with every Identity Platform
   request (`X-Android-Package`, `X-Android-Cert`).
2. **Google sign-in.** In the Google Cloud console (*Google Auth Platform → Clients*), an
   **Android** OAuth client for each SHA-1, with the package. The app signs in with the
   system's account chooser (Credential Manager) and asks for an ID token for the **web**
   client that Identity Platform's Google provider already uses: put that client's id in
   `infra/terraform.tfvars` as `google_web_client_id`.
3. **Email links** need nothing new: the link lands on the backend's `/auth/email-link`
   page, whose button opens `trainfusion://auth/email-link?…`, which the Android app
   handles as the iOS app does.

Then `bin/android-config` and rebuild.

### Release builds

For Google Play, `./gradlew :app:bundleRelease` (an .aab, minified), signed with the shared
key, which is then Play's *upload key* (Play signs what it hands out with its own app
signing key, whose SHA-1 goes into `android_cert_sha1s` and its own Android OAuth client).
For Google Play, outside the code: the Data safety form (audio, other sensor data and
precise location via Train Measurements, email and user id when signed in, device
identifier; Train Measurements are *shared* with third parties, recordings only with the
developers; encrypted in transit; deletion in the app), the privacy policy URL, and a web
page or address for account deletion requests (Play requires one besides the in-app
deletion).

### The "Update available" banner

When Google Play has a newer version (a higher `versionCode`) for the phone, the Measure
screen says so while nothing is recording or playing, with a button that runs Play's own
full-screen update (`platform/AppUpdates`, the Play In-App Updates library). It asks Play each
time the app is opened or returned to. Only copies installed from Play (internal testing
included) ever show it, not ones from adb or `just android-upload`'s link. Play can take a
while (hours, sometimes) to tell a phone about a new upload; opening the app's page in the
Play Store on the phone usually makes it look again.

## Differences from the iOS app

What can't be replicated cleanly, and what the Android app does instead:

- **No Sign in with Apple.** Android has no system support for it, and the web flow would
  need a backend change. Signing in is Google or an emailed link. Someone who made their
  account with Apple on an iPhone can use an email link to the same address (if it's an
  Apple relay address, the link still arrives, through Apple). Deleting such an account
  from Android can't revoke the app's Apple tokens (Apple wants that done; on iOS it is).
- **Sign in with Google** is the system's account chooser (Credential Manager), not a
  browser page, and needs an Android OAuth client and the web client id (above).
- **The device secret goes when the app is uninstalled.** On iOS it's in the Keychain,
  which outlives the app; on Android it's encrypted with a Keystore key in the app's own
  storage (never backed up, like iOS's "this device only"), and uninstalling erases it.
  After a reinstall, what this phone shared without an account can no longer be deleted
  from the app (nor linked to an account). Google's Block Store could keep it across
  reinstalls; not done, as it can sync the secret off the phone.
- **Recording in the background needs a notification.** Android only lets an app use the
  microphone and the sensors in the background from a foreground service, which must show a
  notification ("Recording a ride", with a timer and a Stop button) for as long as it
  records. The app also holds a wake lock so the sensors keep delivering with the screen
  off. Some phones' battery savers kill apps regardless; such a recording ends as one "not
  stopped properly".
- **Swiping the app away doesn't stop the recording** (on iOS it stops and saves it): the
  notification shows it's still going and stops it. A recording stopped from the
  notification asks about uploading the next time the app is opened. So there's no
  counterpart of the iOS app's `finishNow` (smoothing the ride in place as the app is
  terminated): a recording Android kills ends "not stopped properly", without what the model
  saves at the end (its trajectory and sufficient statistics), as an iPhone's does when the
  app is killed.
- **No permission question for the barometer.** Recordings only get the barometer with
  Settings' Record Barometer on (Advanced; off at first, and not there on a phone without
  one), as on iOS. iOS also needs Motion & Fitness access for it, which turning that on asks
  for, and warns under the switch when it's refused; Android sensors need no permission, so
  there's nothing to ask or warn about. The banner's "Open Settings" opens the app's page in the system
  settings. Android can't tell "not asked yet" from "refused" without asking, so the banner
  shows once the microphone has been asked for and refused. Android 13+ also asks to show
  notifications (the recording one).
- **The microphone.** iOS's `.measurement` mode turns off gain control and voice
  processing. Android's equivalent is the `UNPROCESSED` source, which not every phone has;
  without it the app uses `VOICE_RECOGNITION`, which should have no gain control or noise
  suppression but isn't guaranteed to. `meta.json` says which (`audio.session_mode`).
  Phones differ in their microphones and filtering anyway: the model, fitted on one
  iPhone, may not hear the motor tone or the chimes the same way.
- **Calls and other apps taking the microphone.** iOS stops the recording's audio and
  starts a new segment afterwards. Android keeps recording and hands the app silence
  instead; the silence is kept (time stays continuous) and listed in `meta.json`
  (`audio.silenced`). A new segment starts only if capture itself fails (an error from the
  microphone or the encoder): the segment is closed, the error shown on the Measure
  screen, and capture started again, as on iOS.
- **The phone's gyroscope may be quieter than an iPhone's.** The model tells a resting
  phone by the gyroscope's level, fitted on an iPhone whose raw gyroscope carries a bias of
  about 0.008 rad/s. The app records Android's *uncalibrated* gyroscope (bias in, the
  nearest to iOS's raw one) where the phone has one, but a quieter gyroscope can still read
  as "held" while lying still, and then the along-track acceleration and the resting phone's
  wheel lines aren't used. Only a recording from an Android phone will tell, and fitting on
  it is the fix (the author expects to retrain per phone anyway).
- **Sample rates.** The accelerometer and the raw gyroscope are asked for at 400 Hz
  (with the `HIGH_SAMPLING_RATE_SENSORS` permission that Android 12+ wants above 200 Hz; it's
  granted at install). A sensor only runs at a few rates of its own, which Android doesn't
  list, and the phone's driver picks one near the rate asked for (by its contract 0.9 to 2.2
  times it): typically 400, 416 or 500 Hz, by the make of the chip. Every sample is recorded as
  it comes, not resampled (`meta.json`: `motion.accel_samples` against the duration). The rest is asked for at 100 Hz, which Android treats
  as a hint; everything delivered is recorded. The model still reads 100 Hz: the features
  bring a stream of 150 Hz or more down to it through a low-pass (`core/…/inference/Resampler`),
  so that vibration above 50 Hz isn't folded into the wheel lines and vibration levels, and
  interpolate a slower one as iOS does. Replay does the same with the recorded samples, and so
  does the Python pipeline (`features/frames.py`, `uniform_imu`). Each 100 Hz of both sensors
  is about 12 MB an hour, so at 400 Hz a recording is some 120 MB an hour, and reaches the
  300 MB an upload may be at about two and a half hours.
- **Device motion is assembled, not fused by the OS in one sample.** iOS's
  `CMDeviceMotion` gives attitude, bias-free rotation, gravity, user acceleration and the
  calibrated field together. Android has a sensor for each; each row of
  `device_motion.csv.gz` is a rotation-vector sample with the latest of the others beside
  it, converted to iOS's frame and signs (below).
- **Uploads** run in WorkManager instead of a background URL session. They also finish
  with the app closed, wait for a network, and retry; an upload over today's limit is
  retried at the time the server gives, without waiting for the app to be opened. Force-
  stopping the app (in Settings) cancels them until it's next opened.
- **Recordings on a computer.** iOS shows them in the Files app and in Finder. On Android
  11+ they're in `Android/data/io.github.marcia_pedals.trainfusion/files/recordings/`, which
  a computer sees over USB but other apps on the phone can't; on Android 10, where other
  apps could have read that folder, they're in the app's internal storage instead.
- **Nothing is backed up.** iOS includes the app's Documents (the recordings) in iCloud
  backups; the Android app opts out of backups and device transfer entirely, so recordings
  stay on the phone unless uploaded.
- **The clock.** iOS stamps samples with `mach_absolute_time`, which stops while the phone
  sleeps; Android's uptime is `elapsedRealtimeNanos`, which doesn't. Within a recording
  this changes nothing (the phone is kept awake), and `clock.csv` ties either to true time
  the same way. NTP still asks `time.apple.com`, so both apps' recordings say the same.
- **Configuration.** Uploads need only the API's host; signing in also needs the Android
  API key (on iOS one setting covers both). So recordings can be shared before sign-in is
  set up.
- **The live model needs a rotation-vector sensor.** It reads the fused device motion
  (attitude, bias-free rotation rate, gravity, the magnetometer's accuracy) as on iOS, where
  every phone has it. A phone with neither Android's rotation vector nor its game rotation
  vector records no `device_motion` rows; the model is then told so and runs as it does on
  a recording without device motion (the gyro's bias taken from the seconds the phone lies
  still, and no compass heading), rather than waiting for samples that never come.
- **The magnetometer's accuracy is Android's, not iOS's.** The compass heading is only used
  while `mag_accuracy` is high enough. On Android that number is the field sensor's
  unreliable/low/medium/high status, which isn't the same measure as iOS's calibration
  accuracy, so the heading may be trusted more or less often than on an iPhone.
- **No audio skew in replay.** iOS's replay corrects for `AVAudioFile` dropping the AAC
  priming (2112 frames) regardless of the edit list. Android's decoders (and ffmpeg, in
  the replay tool) honour the edit list as the pipeline does, so a recording's audio
  starts at frame 0 on either app's recordings and there is nothing to correct.
- **Smaller things:** the testing launch arguments are intent extras
  (`adb shell am start … --es autoreplay <id> --es replayspeed max --ez dump true`, with
  `--ez causal true` or `--ez exact true` as iOS's `-causal` / `-exact`, `--ez sensors
  true`, `--ez belief true` or `--ez label true` for the Measure screen's tab, as `-sensors` /
  `-belief` / `-label`, `--es ride <car>,<position>,<end>`, `--es trip <trip>` and `--ez
  edittrip true` as `-ride`, `-trip` and `-edittrip`, and `--ez ridesettings true` as
  `-ridesettings`); a
  privacy manifest has no Android equivalent (Play's Data safety form is filled in on the
  console); `app_version` is `0.1-android (<version code>)`, so shared data says which app,
  and which build, made it; crashes are written to a file for testers
  ([When it crashes](#when-it-crashes)), where the iOS app relies on Apple's crash logs.

## A recording made on Android

The same files and columns as [docs/recorder.md](../docs/recorder.md), converted as they're
written so the Python pipeline reads them unchanged:

- **Acceleration** (`accel`, and `gravity` / `user_accel` in `device_motion`): Android gives
  m/s² with a phone lying face up reading z = +9.81; iOS gives g with z = −1. Written as
  −a / 9.80665.
- **Gyroscope and magnetometer** (`gyro`, `mag`): Android's uncalibrated sensors (bias in),
  as iOS's raw ones; the calibrated ones go into `device_motion` (`rot_*`, `mag_*`).
  `mag_accuracy` maps Android's unreliable/low/medium/high to −1/0/1/2.
- **Barometer**: hPa to kPa; `relative_altitude_m` is the standard atmosphere's, relative to
  the first reading (Android has no such reading of its own). About 1 Hz.
- **Attitude** (`device_motion` `q*`): Android's rotation vector (phone → east, north, up),
  rotated into iOS's `xMagneticNorthZVertical` (x magnetic north, y west, z up); phone →
  world, which the pipeline's "which sense sends gravity down" check accepts either way.
  `heading_deg` is the azimuth of the phone's y axis. Without a magnetometer, the game
  rotation vector and `xArbitraryZVertical`, as iOS.
- **Audio**: AAC-LC in .m4a, 48 kHz mono, 96 kbit/s, written by `core`'s `M4aWriter`
  (Android's MediaMuxer can't record the encoder's priming). Its edit list skips the
  encoder's priming, measured once per phone by putting a noise burst through the encoder
  and decoder, so a decoder that honours it (ffmpeg) yields frame 0 first, as with iOS's
  2112. `audio.segments[].encoder_delay_frames` and `encoder` record it. `audio_timing`'s
  times come from AudioRecord's own timestamps (BOOTTIME, when the frame was captured, so
  `input_latency_s` is 0); `audio.timestamps` counts any buffers whose time had to be taken
  from when they arrived instead.
- **meta.json** has `platform: "android"`, `device_model`, `device_manufacturer`, `device`,
  `android_version` and `android_sdk` instead of `ios_version`; `motion.sensors` (which
  Android sensor each file came from: type, name, vendor, resolution, range, minimum delay)
  and `motion.timestamp_clocks` (each sensor's timestamp clock, should be `boottime`).
  Everything else as on iOS.

## Tests

```sh
./gradlew :core:test :app:testDebugUnitTest
```

- `core`: the features and engine on made-up sensor data; the sample ride through the
  engine (every stop heard, every station named, every stop's wheels and doors found at 10 Hz); the recording format (gzip files cut
  short, rides from meta.json and NTP, recording ids, sizes, trip and car numbers, the
  API's numbers with two decimals); looking a
  trip up by its name in the timetable the app is built with; the .m4a writer checked with
  ffmpeg (frame 0 first; skipped without ffmpeg).
- **The backend client against the real backend code**: the backend's dev server
  (`backend/cmd/dev`, `just api-dev`), with its in-memory fakes and a local bucket that takes
  the signed PUTs as GCS does (exact size, create-only): sharing (every field of a
  measurement, which the server checks, and back), a ride's sufficient statistics, an upload
  cut off half way and resumed, sign-in registration, linking, deletion requests (all, one
  ride's, one recording's), sharing again after one, account deletion (and the deleted
  account's tokens refused).

  ```sh
  just api-dev --port 8765 &
  TRAIN_FUSION_TEST_BACKEND=http://127.0.0.1:8765 ./gradlew :core:test
  ```
- `app` (Robolectric, on the JVM):
  - a whole recording, start to stop, through the real `Recorder`, `AudioCapture`,
    `MotionCapture` and `ClockLog`, with Robolectric's stand-ins for the microphone and the
    AAC encoder: the files are there, `meta.json` is complete, the ride and the upload
    question follow (`RecorderTest`; on version code 1's code it fails where that build
    crashed, `meta.json` asking the encoder for its name);
  - the end of a ride (`FinishRideTest`, as the iOS app's simulator harness): part of the
    sample ride through the engine, then the Recorder's own end-of-ride steps: meta.json's
    `inferred` (the model's hash, the trajectory), the `.psf1.gz` record by record, the ride
    made from them and what sharing it sends, its statistics pending upload when it ends
    with sharing on, and gone when it's deleted;
  - the Measure screen's tabs (and a trip override) and idle screen, the car, trip and stop sheets,
    the consent questions, History (with rides only shared, and a ride's screen, both tabs) and
    Settings (on a phone with a barometer, and Delete Shared Data) rendered from made-up
    beliefs and rides into
    `app/build/screenshots/`, to look at.

  The first run downloads Robolectric's Android jars (about 200 MB) from Maven Central.
  Where that's blocked, download `android-all-instrumented` by hand and point
  `ROBOLECTRIC_DEPENDENCY_DIR` at the folder it's in.

### Checking the model's port

- `tools/check-port-synthetic`: a made-up ride (several stops, a hold at a signal, a gap in
  the audio, the phone lying still, at a time the timetable has trains) through the Kotlin
  model as it is, with `-causal` and with `-exact`, against phone-sensor-fusion run the same
  way, with `app.compare`'s tolerances: features, the filter, the acceleration's tracker,
  stops, the station layer and its stop patterns. Needs no recordings. Its "current speed"
  and "current P(moving)" lines (the belief shown, before the wheel lines of the latest
  seconds are in) can read DIFFERENT: replay feeds each second's audio and IMU together, so
  both apps have their latest 2 seconds unsettled where the pipeline's `v_now` assumes 3
  (`WHEEL_LAG`). On the made-up ride so can the leg distances and P(station), a little: each
  stop reads the ride so far again from the belief as it is then. The iOS app's replay is the
  same. With `infer.WHEEL_LAG = 2` they agree to rounding on the app's own features, but for
  the leg distances (and P(station) at the last stop): both apps keep the ride's history as
  float32, where the least likely states underflow to 0, and where the made-up ride's
  evidence conflicts the smoothing needs them. The longest leg is some 290 m off by it.
  Recordings made on Android read the same way, in either app's replay: the low-pass over fast
  samples waits 0.08 s for the samples after each point, and replay feeds whole seconds, so a
  second is only complete with the next one fed. iPhone recordings settle 3 seconds behind.
- On real recordings, on a laptop (the Android `bin/ios-replay-cli`):
  `./gradlew :core:replay --args="[-causal | -exact] <recording dir | sample> <out>"` writes
  the same dump as the app's replay (`<out>/<id>.jsonl`, `.tone.f32`, `.accel.f32`), then
  `python -m app.compare [--causal | --exact] <out>/*.jsonl` (in `phone-sensor-fusion/`,
  after `python -m app.export`) compares features, speeds, legs and stations as for the
  iOS app.
  With `-stats` it also writes what the app saves when a recording is stopped and shares
  with its measurements, the Layer 1 sufficient statistics (`<out>/<id>.psf1.gz`) and the
  smoothed trajectory (`<out>/<id>.measurement.json`), for
  `python -m app.stats <out>/<id>.psf1.gz --trajectory <out>/<id>.measurement.json`, which
  reads the file, reruns the filter and smoother from it alone and compares its speed with the
  trajectory (on the made-up ride, to 0.005 m/s: the trajectory's rounding).
- On a phone: `tools/replay-on-device [--causal | --exact] [<recording id> ...]` (the
  Android `bin/ios-sim-replay`).

## When it crashes

The app writes each crash's stack trace, with the app version, the phone and its Android
version, to `crashes/<time>.txt`: on a computer over USB,
`Android/data/io.github.marcia_pedals.trainfusion/files/crashes/`. Then Android's usual "app has
stopped". (`adb logcat` has the same, if the phone is plugged in.)

A report from a release build has shortened names. That build's mapping restores them (the
report's version code says which; if several builds had it, the map id in the report's
`r8-map-id-…`, where there is one, tells them apart):

```sh
gunzip -c ~/data/train-fusion/android-mappings/<version code>-<map id>.txt.gz > mapping.txt
$ANDROID_HOME/cmdline-tools/latest/bin/retrace mapping.txt crash.txt
```

A report can name a recording (its id is in file paths), so keep reports out of git, as
recordings are ([AGENTS.md](../AGENTS.md)).

## First things to check on a phone

What only a phone can tell (`crashes/` should stay empty throughout):

1. A recording starts, keeps going with the screen off and the app in the background, and
   stops from the app and from the notification, leaving every file (`gzip -t`, the m4a
   plays, `meta.json` complete). (Version code 1 crashed at the stop; check version 2 doesn't.)
2. The sensors: `motion.timestamp_clocks` all `boottime`; sample counts / duration near
   100 Hz (or what the phone delivers); `accel` z ≈ −1 lying face up; `device_motion`'s
   heading against a compass app.
3. The audio: `audio.session_mode`; `encoder_delay_frames` measured (not null);
   `audio.timestamps.arrival` 0; and against the IMU, e.g. tapping the phone shows in both
   at the same time.
4. The model while riding (status card, the Trip tab's stops with their departure, delay
   and dwell, and the trip; the Sensors tab's dial following the phone as it turns, its
   level bars and spectra; the Belief tab's charts), and replay of that recording.
   Entering the car (and changing it from the Labels tab), and overriding the trip from the
   trip sheet: the stops then take the override's schedule; after the ride, History's ride
   screen shows the same stops (only those found), with the override. Stopping a long
   recording: the header says "Saving…" while the ride is smoothed (how long, on that
   phone?), then `meta.json`'s `inferred` has `model_hash` and the `trajectory`, and
   the ride's sufficient statistics are in the app's internal storage until it's shared
   (`adb shell run-as io.github.marcia_pedals.trainfusion ls files/posteriors`, on a debug build).
5. Uploads: with a recording, in the background, with the network off and on again. Sharing
   a ride's measurements also uploads its sufficient statistics (`posteriors/` empties); with
   the network off, they're tried again at the next launch.
6. Sign-in, once the backend is set up for Android (Google, email link), linking, deleting
   the account.
