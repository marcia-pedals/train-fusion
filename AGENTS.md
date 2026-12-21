# Notes for agents

How the code is organised is in [README.md](README.md) and [docs/pipeline.md](docs/pipeline.md).
One rule that's easy to break without noticing:

## Only the source stages read the raw archive (GTFS pipeline)

This rule applies to the GTFS pipeline (`train_fusion/` and the explorer), not to
`phone-sensor-fusion/` (which is independent of `train_fusion/` and may read raw static
GTFS zips directly from `paths.SHARED / "gtfs"`).

In the GTFS pipeline, the raw archive (`gtfs/`: static GTFS zips; `rt/`: GTFS-RT snapshots
and fetch logs, both in the shared data directory, `paths.SHARED`) is read by exactly two
stages:

- `static` reads static GTFS zips;
- `decode` reads GTFS-RT snapshots and the fetcher's logs.

Every other GTFS pipeline stage, and the explorer's data loaders
(`train_fusion/explorer_data.py`), read only tables that earlier stages wrote to
`data/derived` (declared in each stage's `schemas.py`). Never open a zip, a `.pb` file or
a fetch log anywhere else in `train_fusion/` or the explorer.

If a later stage needs something from the source that no table has yet, add it to a source
stage's tables instead of going back to the source. For example:

- which static feed applies to a date is decided by `static` and written to `feed_versions`;
  `Static(day)` reads that, never the zips;
- South County trips are out of scope: `static` drops them from the schedule and writes their
  trip_ids to `excluded_trips`, and `decode` drops their RT entities. No later stage needs to
  know South County exists.

Listing which dates the archive has (`paths.archived_dates()`) is fine: that's choosing what to
build, not reading data.

## No tooltips unless asked

Never add tooltips (`data-tip`, `title`, hover popups) to any UI (the viewers, the explorer,
the app) unless explicitly asked for that tooltip. If a control needs explaining, its label or
the visible text next to it should do it.

## The phone app's inference is experimental and stands alone

`ios/TrainRecorder/Inference/` re-implements `phone-sensor-fusion`'s features and forward
filter in Swift. For now:

- **Don't try to share code between the app and the Python model.** The only link is
  `ios/TrainRecorder/model.json`, written by `python -m app.export` (in
  `phone-sensor-fusion/`). Changing the Python model means re-exporting and, if the
  computation changed, porting the change by hand; `python -m app.compare` checks the port.
- **Don't worry about backwards compatibility on the app side**: not of `model.json`, not
  of dumps, not of how things are loaded. Break and throw away freely.

Recordings (the files a recording consists of, `docs/recorder.md`) are different: those
are data we keep, and their format should only grow.

The Android app (`android/`) ports the same inference to Kotlin (`android/core/`) under the
same rules: it reads the same `model.json` and `gtfs.json` (copied from `ios/` at build
time), shares no code with the Python model, and is checked with `python -m app.compare` too
(`android/README.md`). Its recordings are in the same format.

## Caltrain car numbers in recording metadata

`meta.json`'s `ride.car_number` is always the exact car number: 3-digit numbers are end
cars (not trainset-only prefixes), and 4-digit numbers are intermediate cars.

## Private data stays out of git

The phone recordings are of one person's train rides. Which trains they took, when, and
between which stations is private, and so is anything said near the phone. None of it goes
into a file git sees: not code, not docs, not comments, not file names, not figures, not
commit messages.

Everything of that kind lives outside git, in one of two data directories:

- the shared one, `~/data/train-fusion` (`paths.SHARED`), one for every checkout and
  worktree:
  - recordings (`recordings/raw`) and whisper transcripts (`whisper/`);
  - labels (`recordings/labels`): made by hand, not rebuildable. Backed up both ways
    with the bucket's `labels/` by `just sync-recordings`: sync after labelling;
- the checkout's gitignored `data/`: anything named after a recording or drawn from one
  that this checkout's code computed: the leave-one-out parameters
  (`data/phone-sensor-fusion/params`), evaluation runs, plots, viewer exports, replay dumps.

What doesn't depend on the code (copies of a bucket, the transcripts) goes in the shared
directory, so that a new worktree doesn't sync or recompute it; anything the code computes
goes in the checkout's `data/`, so that worktrees on different code don't mix their outputs.

In files git sees:

- **No recording ids.** An id is the ride's start time. Scripts take ids as arguments or
  find them (`paths.recording_ids()`, the labels directory); they don't hard-code them.
- **No dates, times of day, trip or car numbers, origins or destinations of a ride**, and
  no named station in connection with a ride ("the leg into X"). Station names as facts
  about the line (the map, the model's station list, a made-up example) are fine.
- **Rides have no names.** Don't give them letters, numbers or nicknames, and keep no key
  file mapping names to recordings. In docs, comments and commit messages a ride is just
  "a ride" ("one ride", "the other", "a ride with the phone resting"), with nothing that
  tells which ride it was or how many there are.
- **No quotes from transcripts**, of announcements or of people.
- **No figures made from a recording.** Say which command draws it instead.
- **No crash reports from the Android app as they are** (`android/README.md`): their file
  paths can name a recording. Take the ids out first.
- Only `phone-sensor-fusion/params/all.json` is checked in: it is fitted on every ride
  and names none.

Before committing, look at what is being added for these (and for anything large):
`git diff --cached --stat`, and grep the diff for recording ids (`20\d{6}T\d{6}Z`), dates
and station names.

When talking to the user (chat, not files), name a ride by its date and end stations, e.g.
"the Mar 3 ride, San Francisco → Palo Alto" (made-up example), not by a letter or an id
alone. `just recordings` lists each labelled ride's date and end stations, and
`labels.load.describe(rid)` gives the same for one recording.

## One iOS simulator: iPhone 15

Use the **iPhone 15** simulator for anything in the iOS simulator (building and running the
app, screenshots, `bin/ios-sim-replay`, `bin/ios-sim-ride`), unless asked for another device.
Each simulator that's been booted keeps gigabytes of data, so booting a different one each
time fills the disk. The scripts default to it (`IOS_SIM_DEVICE` overrides that); with
`xcodebuild` or `simctl` directly, name it (`-destination 'platform=iOS Simulator,name=iPhone 15'`).
