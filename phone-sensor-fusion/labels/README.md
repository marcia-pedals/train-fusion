# Labels

Ground truth for the four recordings: for fitting the features and the model, and for
scoring them. The labels themselves are **not checked in**: they live in the shared data directory
outside the repo, `~/data/train-fusion/recordings/labels/<recording>/` (`common/paths.py`:
`LABELS`), one copy for every worktree,
because which train someone took when is private. They are made by hand and can't be
rebuilt, so `just sync-recordings` after labelling: it backs them up to the recordings bucket
(`labels/`), and brings them back on another checkout. Times are seconds since the start
of the recording.

| file | what | how it was made | good to |
|---|---|---|---|
| `journey.toml` | direction, the stations called at, and the evidence | announcements in the whisper transcript + the number of door chimes + leg durations against the map | certain |
| `stops.csv` | one row per station the train **stops** at, in order: `t_open`..`t_open_end` and `t_close`..`t_close_end` (the two door chimes), `t_arrive` (wheels stop), `t_depart` (wheels start), plus optional `t_arrive_manual` and `t_depart_manual` (manual app wheel taps from `meta.json`). A stop where this car's doors stayed shut has only the wheel times (see below) | chimes: `propose.py`, timed with `chime_times.py`, each checked on a spectrogram (`exploration/zoom.py`). Wheels & manual taps: `stop_times_accel.py`, checked on `stop_sheets.py` | chimes ±0.1 s; wheels ±0.25 s |
| `holds.csv` (optional) | verified non-station stops (e.g. signal holds) where the train stands between stations with doors closed: `t_start`, `t_end`, `leg`, `evidence` | proposed by `propose_holds.py` (calibrated mag rate, vibration, rumble; calm edges refined in local gyro frame), checked by eye/ear | ±0.5 s (calm edges ±0.25 s) |
| `presence.csv` | intervals of where the rider is: `train`, `platform`, `elsewhere` (both off the train), `unknown` (boards / alights somewhere inside the interval), each with its evidence | `presence_sheets.py`: steps in the accelerometer, the door chimes, and the change of ambience | boarding and alighting to within the `unknown` interval (4–15 s) |
| `phone.csv` | intervals of `resting` (lying on a surface), `held` (in a hand, fairly still), `handled` (being moved about) | drafted by `propose_phone.py`, read against the gyro energy and the low-passed accelerometer in the overview plots, then checked with `check_phone.py` | ±2 s; `held` / `handled` is a judgement |
| `tone_trace.csv` | the motor tone's frequency through every leg, 4 per second | `trace_tone.py`, overlays checked by eye | see below |
| `speed.csv` | speed, 1 per second, with its source and whether it is trustworthy | `build_speed.py` from the files above and the map, then `review_speed.py` against the smoothed model | see below |
| `modes.csv` (optional) | the train's mode (`labels/frames.py`: `MODE_KEYS`, or `unknown`) over intervals that `stops.csv` can't describe, e.g. doors reopening during a long hold; overrides what `stops.csv` implies | by hand, from the chimes on a zoom | as the chimes |

`load.py` reads the files; `frames.py` turns them into per-second arrays (speed, mode,
on the train or not, phone state), which is what `features/` and `model/` train and score against.

## What is and isn't labelled

- **Every stop is a row in `stops.csv`, whether or not this car's doors opened.** At some
  short platforms only a few cars open their doors (an announcement says which); in
  the others nothing chimes, but the train still stands there and the stop is still a stop.
  Such a row has `t_arrive` and `t_depart` and blank chime columns. Leaving it out turns two
  legs into one that fits no pair of stations and labels the standstill as moving. Get the
  wheel times from `stop_times_accel.py` with stand-in open / close times inside the stand
  (e.g. a few seconds after the brakes release, and a few seconds before the pull-away),
  and check them on `stop_sheets.py` with the same stand-ins. With the phone in a hand,
  read them off the sheets (tone stopping and starting, the announcement during the stand)
  and say so in `evidence`. `frames.py` labels the whole stand `pre` (standing, doors not
  open), and the model's per-leg door metrics skip such stops (there is no opening to find).

- **Wheel-stop and wheel-start times (`t_arrive`, `t_depart`)** come from
  `stop_times_accel.py` in a **local gyro-stabilised frame** around each stop (integrating
  `device_motion["rot"]` when present, else quiet-median bias-corrected raw gyro), so they
  work on both resting and calmly held phones — not only resting stretches. Braking holds
  negative longitudinal acceleration until the wheels stop, then releases to zero; traction
  holds positive acceleration from wheel-start. Both require a sustained 1.5 s run past
  `0.08 m/s²`, and any edge whose local ±2 s gyro RMS exceeds `0.35 rad/s` (walking or
  actively handling the phone, e.g. at boarding or alighting) is rejected and left blank
  rather than guessed from a model. Check them on `stop_sheets.py`.

- **Manual app wheel taps (`t_arrive_manual`, `t_depart_manual`)** come from the recorder
  app's "Wheel start/stop" button (`meta.json`: `wheel_start_stop_uptime_s`).
  `stop_times_accel.py` matches them to stops and prints them alongside the accelerometer
  times (and writes them to separate `t_arrive_manual` / `t_depart_manual` columns with
  `--write`); `stop_sheets.py` marks them with orange dotted lines. They are kept separate
  from `t_arrive` and `t_depart` — never merged over them — because manual departure taps
  carry a consistent ~0.55 s human reaction lag and because keeping them separate preserves
  a sensor-independent evaluation set for wheel-stop/start detectors. Review any unmatched
  or clearly accidental taps before keeping them.

- **Non-station holds (`holds.csv`)** record mid-leg dead stops where the train stands with
  doors closed (e.g. signal holds). Run `propose_holds.py` to scan between station stops
  using calibrated world-frame magnetometer rate (rotation-invariant even in a hand),
  15–45 Hz and 2–10 Hz vibration, and 20–70 Hz audio rumble; calm hold boundaries are
  refined with the same local gyro-frame braking/traction detector. Verify each candidate
  by eye/ear (distinguishing true dead stops from slow crawls) before writing `holds.csv`
  with `t_start,t_end,leg,evidence`. `frames.py` labels holds as `pre` (standing, doors
  closed) and `build_speed.py` labels them `v = 0` (`source = "hold"`).
- **Which stations**: from announcements on every ride ("next stop" after each departure
  names every station on most rides; a ride with a conversation next to the phone may
  have only a few). Leg durations matching other rides and the accelerometer's own leg
  distances matching the map agree with them (`journey.toml`).
- **Speed where the motor tone is barely audible**: on a ride like that the tone trace
  fails (implied tone constants of 26–36 Hz per m/s). Legs with the phone resting get
  accelerometer speed; the others (phone in a hand for part of the leg) get no speed label:
  `build_speed.py` rejects a traced leg whose implied constant is more than 4 % off 26.4 or
  whose ridge is visible less than 20 % of the time.
- **On / off the train** (`presence.csv`) is labelled for the rider, separately from the
  train's own mode: a door chime heard from the platform is still a door chime. Every
  recording starts before boarding and ends after stepping off; some include time before
  reaching the platform and on it (`elsewhere`, `platform`).
  Stepping through the door isn't directly visible; what brackets it is the door chime
  before, continuous steps, and the ambience changing (platform tones fading or appearing,
  the level dropping), so each
  boarding and alighting is an `unknown` interval rather than an instant. Nothing in the
  model uses this label yet (it has no off-train state); `labels/frames.py` exposes it as
  `on_train` per second, and drops speed and mode labels (other than door chimes) for
  off-train seconds. Platform sounds fool the chime *proposer* (sweeping harmonics of a
  train pulling in, steady tones near 3.5 and 5.3 kHz): check every proposed chime that
  falls outside the ride.

## Speed labels

Each second gets the best source available (`speed.csv`, column `source`):

| source | where | how |
|---|---|---|
| `dwell` | at a platform | 0, from wheel-stop (else the opening chime) to wheel-start (else the end of the closing chime) |
| `hold` | non-station hold (`holds.csv`) | 0, from `t_start` to `t_end` |
| `accel` | legs through which the phone lay still | integral of the along-track acceleration between wheel-start and wheel-stop (split at any mid-leg holds in `holds.csv`, drift-zeroed per moving sub-leg) |
| `tone` | the other legs | the traced motor tone ÷ a constant |
| `smooth` | non-`accel` legs (or broken `accel` legs) repaired with `review_speed.py` | the existing model's smoothed speed belief, scaled to the leg's map distance |

On `accel`, `tone` and `smooth` legs **one constant per leg is chosen so that the leg's integral
equals the map distance between its stations.** So the labels' scale is the map's; a model
is never tested on a recording whose labels it was fitted to.

**Model-assisted review (`review_speed.py`)**: after `build_speed.py`, run
`python -m labels.review_speed <id>` on every new recording. It runs the existing fitted model
(`params/all.json`) through the ride, compares its smoothed speed belief against `speed.csv`
leg by leg, and draws `data/phone-sensor-fusion/labels/<id>.speed_review.png` for any leg
that isn't already clean:

- `OK`: good `accel` legs stay untouched as independent ground truth.
- `FILL`: non-`accel` legs with unconfident low-speed or speech-covered stretches where the
  smoothed speed matches the map distance within 3 % (`--max-err`) and has tight posterior
  uncertainty (`v_sd` 90th percentile ≤ 1 m/s).
- `FIX`: legs where confident labels clearly disagree with a map-accurate smoothed speed
  (e.g. a tone trace that jumped onto interference, or an `accel` leg whose zero drifted
  across a bump or mid-leg hold).
- `WARN` / `CHECK`: minor `accel` disagreements or legs where the smoothed model itself
  missed the map distance by > 3 % (or had `v_sd` p90 > 1 m/s) — never auto-applied.
  **Always investigate every `WARN` and `CHECK` leg** in the review plot (and against
  `holds.csv`, calibrated motor tone, or a paired recording if one exists) and decide
  what to do with each one:
  - keep `accel` when `v_smooth` flattened a real cruise/dip or overshot, or replace it
    with `--write --legs ...` when `accel` drifted (e.g. across a mid-leg hold or bump)
    and motor tone confirms `v_smooth`;
  - accept a `CHECK` leg with `--write --legs ...` when `v_smooth` has a clean, realistic
    shape and only barely missed the 3 % / 1 m/s gate (or is confirmed by a paired ride),
    and leave it untouched when `v_smooth` is genuinely broken (false mid-leg stop,
    straight-line dropout, or runaway speed).

After inspecting the report and review plot, run `python -m labels.review_speed <id> --write`
to write the accepted `FILL`/`FIX` legs into `speed.csv` with `source = "smooth"` (leaving
`dwell`, `hold`, and `OK` `accel` rows untouched), and then apply any `WARN`/`CHECK` legs
you decided to accept with `python -m labels.review_speed <id> --write --legs <nums>`.

`trace_tone.py` follows the tone by dynamic programming: the path through the spectrogram
that collects the most line prominence (at the tone and at its 2.2× partial), is smooth in
its second difference like a train's speed, and is at 0 Hz when the wheels start (else when
the closing chime ends) and again when they stop (else when the next opening chime starts).
Below 250 Hz there is no evidence, and the path crosses that zone as a straight ramp.

Other tones in the car hold one frequency: a steady line near 490 Hz, and a pulsed series on
~378 Hz (755 Hz is the one that matters, near cruising speed). Where one is louder than the
motor's ridge, a path free to follow it dives onto it and runs along it. The tracer finds
them per ride (lit at one frequency, a few Hz wide, through a good share of the legs, which
the motor's ridge never is) and counts them as no evidence; the overlays mark them with
dashed green lines.


How good:

- Where both sources exist (`accel` legs), tone and accelerometer speeds differ by
  0.2–0.6 m/s rms wherever the tone is visible.
- `confident = 0` marks seconds where the label is a guess: on `tone` legs wherever the
  ridge isn't actually seen (below 250 Hz, or under speech), between half and two thirds
  of each leg on a ride. Mid-leg the trace is interpolating
  between visible stretches and is probably right; at the two ends of a leg (below 10 m/s)
  it is a straight line and can be several seconds off. Scoring and fitting use confident
  seconds only.
- A first leg on which the rider walks to a seat is the weakest: the tone can be visible
  as little as a quarter of the time.

## Adding a recording

**Resting or held**: a still hand and a seat look alike if you only look for the moments
the phone is moved (steps in the low-passed accelerometer). They differ in level: resting
is flat (a few degrees of tilt) and quiet (gyro jitter around 10^-2.1 rad/s), held is
tilted and wanders, with more jitter. One ride was first labelled resting throughout while
it was in a hand. `check_phone` flags labelled intervals whose jitter disagrees (tilt alone
doesn't count: a phone can rest propped up), so look and decide.

```sh
python -m exploration.overview                 # look at it
python -m exploration.transcribe <id>          # announcements -> journey.toml
python -m labels.propose <id>                  # where the chimes are
python -m labels.chime_times <id> "<opens>" "<closes>"   # their edges -> stops.csv, after checking each with exploration.zoom
python -m labels.stop_times_accel <id> [--write]        # local gyro-frame t_arrive/t_depart (resting & held) + manual taps
python -m labels.stop_sheets <id>                       # ... to check them (and compare with manual taps)
python -m labels.propose_holds <id>                     # candidate non-station holds -> verify and write holds.csv if any
python -m labels.presence_sheets <id>          # first / last 150 s -> presence.csv
python -m labels.propose_phone <id> > <labels>/<id>/phone.csv   # a draft: correct it from the overview
python -m labels.check_phone <id>              # resting / held that the sensors disagree with
python -m labels.trace_tone <id>               # tone_trace.csv; check data/phone-sensor-fusion/labels/*.trace_*.png
python -m labels.build_speed <id>              # speed.csv; prints tone-vs-accelerometer agreement
python -m labels.review_speed <id>             # compare speed.csv against smoothed model; inspect data/phone-sensor-fusion/labels/<id>.speed_review.png
python -m labels.review_speed <id> --write     # apply accepted FILL/FIX legs -> source=smooth
python -m labels.review_speed <id> --write --legs 1,3  # after investigating every WARN/CHECK leg, apply any you decide to accept
```

Do `review_speed` every time you add a new ride (after `build_speed`, before `just sync-recordings`)
so unconfident low-speed stretches and bad tone traces or drifted accel legs are fixed in `speed.csv`
right away. Never skip `WARN` or `CHECK` legs: inspect each one in the review plot and decide
explicitly whether to keep the existing label or apply `v_smooth` with `--legs`.

**Stations (`journey.toml`)**: the announcements are the evidence to use first. Grep the
transcript (`~/data/train-fusion/whisper/<id>.csv`; times in ms) for "next stop",
"approaching" and "making all stops" (train number and direction); whisper misspells some
names, but their order settles them. **Every station announced as the next stop is a stop
unless the train is heard or seen running through it**: list each in `stations` and give
each a row in `stops.csv`, then count. Fewer door chimes than stations is expected where
an announcement says only some cars open there; find that stand
in the accelerometer or the tone instead of dropping the station. A local "making all
stops" calls at every station on its way. Write down in `evidence` which announcements, at what times, fix
which stations. Only where none is heard, fall back on the leg durations against the map
and earlier rides, and on the accelerometer's leg distances; say so in `evidence`.

Before relying on a transcript, check that it isn't one line on repeat
(`cut -d, -f3- <id>.csv | sort | uniq -c | sort -rn | head`): a few dozen "Thank you."
for windows without speech is normal, hundreds of one sentence means whisper went wrong.
`transcribe.py` skips rides that already have a transcript: delete the csv to redo one.
