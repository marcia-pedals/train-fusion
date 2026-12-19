# Viewer

A local web app over what the pipeline writes. Five pages; all but the ride page are linked
from a panel down the left edge (`src/components/Nav.tsx`), which also holds, above the
links, the run and baseline pickers, and keeps the run and baseline from page to page (the
leg errors and dynamics pages have no use for a baseline: they show the baseline picker
greyed out, and keep it):

- **Rides** and **Legs** (`#/rides?run=&vs=`, `#/legs?run=&vs=`; the older `#/results` is
  Rides): the evaluation's two tables (`../model/evaluate.py`, `../model/schemas.py`), one
  ride or one leg per row, to search and sort; going between the two keeps the settings; "Columns" picks
  which columns show (remembered per table). A row links to the ride page, for the whole
  ride or zoomed to the leg. Every pipeline run is
  kept (`../pipeline.py`); the page shows the newest unless the run picker (top left) picks another. Pick a baseline in the picker under it (the run itself too: everything then shows "=") and each
  metric also shows its value there, green where this run is better, red where worse, grey
  where the change is too small to count (`diff` in `src/results/columns.ts` says how much
  is enough), "=" where it is the same; "Changed only" keeps the rows with a real change,
  and "Sort by change" sorts the metric columns by how much they moved.
- **Ride** (`#/ride/<id>?run=&t0=&t1=&t=&off=`): one ride in detail, as one run's inference saw
  it (`../model/ride_view.py` writes it; by default the newest run's), on one time axis: the audio and accelerometer spectrograms with the labelled door
  chimes as lines (green opening, red closing; solid where the chime starts, dashed where
  it ends); what the features say about speed: the motor tone's and the wheel lines'
  log-likelihood over speed, the very term the HMM gets (red: favoured, blue: against; the
  labelled speed on top, switchable), the door tones (the fraction of each second the
  door-open and door-close chimes are heard, with lines where the model cuts them into
  categories), and the rumble and two vibration levels against the
  curve the model expects them on (grey: at the labelled speed ± sd; dashed: at the model's
  speed; the measured line faint where the model doesn't use it); the filtered and smoothed beliefs over speed (m/s) and the most likely path's speed; mode
  (labelled, filtered, smoothed, and the most likely path); regime (braking, coasting, part or full traction: filtered,
  smoothed, and the most likely path's); the stops (`stations.stops`), an x at each with the
  distance between each two written between them: the labelled ones (the same rule applied
  to the labelled modes and chimes) with the map distance, and the ones the localiser is
  given with the distance it is given, the live one's (from the
  filtered modes) and the hindsight one's (from the smoothed modes); and the live
  localiser's probability for the truth and for its most probable wrong guess (red); under it, that best guess (station code, SB or NB) through the
  ride, yellow where it is wrong and red where it is confidently wrong. Each track can be switched off in the toolbar, one by one, by
  group (click its name), alone (⌥-click), or by preset; which are off is remembered and
  kept in the address (`off`). The toolbar, with the whole-ride strip and the time axis
  with the stations, stays at the top as the tracks scroll. The left column gives each track's value at the mouse, or at
  the cursor. Zoom: pinch, ⌘/ctrl + scroll, + and −; pan: drag, scroll sideways, or the
  whole-ride strip; click to put the cursor, space to play the audio from it
  (1–8×, from the left edge if there is no cursor), ← → to move it, "Clear cursor" to
  remove it, 0 for the whole ride. The speed beliefs' values are the mean and the central 95% interval.
  "Hide identifying info" (remembered) leaves nothing on the page about the ride beyond the
  section in view: no date or first and last stations, no whole-ride strip, and times
  counted from the view's left edge (so the view reads 0:00–its length). The address still has the recording id. The address keeps the view and cursor.

- **Leg errors** (`#/leg-errors?run=`): how the legs' distance errors are spread. A
  histogram of each leg's error, from the smoothed or the filtered speeds, relative or in
  metres; its bins (as many as chosen) cover a chosen percentile range, one bin centred on 0,
  with one grey bin each side for the legs outside it. Over it, the fit of a Gaussian core
  and Laplace outliers, both centred on 0 (`src/legerrors/fit.ts`), with its parameters;
  pointing at a bin shows its middle, its legs and the fit's expected legs. Under it, a
  table of the legs by station pair, each direction apart or both together: their count and
  median errors.
- **Train dynamics** (`#/dynamics?run=`): the dynamics the run
  learned (`../model/dynamics_view.py`), fitted on every labelled ride. Acceleration against
  speed, with every labelled second as a dot in its regime's colour and each regime's learned
  mean and middle 50% over them; under it, each regime's smoothed kernel-weighted acceleration
  histogram at the speed under the cursor (empty when no speed is hovered); how likely each regime is to switch to each other, per second, on a
  log scale; and how wide a kernel each speed's tables were smoothed with. Pointing at any
  plot puts a cursor at that speed on all of them. Runs from before the current dynamics have none to show.

React + TypeScript, built and served by Vite. Local only: what it shows names recordings,
so it is never built for or deployed anywhere.

```sh
python -m pipeline                  # from phone-sensor-fusion/: a run, in data/phone-sensor-fusion/eval/runs/<run>/
python -m model.schemas             # src/generated/tables.ts: the tables' types and column descriptions
cd viewer && npm install && npm run dev     # http://127.0.0.1:3040
npm run check                       # type-check
```

(`just psf-view` from the repo root does the last two, serving on the machine's tailnet
address, so your other devices can reach it, or on 127.0.0.1 without Tailscale;
`just psf-view 127.0.0.1` keeps it local.) Open pages reload when a run finishes.

## How it is put together

- `vite.config.ts`: the dev server, which also serves `data/phone-sensor-fusion/` under
  `/data/`, the list of finished runs as `/runs.json`, and a recording's audio file under `/audio/` (nothing else of the raw
  recording), both with HTTP range requests, which seeking needs, and ETags (a page opened
  again gets 304s), and the JSON and binary files gzipped. The ride page opens without
  the two spectrograms, which over the tailnet take seconds, and draws each when it arrives.
- `src/App.tsx`: the pages, chosen by the address (`src/lib/hash.ts`).
- `src/ride/`: the ride page: `RidePage.tsx` (state, interaction, the list of tracks),
  `draw.ts` (canvas drawing: spectrogram tiles, lines, bands, stacked probabilities),
  `timeline.ts` (time axis and colours), `Canvas.tsx`.
- `src/lib/`: loading (`data.ts`: Parquet via hyparquet, JSON), number formats, station
  codes (`stations.ts`) and how a ride is named on screen (`rides.ts`: its date and first and
  last stations, from the recording id and the labelled legs).
- `src/components/Tooltip.tsx`: the app's tooltip; give any element a `data-tip` (not a
  `title`).
- `src/components/Segmented.tsx`: a row of buttons to choose one option from.
- `src/legerrors/`: the leg errors page (`LegErrorsPage.tsx`, SVG) and the distribution
  fitted over its histogram (`fit.ts`).
- `src/dynamics/DynamicsPage.tsx`: the dynamics page (SVG).
- `src/results/`: the page, its table (TanStack Table: sorting), the column list
  (`columns.ts`: header, format, and when a value shows amber or red) and the menu that
  hides columns (`ColumnPicker.tsx`).
- `src/generated/`: written by `python -m model.schemas`, not checked in.
