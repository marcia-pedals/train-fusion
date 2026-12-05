"""The whole pipeline, end to end:

    features  ->  fit on the training recordings  ->  infer on the test recording  ->  evaluate

    python -m pipeline                 # cross-validation: leave one recording out, each in turn
    python -m pipeline --name NAME     # ... naming the run (default: when it started)
    python -m pipeline --ablate        # ... and with single measurements removed / alone
    python -m pipeline --final         # fit on everything, write params/all.json
    python -m pipeline --jobs N        # run N folds at once (default: one per core; 1: no workers)

The folds run in worker processes, each of which loads every labelled recording's features
and labels once (from the features cache, built beforehand), so memory grows with --jobs.
Each worker's numpy is held to one thread so the folds don't fight over the cores. The
output (printed lines, tables, files) is the same as a serial run's, in the same order.

Uses the recordings that have labels (labels/README.md) and leaves the rest out; assumes
the track model is built (maps/). Features, and the viewer's audio spectrogram, are
(re)computed when missing or with --features (features/frames.py build()).

Each cross-validation run is kept, to compare runs (the viewer's results page does), in its
own folder data/phone-sensor-fusion/eval/runs/<run>/:

  legs.parquet, rides.parquet   the evaluation (model/evaluate.py, model/schemas.py)
  rides/<id>/                   what the viewer's ride page shows (model/ride_view.py)
  dynamics.json                 what the viewer's dynamics page shows (model/dynamics_view.py)
  meta.json                     the run: its name, the arguments, the evaluation's thresholds,
                                when it was written. Written last: a folder without it is
                                unfinished.

The run's name is --name, else the time it started (with "-ablate" for --ablate). A run
with the name of an existing one replaces it. Runs are deleted by hand.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import re
import shutil
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl

from common import paths
from features import frames
from labels import load as label_load
from labels.frames import frame_labels
from model import dynamics_view, emissions, evaluate, fit, infer, ride_view, schemas


class _Enc(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super().default(o)


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, cls=_Enc, indent=1))


def load_features(ids, recompute=False):
    for rid in ids:
        frames.build(rid, recompute)
    return {rid: frames.load(rid) for rid in ids}


def save_result(rid, name, res):
    np.savez_compressed(paths.derived("model", f"{rid}.{name}.npz"), v=res.v, v_sd=res.v_sd, v_filt=res.v_filt,
                        mode_p=res.mode_p, path_mode=res.path_mode, path_v=res.path_v, phone=res.phone)


def start_run(name: str | None, ablate: bool) -> tuple[str, Path]:
    """The run's name and its emptied folder."""
    if name is None:
        name = datetime.now().strftime("%Y-%m-%d_%H%M%S") + ("-ablate" if ablate else "")
    if not re.fullmatch(r"[\w.+-]+", name):
        raise SystemExit(f"run name {name!r}: use letters, digits and . _ + - only")
    run = paths.RUNS / name
    if run.exists():
        print(f"replacing run {name}")
        shutil.rmtree(run)
    run.mkdir(parents=True)
    return name, run


def variants(ablate: bool) -> dict[str, tuple]:
    out = {"all measurements": emissions.ALL}
    if ablate:
        for m in emissions.ALL:
            if m != "chime":
                out[f"without {m}"] = tuple(x for x in emissions.ALL if x != m)
        for m in ("tone", "accel", "wheel", "rumble", "vib"):
            out[f"chime + {m} only"] = ("chime", m)
        out["chime only"] = ("chime",)
    return out


# Every labelled recording's features and labels, in the process running the folds: set by
# main() for a serial run, by _init_worker() in each worker.
_F: dict = {}
_L: dict = {}

# Environment variables that cap the threads of numpy's BLAS (and OpenMP code), set for the
# workers before they import numpy.
_ONE_THREAD = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")


def _init_worker(ids):
    global _F, _L
    _F = {rid: frames.load(rid) for rid in ids}
    _L = {rid: frame_labels(rid) for rid in ids}


def run_fold(test: str, ids: list[str], run: Path, ablate: bool) -> tuple[list, list, list[str]]:
    """Leave `test` out: fit on the others, infer and evaluate on it, write its files.
    Returns its leg rows, ride rows and the lines to print (printed by the caller, so that
    folds run at once don't interleave)."""
    F, L = _F, _L
    out = []
    leg_rows, ride_rows = [], []
    train = [i for i in ids if i != test]
    p = fit.fit([F[i] for i in train], [L[i] for i in train])
    save_json(paths.CV_PARAMS / f"without-{test}.json", p)
    stops = label_load.stops(test)
    out.append(f"\n## test {test} ({label_load.describe(test)})   (trained on {len(train)} others)")
    for name, use in variants(ablate).items():
        res = infer.infer(p, F[test], use)
        if name == "all measurements":
            save_result(test, "cv", res)
        key = {"ride": test, "variant": name}
        legs = evaluate.legs(res, L[test], stops, key)
        trace = {}
        r = evaluate.ride(res, F[test], L[test], stops, legs, key, trace)
        if name == "all measurements":
            ride_view.export(test, p, res, F[test], L[test], stops, trace, run)
        leg_rows += legs
        ride_rows.append(r)
        out.append(evaluate.summary_line(r))
    return leg_rows, ride_rows, out


def run_folds(ids: list[str], run: Path, ablate: bool, jobs: int):
    """Every fold's (leg rows, ride rows, lines), in the order of `ids`, as each is ready."""
    if jobs == 1:
        for test in ids:
            yield run_fold(test, ids, run, ablate)
        return
    # spawn, not fork, on every platform: fork isn't safe on macOS once numpy has loaded, and
    # spawned workers see the thread caps below because they import numpy afresh.
    saved = {k: os.environ.get(k) for k in _ONE_THREAD}
    os.environ.update({k: "1" for k in _ONE_THREAD})
    try:
        with ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=_init_worker, initargs=(ids,)) as ex:
            yield from ex.map(run_fold, ids, [ids] * len(ids), [run] * len(ids), [ablate] * len(ids))
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def main():
    global _F, _L
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", action="store_true", help="recompute the features (and the audio spectrogram)")
    ap.add_argument("--ablate", action="store_true")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--name", help="name the run (default: when it started)")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1,
                    help="folds run at once (default: one per core); 1 runs them here, without workers")
    args = ap.parse_args()
    if args.jobs < 1:
        raise SystemExit("--jobs: at least 1")
    ids = paths.labelled_ids()
    if waiting := sorted(set(paths.recording_ids()) - set(ids)):
        print(f"leaving out {len(waiting)} recording(s) not labelled yet: {', '.join(waiting)}")
    F = load_features(ids, args.features)
    L = {rid: frame_labels(rid) for rid in ids}

    if args.final:
        p = fit.fit([F[i] for i in ids], [L[i] for i in ids])
        save_json(paths.PARAMS / "all.json", p)
        print("wrote", paths.PARAMS / "all.json")
        return

    run_name, run = start_run(args.name, args.ablate)
    print(f"run {run_name}: {run}")
    dynamics_view.export([L[i] for i in ids], run)
    jobs = min(args.jobs, len(ids))
    if jobs == 1:
        _F, _L = F, L
    else:
        print(f"{len(ids)} folds, {jobs} at a time")
    del F, L  # the workers load their own: don't hold a copy here while they run
    leg_rows, ride_rows = [], []
    for legs, rides, lines in run_folds(ids, run, args.ablate, jobs):
        leg_rows += legs
        ride_rows += rides
        print("\n".join(lines), flush=True)
    for table, rows in ((schemas.legs, leg_rows), (schemas.rides, ride_rows)):
        df = pl.DataFrame(rows, schema=table.polars_schema(), strict=False)
        table.write(df, schemas.path(table, run))
    save_json(run / "meta.json", {
        "name": run_name, "named": args.name is not None,
        "written": datetime.now().astimezone().isoformat(timespec="seconds"),
        "ablate": args.ablate, **evaluate.CONSTANTS})
    print(f"wrote run {run_name}: {run}")


if __name__ == "__main__":
    main()
