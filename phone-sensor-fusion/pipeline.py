"""The whole pipeline, end to end:

    features  ->  fit on the training folds  ->  infer on the held-out rides  ->  evaluate

    python -m pipeline                 # cross-validation: stratified K-fold (default: 10 folds)
    python -m pipeline --folds 5       # ... with K folds
    python -m pipeline --loo           # ... leave one recording out (one fit per ride)
    python -m pipeline --name NAME     # ... naming the run (default: when it started)
    python -m pipeline --ablate        # ... and with single measurements removed / alone
    python -m pipeline --final         # fit on everything, write params/all.json
    python -m pipeline --jobs N        # N recordings / folds at once (default: one per core; 1: no workers)

Missing features are built N recordings at a time, then the folds are fitted (reusing
precomputed per-recording comb ratio spectra), and finally every test recording is
inferred and evaluated N at a time in lightweight worker processes (common/parallel.py)
that each load only the test recording they are running. Each worker's numpy and Polars
are held to one thread so the workers don't fight over the cores. The output (printed
lines, tables, files) is the same as a serial run's, in the same order.

Uses the recordings that have labels (labels/README.md) and leaves the rest out; assumes
the track model is built (maps/). Features, and the viewer's audio spectrogram, are
(re)computed when missing or with --features (features/frames.py build()).

Each cross-validation run is kept, to compare runs (the viewer's results page does), in its
own folder data/phone-sensor-fusion/eval/runs/<run>/:

  legs.parquet, rides.parquet   the evaluation (model/evaluate.py, model/schemas.py)
  rides/<id>/                   what the viewer's ride page shows (model/ride_view.py)
  dynamics.json                 what the viewer's dynamics page shows (model/dynamics_view.py)
  combs.json                    what the viewer's combs page shows (model/comb_view.py)
  meta.json                     the run: its name, the arguments, the evaluation's thresholds,
                                when it was written. Written last: a folder without it is
                                unfinished.

The run's name is --name, else the time it started (with "-ablate" for --ablate). A run
with the name of an existing one replaces it. Runs are deleted by hand.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import re
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl

from common import parallel, paths
from common.recording import Recording
from features import comb, frames, frames10hz
from labels import load as label_load
from labels.frames import FrameLabels, frame_labels
from model import comb_view, dynamics_view, emissions, evaluate, fit, infer, patterns, pf, ride_view, schemas, stop_events, stop_timeline

DEFAULT_FOLDS = 10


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


def load_features(ids, recompute=False, jobs=1):
    frames.build_all(ids, recompute, jobs)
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
        for m in ("tone", "accel", "wheel", "rumble", "vib", "sway"):
            out[f"chime + {m} only"] = ("chime", m)
        out["chime only"] = ("chime",)
    return out


def _phone_bucket(lab: FrameLabels) -> int:
    """Dominant labelled phone state for stratification (0/1/2 if >50%, else 3 mixed)."""
    c = np.bincount(lab.phone, minlength=3)
    tot = int(c.sum())
    if tot == 0:
        return 3
    best = int(np.argmax(c))
    return best if c[best] * 2 > tot else 3


def _trip_groups(ids: list[str]) -> list[list[str]]:
    """Group recordings whose wall-clock intervals overlap (e.g. two phones recording the
    same train ride simultaneously) so they always stay in the same CV fold."""
    spans = []
    for rid in ids:
        rec = Recording(rid)
        t0 = float(rec.unix(0.0))
        spans.append((t0, t0 + float(rec.duration), rid))
    spans.sort()
    groups: list[list[str]] = []
    cur_end = -np.inf
    for t0, t1, rid in spans:
        if groups and t0 < cur_end:
            groups[-1].append(rid)
            cur_end = max(cur_end, t1)
        else:
            groups.append([rid])
            cur_end = t1
    return groups


def assign_folds(ids: list[str], labels: dict[str, FrameLabels], n_folds: int) -> list[list[str]]:
    """Deterministic, phone-state-stratified, trip-grouped partition of `ids` into `n_folds`
    test folds. Overlapping simultaneous recordings stay in the same fold so a test ride's
    train trip never leaks into its training fold. When `n_folds <= 0` or `n_folds >= len(ids)`,
    returns leave-one-out folds in `ids` order."""
    if n_folds <= 0 or n_folds >= len(ids):
        return [[rid] for rid in ids]
    groups = _trip_groups(ids)
    n_folds = min(n_folds, len(groups))
    ordered = sorted(groups, key=lambda g: (_phone_bucket(labels[g[0]]), g[0]))
    folds: list[list[str]] = [[] for _ in range(n_folds)]
    for i, g in enumerate(ordered):
        folds[i % n_folds].extend(g)
    return folds


def _fit_folds(ids: list[str], folds: list[list[str]], F: dict, L: dict,
               pre_comb: dict[str, list], jobs: int) -> dict[str, tuple[Path, int]]:
    """Fit one model per fold, saving its JSON to `paths.CV_PARAMS`.
    Returns `{rid: (params_path, n_train)}` for every test recording."""
    idx_of = {rid: i for i, rid in enumerate(ids)}
    is_loo = len(folds) == len(ids) and all(len(fl) == 1 for fl in folds)

    def _one(k: int, test_ids: list[str]) -> tuple[list[str], Path, int]:
        test_set = set(test_ids)
        train = [r for r in ids if r not in test_set]
        tr_idx = [idx_of[r] for r in train]
        pre = {key: [vals[i] for i in tr_idx] for key, vals in pre_comb.items()}
        p = fit.fit([F[r] for r in train], [L[r] for r in train], precomputed_comb=pre)
        param_path = paths.CV_PARAMS / (f"without-{test_ids[0]}.json" if is_loo else f"fold-{k}.json")
        save_json(param_path, p)
        return test_ids, param_path, len(train)

    results: list[tuple[list[str], Path, int]]
    if jobs == 1 or len(folds) == 1:
        results = [_one(k, fl) for k, fl in enumerate(folds)]
    else:
        with ThreadPoolExecutor(max_workers=min(jobs, len(folds))) as ex:
            results = list(ex.map(_one, range(len(folds)), folds))

    by_ride: dict[str, tuple[Path, int]] = {}
    for test_ids, param_path, n_train in results:
        for rid in test_ids:
            by_ride[rid] = (param_path, n_train)
    return by_ride


# Per-worker cache of loaded fold parameter dicts (tiny JSONs, at most K per worker).
_PARAMS_CACHE: dict[Path, dict] = {}


def _load_params(path: Path) -> dict:
    p = _PARAMS_CACHE.get(path)
    if p is None:
        p = json.loads(path.read_text())
        _PARAMS_CACHE[path] = p
    return p


def run_ride(test: str, param_path: Path, n_train: int, run: Path, ablate: bool,
             ride_patterns: tuple[patterns.StopPattern, ...] | None = None) -> tuple[list, list, list[str], infer.Result | None]:
    """Infer and evaluate `test` using the model in `param_path`, writing its files.
    Loads only `test`'s features and labels (no full-dataset worker init). Returns its leg
    rows, ride rows, lines to print, and slim 1 Hz Result for 10 Hz stop-event inference."""
    p = _load_params(param_path)
    f = frames.load(test, check=False, exclude=("tone_spec", "accel_spec"))
    comb.preload_steady(f, test)
    lab = frame_labels(test)
    stops = label_load.stops(test)
    out = [f"\n## test {test} ({label_load.describe(test)})   (trained on {n_train} others)"]
    leg_rows, ride_rows = [], []
    slim_res = None
    for name, use in variants(ablate).items():
        res = infer.infer(p, f, use, localise=True, patterns=ride_patterns)
        if name == "all measurements":
            save_result(test, "cv", res)
            slim_res = stop_events.slim_1hz(res)
        key = {"ride": test, "variant": name}
        legs = evaluate.legs(res, lab, stops, key)
        trace = {}
        r = evaluate.ride(res, f, lab, stops, legs, key, trace, patterns=ride_patterns)
        if name == "all measurements":
            ride_view.export(test, p, res, f, lab, stops, trace, run)
        leg_rows += legs
        ride_rows.append(r)
        out.append(evaluate.summary_line(r))
    return leg_rows, ride_rows, out, slim_res


def run_rides(ids: list[str], params_by_ride: dict[str, tuple[Path, int]], run: Path, ablate: bool, jobs: int,
              pats_by_ride: dict[str, tuple[patterns.StopPattern, ...] | None]):
    """Every ride's (leg rows, ride rows, lines), in the order of `ids`, as each is ready.
    Longest rides are submitted first (LPT) so slow tail rides don't leave workers idle."""
    if jobs == 1:
        for test in ids:
            pp, nt = params_by_ride[test]
            yield run_ride(test, pp, nt, run, ablate, pats_by_ride[test])
        return
    order = sorted(ids, key=lambda r: Recording(r).duration, reverse=True)
    with parallel.pool(jobs) as ex:
        futs = {
            rid: ex.submit(run_ride, rid, params_by_ride[rid][0], params_by_ride[rid][1],
                           run, ablate, pats_by_ride[rid])
            for rid in order
        }
        for rid in ids:
            yield futs[rid].result()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", action="store_true", help="recompute the features (and the audio spectrogram)")
    ap.add_argument("--ablate", action="store_true")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--folds", type=int, default=DEFAULT_FOLDS,
                    help=f"number of CV folds (default: {DEFAULT_FOLDS}; 0 for leave-one-out)")
    ap.add_argument("--loo", action="store_true", help="leave-one-recording-out cross-validation (same as --folds 0)")
    ap.add_argument("--no-patterns", action="store_true", help="disable GTFS stop-pattern priors in the station layer")
    ap.add_argument("--p-skip-known", type=float, default=pf.PF_P_SKIP_KNOWN,
                    help=f"skip probability inside known GTFS stop patterns (default: {pf.PF_P_SKIP_KNOWN})")
    ap.add_argument("--name", help="name the run (default: when it started)")
    ap.add_argument("--jobs", type=int, default=parallel.default_jobs(),
                    help="recordings / folds at once (default: one per core); 1 runs them here, without workers")
    args = ap.parse_args()
    if args.jobs < 1:
        raise SystemExit("--jobs: at least 1")
    if args.folds < 0:
        raise SystemExit("--folds: at least 0")
    ids = paths.labelled_ids()
    if waiting := sorted(set(paths.recording_ids()) - set(ids)):
        print(f"leaving out {len(waiting)} recording(s) not labelled yet: {', '.join(waiting)}")
    frames.build_all(ids, args.features, args.jobs)
    comb.build_steady_all(ids, args.features, args.jobs)
    frames10hz.build_all(ids, args.features, args.jobs)
    L = {rid: frame_labels(rid) for rid in ids}

    if args.final:
        F = {rid: frames.load(rid, check=False, exclude=("tone_spec", "accel_spec")) for rid in ids}
        for rid, f in F.items():
            comb.preload_steady(f, rid)
        p = fit.fit([F[i] for i in ids], [L[i] for i in ids])
        save_json(paths.PARAMS / "all.json", p)
        # the 10 Hz stop-event model, on top of the 1 Hz one just written
        p["stop_events"] = stop_events.fit_final(ids, paths.PARAMS / "all.json", args.jobs)
        save_json(paths.PARAMS / "all.json", p)
        print("wrote", paths.PARAMS / "all.json")
        return

    run_name, run = start_run(args.name, args.ablate)
    print(f"run {run_name}: {run}")
    F = {}
    for rid in ids:
        f = frames.load(rid, check=False, exclude=("tone_spec", "accel_spec"))
        comb.preload_steady(f, rid)
        F[rid] = f
    F_list = [F[i] for i in ids]
    L_list = [L[i] for i in ids]
    pre_comb = fit.precompute_comb(F_list, L_list)
    dynamics_view.export(L_list, run)
    comb_view.export(F_list, L_list, run, precomputed_comb=pre_comb)
    pats_by_ride = {
        rid: None if args.no_patterns else patterns.for_time(float(Recording(rid).unix(0.0)), p_skip_known=args.p_skip_known)
        for rid in ids
    }

    req_folds = 0 if args.loo else args.folds
    folds = assign_folds(ids, L, req_folds)
    n_folds = len(folds)
    jobs = min(args.jobs, len(ids))
    cv_desc = "leave-one-out" if n_folds == len(ids) else f"{n_folds}-fold"
    print(f"{cv_desc} CV: fitting {n_folds} fold(s), evaluating {len(ids)} rides ({jobs} at a time)", flush=True)
    params_by_ride = _fit_folds(ids, folds, F, L, pre_comb, jobs)
    del F, F_list, L, L_list, pre_comb  # workers load only the single test ride they are running

    leg_rows, ride_rows = [], []
    res1_by_rid: dict[str, infer.Result] = {}
    for rid, (legs, rides, lines, slim_res) in zip(ids, run_rides(ids, params_by_ride, run, args.ablate, jobs, pats_by_ride)):
        leg_rows += legs
        ride_rows += rides
        if slim_res is not None:
            res1_by_rid[rid] = slim_res
        print("\n".join(lines), flush=True)
    if len(res1_by_rid) == len(ids):
        print(f"\n10 Hz stop-event CV: fitting {n_folds} fold(s), inferring {len(ids)} rides ({jobs} at a time)", flush=True)
        stop_events.run_cv_for_run(ids, folds, res1_by_rid, run=run, jobs=jobs, by_phone=True)
        print(f"\nStop-timeline widget CV: evaluating {len(ids)} rides ({jobs} at a time)", flush=True)
        stop_timeline.run_cv_for_run(ids, folds, res1_by_rid, run=run, jobs=jobs)
    for table, rows in ((schemas.legs, leg_rows), (schemas.rides, ride_rows)):
        df = pl.DataFrame(rows, schema=table.polars_schema(), strict=False)
        table.write(df, schemas.path(table, run))
    save_json(run / "meta.json", {
        "name": run_name, "named": args.name is not None,
        "written": datetime.now().astimezone().isoformat(timespec="seconds"),
        "ablate": args.ablate, "folds": n_folds, **evaluate.CONSTANTS})
    print(f"wrote run {run_name}: {run}")


if __name__ == "__main__":
    main()
