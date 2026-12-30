"""The evaluation's output tables (model/evaluate.py, written by pipeline.py to
a run's folder, data/phone-sensor-fusion/eval/runs/<run>/<table>.parquet; the viewer reads them).

Declared with the repo's schema language (train_fusion/common/schema_dsl.py), which also
gives the viewer its TypeScript types:

    python -m model.schemas        # -> viewer/src/generated/tables.ts (not checked in)

Filtered = the forward pass, using only measurements up to the moment in question (what a
phone running live would know). Smoothed = given the whole ride. Every per-leg and per-ride
metric is computed on a ride the model was not fitted on (cross-validation).
"""

import sys
from pathlib import Path

from common import paths

if str(paths.REPO) not in sys.path:
    sys.path.append(str(paths.REPO))
from train_fusion.common.schema_dsl import Table, col, typescript  # noqa: E402

PHONE = ["resting", "held", "handled"]

_RIDE_KEY = [
    col("ride", "str", "recording id of the ride left out (the test ride)"),
    col("variant", "str", "which measurements the first layer used: \"all measurements\", or an ablation (pipeline.py --ablate)"),
]

legs = Table("legs", "One row per labelled leg (consecutive labelled stops) of each test ride.", _RIDE_KEY + [
    col("leg", "i64", "1 for the leg out of the ride's first labelled stop, and so on"),
    col("from_station", "str", "labelled station the leg starts at"),
    col("to_station", "str", "labelled station the leg ends at"),
    col("phone", "enum", "the labelled phone state for most of the leg's moving window", values=PHONE),
    col("t_from_s", "f64", "recording time of the first stop's door opening (or, not in the recording, its earliest labelled time)", "s"),
    col("t_to_s", "f64", "recording time of the second stop's door opening", "s"),
    col("map_m", "f64", "map distance between the two stations", "m"),
    col("duration_s", "f64", "from the start of the first stop's door opening to the start of the second's", "s"),
    col("filt_dist_m", "f64", "filtered speed summed over the leg (door opening to door opening)", "m"),
    col("filt_dist_err", "f64",
        "relative error of the leg's distance from the filtered speeds (each second's speed given only the "
        "measurements up to it), door opening to door opening, against the map: model / map - 1"),
    col("smooth_dist_m", "f64", "smoothed speed summed over the leg", "m"),
    col("smooth_dist_err", "f64",
        "relative error of the leg's distance from the speeds smoothed over the whole ride, door opening to door "
        "opening, against the map: model / map - 1"),
    col("filt_depart_err_s", "f64?",
        "when the filter first has the train moving after the first stop's door opening (P(moving) above 0.5, each "
        "second given only the measurements up to it), minus the labelled wheel start; null where that isn't labelled", "s"),
    col("filt_arrive_err_s", "f64?",
        "when the filter last has the train moving before the second stop's door opening, minus the labelled wheel "
        "stop; null where that isn't labelled", "s"),
    col("smooth_depart_err_s", "f64?",
        "when the most likely path given the whole ride first has the train moving after the first stop's door "
        "opening, minus the labelled wheel start; null where that isn't labelled", "s"),
    col("smooth_arrive_err_s", "f64?",
        "when the most likely path given the whole ride last has the train moving before the second stop's door "
        "opening, minus the labelled wheel stop; null where that isn't labelled", "s"),
    col("filt_moving_err_s", "f64?",
        "misclassified seconds between moving and stopped (filtered P(moving) > 0.5 vs labelled moving), door "
        "opening to door opening, over labelled on-train frames excluding ±3 s around switches between moving and "
        "still; null if no frames are evaluated", "s"),
    col("smooth_moving_err_s", "f64?",
        "misclassified seconds between moving and stopped (smoothed P(moving) > 0.5 vs labelled moving), door "
        "opening to door opening, over labelled on-train frames excluding ±3 s around switches between moving and "
        "still; null if no frames are evaluated", "s"),
])

rides = Table("rides", "One row per test ride.", _RIDE_KEY + [
    col("stops", "i64", "labelled stops"),
    col("legs", "i64", "labelled legs (rows in legs)"),
    col("moving_s", "f64", "from leaving the first labelled stop to the end of the last labelled stop", "s"),
    # the localiser run causally (stations.localise(causal=True)): at each stop, on the
    # speeds smoothed over everything up to it
    col("loc_filt_time_to_fix_s", "f64?",
        "from leaving the first labelled stop until the causal localiser first gives the true last station and "
        "direction at least fix_p (meta.json); null if it never does", "s"),
    col("loc_filt_lost_s", "f64?",
        "after that fix, total time the same probability is below lost_p (meta.json), up to the end of the last "
        "labelled stop; null if never fixed", "s"),
    col("loc_filt_confident_wrong_s", "f64",
        "from leaving the first labelled stop to the end of the last, total time the causal localiser's most probable "
        "station and direction is above fix_p (meta.json) and wrong: what the app would show as a confident wrong "
        "place", "s"),
    col("loc_filt_stops", "i64", "stops the causal localiser was given (the first door chime, then stands in the filtered modes, stations.stops)"),
    # the localiser in hindsight, given the whole ride (stations.localise()), and its most likely
    # path (Localisation.path):
    # one explanation of every stop it is given at once
    col("loc_hindsight_stops_missing", "i64",
        "labelled stops where the hindsight localiser's most likely path has no stop within the stop's window (the first's "
        "from the start of the recording, the last's to its end) at the stop's station, in the ride's direction"),
    col("loc_hindsight_stops_spurious", "i64",
        "stops in the hindsight localiser's most likely path that don't match a labelled stop: outside every labelled "
        "stop's window, a second stop within one, or at the wrong station or in the wrong direction (a stop at the right "
        "time but the wrong station is also missing)"),
    col("loc_hindsight_path_p", "f64?",
        "how likely the model finds its own most likely path, given the whole ride: the probability that every one of "
        "its calls (which stops were real, their stations, the direction) is right. Needs no labels; on labelled rides, "
        "compare it with whether the path was right (no stops missing or spurious)"),
    col("loc_hindsight_stops", "i64", "stops the hindsight localiser was given (the first door chime, then stands in the smoothed modes, stations.stops)"),
    # summaries of the ride's legs
    col("filt_dist_err_mean_abs", "f64?",
        "mean over the ride's legs of the relative error of each leg's distance from the filtered speeds (each second's "
        "speed given only the measurements up to it), against the map"),
    col("smooth_dist_err_mean_abs", "f64?",
        "mean over the ride's legs of the relative error of each leg's distance from the speeds smoothed over the "
        "whole ride, against the map"),
    col("filt_moving_err_s", "f64?",
        "misclassified seconds between moving and stopped (filtered P(moving) > 0.5 vs labelled moving), from the "
        "first stop's door opening to the last's, over labelled on-train frames excluding ±3 s around switches "
        "between moving and still; null if no frames are evaluated", "s"),
    col("smooth_moving_err_s", "f64?",
        "misclassified seconds between moving and stopped (smoothed P(moving) > 0.5 vs labelled moving), from the "
        "first stop's door opening to the last's, over labelled on-train frames excluding ±3 s around switches "
        "between moving and still; null if no frames are evaluated", "s"),
])

TABLES = [legs, rides]


def path(table: Table, run: Path) -> Path:
    """Where a run (pipeline.py: a folder under paths.RUNS) keeps the table."""
    return run / f"{table.name}.parquet"


def _ts_columns(tables) -> str:
    """Each table's columns at runtime: name, description, unit, enum values."""
    import json
    out = {t.name: {"desc": t.desc, "columns": [{"name": c.name, "desc": c.desc, "unit": c.unit,
                                                    "nullable": c.nullable, "values": list(c.values) if c.values else None}
                                                   for c in t.cols]} for t in tables}
    return f"export const TABLES = {json.dumps(out, indent=2)} as const;\n"


if __name__ == "__main__":
    out = paths.HERE / "viewer" / "src" / "generated" / "tables.ts"
    out.parent.mkdir(parents=True, exist_ok=True)
    ts = typescript(TABLES).replace("train_fusion/stages/*/schemas.py by `just types`",
                                    "phone-sensor-fusion/model/schemas.py by `python -m model.schemas`")
    out.write_text(ts + "\n" + _ts_columns(TABLES))
    print("wrote", out.relative_to(paths.REPO))
