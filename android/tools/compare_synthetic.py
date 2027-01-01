"""Compare Kotlin replay dumps of a made-up recording (tools/check-port-synthetic) with
phone-sensor-fusion: makes the reference `python -m app.export` makes for a recording, then
runs `python -m app.compare` on each dump given (features, the filter, the tracker, stops,
the station layer and its stop patterns). Recordings and caches are read from and written to
the directories given, not data/. With no GTFS zips here, the stop patterns come from
gtfs.json, as the app's do.

    python compare_synthetic.py <recordings root> <id> <scratch derived dir> [--causal | --exact] <dump.jsonl> ...
"""
import json
import sys
from pathlib import Path

repo = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo / "phone-sensor-fusion"))
from common import paths  # noqa: E402

root, rid, derived = sys.argv[1:4]
paths.RECORDINGS = Path(root)
paths.DERIVED = Path(derived)
paths.LABELS = Path(derived) / "no-labels"
from app import compare, export  # noqa: E402
from features import comb, frames  # noqa: E402
from model import patterns  # noqa: E402

g = json.loads((repo / "ios" / "TrainRecorder" / "gtfs.json").read_text())
feed = patterns._ParsedFeed(
    trips=tuple(patterns._TripInfo(t["service"], t["route"], t["start"], t["end"], tuple(t["stops"]), t["direction"],
                                   t["name"], tuple(t["times"])) for t in g["trips"]),
    calendar=tuple((c["service"], tuple(c["days"]), c["start"], c["end"]) for c in g["calendar"]),
    calendar_dates={day: [(x["service"], x["added"]) for x in rows] for day, rows in g["calendar_dates"].items()},
)
patterns._load_feed = lambda zp: feed
patterns.zip_for_date = lambda day, gtfs_dir=None: Path("gtfs.json")

frames.build(rid)
comb.build_steady(rid)
export.export_recording(rid, json.loads((paths.PARAMS / "all.json").read_text()))

flag = None
for a in sys.argv[4:]:
    if a.startswith("--"):
        flag = a
        continue
    print(f"===== {flag or 'as it is'}")
    compare.main(([flag] if flag else []) + [a])
    flag = None
