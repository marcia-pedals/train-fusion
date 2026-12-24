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
from common.recording import Recording  # noqa: E402
from features import comb, frames  # noqa: E402
from model import infer, patterns  # noqa: E402

g = json.loads((repo / "ios" / "TrainRecorder" / "gtfs.json").read_text())
feed = patterns._ParsedFeed(
    trips=tuple(patterns._TripInfo(t["service"], t["route"], t["start"], t["end"], tuple(t["stops"]), t["direction"],
                                   t["name"], tuple(t["times"])) for t in g["trips"]),
    calendar=tuple((c["service"], tuple(c["days"]), c["start"], c["end"]) for c in g["calendar"]),
    calendar_dates={day: [(x["service"], x["added"]) for x in rows] for day, rows in g["calendar_dates"].items()},
)
patterns._load_feed = lambda zp: feed
patterns.zip_for_date = lambda day, gtfs_dir=None: Path("gtfs.json")

# the reference, as app/export.py makes it
r = export.r
frames.extract(Recording(rid))
f = frames.load(rid)
p = json.loads((paths.PARAMS / "all.json").read_text())
ref = {"sway_cov": export.sig_all(f["sway_cov_live"]), "roll_cov": export.sig_all(f["roll_cov_live"]),
       "open_chime": r(f["open_chime"], 3), "close_chime": r(f["close_chime"], 3), "rumble_db": r(f["rumble_db"], 2),
       "vib_db": r(f["vib_db"], 2), "gyro_rms": r(f["gyro_rms"], 3),
       "acc_mean": r(f["acc_mean"], 4), "acc_live": r(f["acc_live"], 5), "live_q": r(f["live_q"], 5),
       "tone_spec": {str(b): r(f["tone_spec"][:, b], 2) for b in (150, 300, 475, 700)},
       "accel_spec": {str(b): r(f["accel_spec"][:, b], 2) for b in (100, 250, 500)}}
tone, acc = comb.steady_removed(f, "tone_spec"), comb.steady_removed(f, "accel_spec")
ref["tone_steady"] = {str(b): r(tone[:, b], 2) for b in (150, 300, 475, 700)}
ref["accel_steady"] = {str(b): r(acc[:, b], 2) for b in (100, 250, 500)}
res = infer.infer(p, f)
pats = export.ride_patterns(rid)
ref["full"], ref["causal"], ref["exact"] = (export.beliefs(p, f, "full", res, pats), export.beliefs(p, f, "causal", res, pats),
                                            export.beliefs(p, f, "exact", pats=pats))
paths.derived("app", f"{rid}.ref.json").write_text(json.dumps(ref, separators=(",", ":")))

flag = None
for a in sys.argv[4:]:
    if a.startswith("--"):
        flag = a
        continue
    print(f"===== {flag or 'as it is'}")
    compare.main(([flag] if flag else []) + [a])
    flag = None
