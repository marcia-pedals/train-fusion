"""Where things live. Only code, docs and learned parameters are checked in; the rest is in
one of two data directories outside git (a ride's stations and times are the rider's private
business):

- SHARED (~/data/train-fusion, or $TRAIN_FUSION_SHARED, in .env.local say), one for every
  checkout and worktree: the recordings and labels (a copy of the recordings bucket) and
  the whisper transcripts (slow to make, and the same whatever the code);
- DERIVED, the checkout's gitignored data/phone-sensor-fusion/: everything this checkout's
  code computes (caches, runs, plots), which depends on that code.
"""

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent  # phone-sensor-fusion/
REPO = HERE.parent
SHARED = Path(os.environ.get("TRAIN_FUSION_SHARED") or Path.home() / "data" / "train-fusion")
# SHARED/recordings/ mirrors the recordings bucket: raw/ is what the phone uploaded, labels/
# what we made by hand. `just sync-recordings` (common/sync.py) keeps the two in step.
BUCKET = "train-fusion-recordings"  # var.recordings_bucket in infra/
RAW_PREFIX = "raw/"  # uploads go to raw/<recording id>-<8 hex>/ (backend/, docs/api.md)
LABELS_PREFIX = "labels/"
RECORDINGS_DATA = SHARED / "recordings"
RECORDINGS = RECORDINGS_DATA / "raw"  # raw, as uploaded by the phone: bucket -> laptop only
LABELS = RECORDINGS_DATA / "labels"  # manual labels: not rebuildable, not checked in, synced both ways
GTFS = SHARED / "gtfs"  # static GTFS zips (YYYY-MM-DD/*.zip)
WHISPER = SHARED / "whisper"  # transcripts (exploration/transcribe.py) and the model they use
DERIVED = REPO / "data" / "phone-sensor-fusion"  # caches and outputs, rebuildable
PARAMS = HERE / "params"  # all.json: fitted on every labelled recording (checked in)
CV_PARAMS = DERIVED / "params"  # cross-validation fits (fold-k.json / without-<id>.json, not checked in)
RUNS = DERIVED / "eval" / "runs"  # one folder per evaluation run (pipeline.py), kept to compare


def recording_ids() -> list[str]:
    return sorted(p.name for p in RECORDINGS.iterdir() if (p / "meta.json").exists())


def labelled_ids() -> list[str]:
    """The recordings that have been labelled (labels/README.md); the rest wait for it."""
    return [rid for rid in recording_ids() if (LABELS / rid / "stops.csv").exists()]


def derived(*parts: str) -> Path:
    p = DERIVED.joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def whisper(name: str) -> Path:
    WHISPER.mkdir(parents=True, exist_ok=True)
    return WHISPER / name
