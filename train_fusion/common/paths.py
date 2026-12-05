"""Where everything lives on disk.

Two data directories, both outside git:

- SHARED (~/data/train-fusion, or $TRAIN_FUSION_SHARED, in .env.local say): local copies
  of the buckets (the raw archive here; recordings and labels in
  phone-sensor-fusion/common/paths.py), one for every checkout and worktree, so that each
  doesn't sync its own;
- DATA ($DATA_DIR, default the checkout's gitignored data/): what this checkout's code
  builds, which depends on that code.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SHARED = Path(os.environ.get("TRAIN_FUSION_SHARED") or Path.home() / "data" / "train-fusion")
DATA = Path(os.environ.get("DATA_DIR", ROOT / "data"))
RT = SHARED / "rt"
GTFS = SHARED / "gtfs"
DERIVED = DATA / "derived"
REFERENCE = DERIVED / "reference"
SPEED_LIMITS = ROOT / "track" / "speed_limits.toml"
# The raw archive in GCS (infra/); SHARED/rt and SHARED/gtfs are a local cache of it (`just sync`).
ARCHIVE_BUCKET = os.environ.get("ARCHIVE_BUCKET", "train-fusion-archive")


def archived_dates() -> list[str]:
    return sorted(p.name for p in RT.iterdir() if p.is_dir()) if RT.exists() else []


def day_dir(date: str) -> Path:
    return DERIVED / date


def static_dir(version: str) -> Path:
    return DERIVED / "static" / version


# which static feed version each built date uses (written by stage static)
FEED_VERSIONS = DERIVED / "static" / "feed_versions.parquet"


def built_dates() -> list[str]:
    return [d for d in archived_dates() if (day_dir(d) / "vp_lin.parquet").exists()]
