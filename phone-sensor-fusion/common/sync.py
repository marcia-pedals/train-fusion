"""`just sync-recordings`: bring recordings/ in the shared data directory (paths.SHARED,
~/data/train-fusion, which every checkout and worktree reads) and gs://train-fusion-recordings
in step.

The bucket and recordings/ have the same layout:

    raw/<id>/...       a recording, as the phone uploaded it
    labels/<id>/...    its labels (labels/README.md), made by hand on a laptop
    labels/HIDDEN      recordings kept in the bucket but not downloaded (below)

<id> is the upload's directory name, which the recorder API chooses: the recording id (its
start time) and 8 random hex digits, <recording id>-3f9a0c1d (recordings uploaded before
the API are just <recording id>). That name is the id everywhere here (paths.recording_ids()).

raw/ only ever flows bucket -> laptop: recordings appear in the bucket (the app uploads
them, create-only, through URLs the API signs) and are never made or changed on a laptop.
A recording is downloaded once its meta.json is in the bucket (the app uploads it last),
and files already here are skipped.

labels/ flows both ways, file by file. recordings/.labels-sync.json remembers each
file's md5 as of the last sync, so a file that differs on the two sides can be told apart:

- changed here only (the bucket still has what we last synced) -> upload;
- changed in the bucket only (another checkout uploaded) -> download;
- changed on both -> a conflict: left alone and reported, until rerun with
  --conflicts local|remote.

Deletions are never propagated, in either direction: a file missing on one side is copied
from the other. So clearing recordings/ (or a new laptop) gets everything back. To really
delete a label file, delete it here and `gcloud storage rm` it from the bucket.

Hidden recordings: labels/HIDDEN lists upload ids, one per line (`# ...` is a comment), of
recordings to keep in the bucket but not download: junk, tests, false starts. It syncs like
any label file, and labels/ is synced before raw/, so an id hidden on one laptop isn't
downloaded on the next. `just hide <id>...` adds ids (local copies are left alone); `just
unhide <id>...` takes them off again (the next sync downloads them). A hidden recording is
still in raw/, so a deletion request deletes it as usual (backend/admin.py), and drops its
line from HIDDEN.

With read-only access to the bucket (`recordings_readers` in infra/recordings.tf), the sync
downloads as usual; label files changed here are reported as not uploaded and kept as they are.

Two syncs of one directory (from two worktrees, say) take turns: the second waits for the
first (recordings/.sync.lock).

Auth: `gcloud auth application-default login` once.
"""
from __future__ import annotations

import argparse
import base64
import fcntl
import hashlib
import json
import re
import time
from contextlib import contextmanager
from pathlib import Path

from common import paths

STATE = paths.RECORDINGS_DATA / ".labels-sync.json"
HIDDEN = paths.LABELS / "HIDDEN"
SKIP = {".DS_Store"}
ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,99}$")
FILE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")


def md5(path: Path) -> str:
    """The file's md5 as GCS reports it (blob.md5_hash: base64)."""
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return base64.b64encode(h.digest()).decode()


def wanted(rel: str) -> bool:
    name = rel.rsplit("/", 1)[-1]
    return not (name in SKIP or name.endswith(".part"))


def validate_rel(rel: str, *, allow_top_level: bool, full_name: str) -> None:
    """Ensure a bucket-relative object path uses only safe characters and expected depth."""
    parts = rel.split("/")
    if len(parts) == 1 and allow_top_level and FILE_RE.fullmatch(parts[0]):
        return
    if len(parts) == 2 and ID_RE.fullmatch(parts[0]) and FILE_RE.fullmatch(parts[1]):
        return
    raise ValueError(f"unexpected object path in bucket: {full_name!r}")


def safe_dest(root: Path, rel: str, *, allow_top_level: bool, full_name: str) -> Path:
    validate_rel(rel, allow_top_level=allow_top_level, full_name=full_name)
    root_resolved = root.resolve()
    dest = (root / rel).resolve()
    if not dest.is_relative_to(root_resolved) or dest == root_resolved:
        raise ValueError(f"object path escapes destination directory: {full_name!r}")
    return dest


def download(blob, dest: Path) -> None:
    """Via a .part file, so an interrupted sync never leaves a truncated file under its name."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    blob.download_to_filename(str(tmp))
    tmp.replace(dest)


def hidden(path: Path = HIDDEN) -> set[str]:
    """The upload ids listed in labels/HIDDEN."""
    if not path.exists():
        return set()
    return {line.split("#", 1)[0].strip() for line in path.read_text().splitlines()} - {""}


# ------------------------------------------------------------------ raw: bucket -> laptop

def sync_raw(bucket, dest: Path = paths.RECORDINGS, dry_run: bool = False,
             skip: set[str] = frozenset()) -> dict[str, int]:
    """Download every file of every complete recording in raw/ that isn't here yet, except
    the ids in `skip` (hidden). Returns {id: number of files downloaded}."""
    by_id: dict[str, list] = {}
    for b in bucket.list_blobs(prefix=paths.RAW_PREFIX):
        rel = b.name[len(paths.RAW_PREFIX):]
        if rel and not rel.endswith("/") and wanted(rel):
            validate_rel(rel, allow_top_level=False, full_name=b.name)
            by_id.setdefault(rel.split("/", 1)[0], []).append(b)
    got = {}
    for rid, blobs in sorted(by_id.items()):
        if rid in skip:
            continue
        if not any(b.name.endswith("/meta.json") for b in blobs):
            print(f"raw/{rid}: still uploading (no meta.json yet), skipped")
            continue
        todo = [
            (b, safe_dest(dest, b.name[len(paths.RAW_PREFIX):], allow_top_level=False, full_name=b.name))
            for b in blobs
        ]
        todo = [(b, target) for b, target in todo if not target.exists()]
        if not todo:
            continue
        got[rid] = len(todo)
        if dry_run:
            continue
        # meta.json last, as in the bucket: a local meta.json also means the recording is all here
        for b, target in sorted(todo, key=lambda pair: (pair[0].name.endswith("/meta.json"), pair[0].name)):
            download(b, target)
    return got


# ------------------------------------------------------------------ labels: both ways

def load_state(path: Path) -> dict[str, str]:
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return {}


def save_state(path: Path, state: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(dict(sorted(state.items())), indent=1) + "\n")
    tmp.replace(path)


def sync_labels(bucket, local: Path = paths.LABELS, state_path: Path = STATE,
                conflicts: str | None = None, dry_run: bool = False) -> dict[str, list[str]]:
    """Sync labels/ both ways (see the module docstring). Returns the relative paths by what
    happened to them: uploaded, downloaded, conflict, forbidden (changed here, but we may
    not write to the bucket)."""
    state = load_state(state_path)
    remote = {}
    for b in bucket.list_blobs(prefix=paths.LABELS_PREFIX):
        rel = b.name[len(paths.LABELS_PREFIX):]
        if rel and not rel.endswith("/") and wanted(rel):
            validate_rel(rel, allow_top_level=True, full_name=b.name)
            remote[rel] = b
    here = {}
    if local.exists():
        for p in local.rglob("*"):
            rel = p.relative_to(local).as_posix()
            if p.is_file() and wanted(rel) and not any(part.startswith(".") for part in rel.split("/")):
                here[rel] = md5(p)

    done: dict[str, list[str]] = {"uploaded": [], "downloaded": [], "conflict": [], "forbidden": []}

    def upload(rel: str, generation: int) -> None:
        if not dry_run:
            from google.api_core.exceptions import Forbidden, PreconditionFailed
            try:
                # create-only for a new file, or replace exactly the version we compared
                # against: if another checkout uploaded in between, this fails instead of
                # overwriting it
                bucket.blob(paths.LABELS_PREFIX + rel).upload_from_filename(
                    str(local / rel), if_generation_match=generation)
            except PreconditionFailed:
                done["conflict"].append(rel)  # the next sync sorts it out
                return
            except Forbidden:
                # read-only access: keep the local file, and leave the state alone so it
                # still counts as changed here
                done["forbidden"].append(rel)
                return
            state[rel] = here[rel]
        done["uploaded"].append(rel)

    def fetch(rel: str) -> None:
        if not dry_run:
            target = safe_dest(local, rel, allow_top_level=True, full_name=remote[rel].name)
            download(remote[rel], target)
            state[rel] = remote[rel].md5_hash
        done["downloaded"].append(rel)

    for rel in sorted(set(remote) | set(here)):
        mine, theirs, base = here.get(rel), remote.get(rel), state.get(rel)
        if theirs is None:
            upload(rel, 0)
        elif mine is None:
            fetch(rel)
        elif mine == theirs.md5_hash:
            state[rel] = mine
        elif base == theirs.md5_hash:
            upload(rel, theirs.generation)
        elif base == mine:
            fetch(rel)
        elif conflicts == "local":
            upload(rel, theirs.generation)
        elif conflicts == "remote":
            fetch(rel)
        else:
            done["conflict"].append(rel)

    if not dry_run:
        save_state(state_path, state)
    return done


def stray(bucket) -> list[str]:
    """Top-level names in the bucket outside raw/ and labels/ (an old app build uploading to
    <id>/, say)."""
    it = bucket.list_blobs(delimiter="/")
    names = [b.name for b in it]
    names += list(it.prefixes)
    return sorted(n for n in names if n not in (paths.RAW_PREFIX, paths.LABELS_PREFIX))


def open_bucket(name: str = paths.BUCKET):
    from google.cloud import storage
    return storage.Client().bucket(name)


def main() -> None:
    ap = argparse.ArgumentParser(prog="just sync-recordings", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bucket", default=paths.BUCKET)
    ap.add_argument("--conflicts", choices=["local", "remote"],
                    help="resolve label files changed on both sides by keeping this side's")
    ap.add_argument("--dry-run", action="store_true", help="only say what would be done")
    a = ap.parse_args()
    run(open_bucket(a.bucket), conflicts=a.conflicts, dry_run=a.dry_run)


@contextmanager
def locked(dest: Path = paths.RECORDINGS_DATA):
    """Hold dest/.sync.lock, waiting for another sync of dest to finish first."""
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / ".sync.lock").open("w") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"another sync of {dest} is running; waiting for it")
            fcntl.flock(fh, fcntl.LOCK_EX)
        yield


def run(bucket, conflicts: str | None = None, dry_run: bool = False) -> None:
    with locked():
        _run(bucket, conflicts, dry_run)


def _run(bucket, conflicts: str | None, dry_run: bool) -> None:
    t0 = time.time()
    would = "would be " if dry_run else ""

    # labels first: HIDDEN may have changed elsewhere, and says what not to download
    labels = sync_labels(bucket, conflicts=conflicts, dry_run=dry_run)
    for what in ("uploaded", "downloaded"):
        for rel in labels[what]:
            print(f"labels/{rel}: {would}{what}")
    skip = hidden()
    got = sync_raw(bucket, dry_run=dry_run, skip=skip)
    for rid, n in got.items():
        print(f"raw/{rid}: {n} file(s) {would}downloaded")
    for rel in labels["conflict"]:
        print(f"labels/{rel}: CONFLICT, changed here and in the bucket since the last sync; "
              "left alone (rerun with --conflicts local|remote)")
    for rel in labels["forbidden"]:
        print(f"labels/{rel}: changed here, NOT uploaded (no write access to the bucket)")
    for name in stray(bucket):
        print(f"warning: gs://{bucket.name}/{name} is outside raw/ and labels/; an old app build? "
              f"(move it: gcloud storage mv gs://{bucket.name}/{name} gs://{bucket.name}/{paths.RAW_PREFIX})")

    print(f"sync with gs://{bucket.name}: {len(got)} recording(s), {len(labels['uploaded'])} label file(s) up, "
          f"{len(labels['downloaded'])} down, {len(labels['conflict'])} conflict(s)"
          + (f", {len(labels['forbidden'])} not uploaded (read-only)" if labels["forbidden"] else "")
          + f" in {time.time() - t0:.1f}s"
          + (" (dry run)" if dry_run else ""))

    # what came down this time: new recordings, and recordings whose labels changed
    fresh = (set(got) | {rel.split("/", 1)[0] for rel in labels["downloaded"] if "/" in rel}) - skip
    if fresh and not dry_run:
        from common import status
        print()
        status.show(only=fresh)


if __name__ == "__main__":
    main()
