"""The audio spectrogram the viewer's ride page shows. It is drawn from the recording alone,
so it is built along with the features (frames.build) rather than on every run, and shared
by every run, in data/phone-sensor-fusion/rides/<id>/:

  spec.bin    uint8 [frame][bin]: FPS frames/s, bins 0..FMAX Hz; dB over each frequency's
              median, DB mapped to 0..255
  spec.json   its shape (shape(): model/ride_view.py copies it into each run's meta.json)
              and the SETTINGS it was drawn with: frames.build redraws it when they are not
              the code's

    python -m features.frames      # rebuilds it with the features
"""

import json
from pathlib import Path

import numpy as np

from common import paths
from common.dsp import spectrogram_db

FPS, NWIN, FMAX = 10, 1024, 5000.0
DB = (-4.0, 30.0)  # dB over each frequency's median, mapped to 0..255
SETTINGS = {"fps": FPS, "nwin": NWIN, "fmax": FMAX, "db": list(DB)}


def path(rid: str) -> Path:
    return paths.derived("rides", rid, "spec.bin")


def _info(rid: str) -> dict | None:
    p = path(rid).with_suffix(".json")
    return json.loads(p.read_text()) if p.exists() else None


def current(rid: str) -> bool:
    """Whether the recording's spectrogram is there, drawn with these SETTINGS."""
    info = _info(rid)
    return info is not None and info.get("settings") == SETTINGS


def shape(rid: str) -> dict:
    """How to read spec.bin: file, fps, bins, frames, fmax (the top bin's frequency)."""
    info = _info(rid)
    return {k: info[k] for k in ("file", "fps", "bins", "frames", "fmax")}


def write(rid: str, x: np.ndarray, fs: int) -> None:
    """x: the recording's audio, sample k at recording time k / fs (frames.aligned_audio)."""
    fq, db = spectrogram_db(x, fs, NWIN, fs // FPS)
    keep = fq <= FMAX
    db = db[keep] - np.median(db[keep], axis=1, keepdims=True)
    spec = np.round(255 * np.clip((db - DB[0]) / (DB[1] - DB[0]), 0, 1)).astype(np.uint8).T
    p = path(rid)
    spec.tofile(p)
    p.with_suffix(".json").write_text(json.dumps(
        {"file": p.name, "fps": FPS, "bins": int(spec.shape[1]), "frames": int(spec.shape[0]),
         "fmax": float(fq[keep][-1]), "settings": SETTINGS}))
