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
    hop = fs // FPS
    n_frames = max(0, (len(x) - NWIN) // hop + 1)
    fq = np.fft.rfftfreq(NWIN, 1.0 / fs)
    keep = fq <= FMAX
    db = np.empty((int(keep.sum()), n_frames), dtype=np.float32)
    chunk = 600  # 60 s at 10 fps
    for i0 in range(0, n_frames, chunk):
        i1 = min(i0 + chunk, n_frames)
        seg = x[i0 * hop:(i1 - 1) * hop + NWIN]
        fq, chunk_db = spectrogram_db(seg, fs, NWIN, hop)
        db[:, i0:i1] = chunk_db[keep]
    db -= np.median(db, axis=1, keepdims=True)
    db -= np.float32(DB[0])
    db /= np.float32(DB[1] - DB[0])
    np.clip(db, 0.0, 1.0, out=db)
    db *= np.float32(255.0)
    np.round(db, out=db)
    spec = db.astype(np.uint8).T
    p = path(rid)
    spec.tofile(p)
    p.with_suffix(".json").write_text(json.dumps(
        {"file": p.name, "fps": FPS, "bins": int(spec.shape[1]), "frames": int(spec.shape[0]),
         "fmax": float(fq[keep][-1]), "settings": SETTINGS}))
