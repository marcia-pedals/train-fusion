"""Candidate door-chime times, to be checked by eye (labels/README.md) before they become
labels. Not a feature extractor: just enough signal processing to tell the labeller where
to look.

The two chimes (found in exploration/tones.py):
  door-open chime : ~6 s steady tone at 2200 Hz with harmonics at 4400 and 6600 Hz
  door-close chime: 3520 Hz (harmonics of 1760 Hz), ~5 s then ~3 s

    python -m labels.propose [recording-id ...]
"""

import numpy as np
from scipy import ndimage

from common.dsp import band_prominence, spectrogram_db
from common.recording import load_all
from features import frames


def runs(on, t, min_s):
    lab, _ = ndimage.label(on)
    out = []
    for (sl,) in ndimage.find_objects(lab):
        if t[sl.stop - 1] - t[sl.start] >= min_s:
            out.append((t[sl.start], t[sl.stop - 1]))
    return out


def main(only=()):
    for rec in load_all():
        if only and rec.id not in only:
            continue
        t0, x = rec.audio(frames.FS)
        f, db = spectrogram_db(np.asarray(x), frames.FS, frames.CHIME_NWIN, frames.CHIME_HOP)
        t = t0 + (np.arange(db.shape[1]) * frames.CHIME_HOP + frames.CHIME_NWIN / 2) / frames.FS
        print(f"## {rec.id}")
        for name, freqs in frames.CHIME_PARTIALS.items():
            prom = np.array([band_prominence(db, f, fc) for fc in freqs])
            on = (prom > frames.CHIME_DB).sum(axis=0) >= frames.CHIME_MIN_PARTIALS
            if frames.CHIME_VETO[name] and on.any():
                hit = np.flatnonzero(on)
                sub = db[:, hit]
                on[hit] &= ~np.all([band_prominence(sub, f, fc) > frames.CHIME_DB for fc in frames.CHIME_VETO[name]], axis=0)
            if frames.CHIME_FUNDAMENTAL[name] and on.any():
                hit = np.flatnonzero(on)
                on[hit] &= band_prominence(db[:, hit], f, frames.CHIME_FUNDAMENTAL[name]) > frames.CHIME_FUNDAMENTAL_DB
            on = ndimage.binary_closing(on, np.ones(int(0.5 * frames.FS / frames.CHIME_HOP)))
            print(name, " ".join(f"{a:.2f}-{b:.2f}" for a, b in runs(on, t, 1.0)))


if __name__ == "__main__":
    import sys

    main(sys.argv[1:])
