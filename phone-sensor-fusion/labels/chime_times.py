"""Start and end of each door chime to a few hundredths of a second, for stops.csv.

labels/propose.py finds the chimes but is coarse at their edges: it needs two partials at once,
so it starts a door-close chime late wherever its first part is weak (often by 1-2 s), and
it splits a two-part closing chime at the gap. Here, around each proposed time, a frame
counts if any one of the chime's partials is FINE_DB above the neighbouring spectrum (8 ms
hop), and runs closer than MERGE_GAP_S are one chime (the gap in a two-part closing chime is
~0.6 s, up to ~1.7 s where its edges are faint). On hand-timed rides, about five in six chime
edges come out within 0.1 s of the labels; the rest are 0.2-5 s off, where something else
sounds at a partial next to the chime or its start is too faint, and each shows as an odd
length (opening ~5.5-6.3 s, closing ~7.7-8.6 s) or an extra run.

Still look at each on exploration.zoom: anything at a chime's partials counts, so a train
pulling in (sweeping harmonics) or speech right next to a chime can stretch it. The runs
are printed so that such a stretch shows.

    python -m labels.chime_times <recording-id> "<open times>" "<close times>"

with the approximate starts from labels.propose (either list may be empty: "").
"""

import sys

import numpy as np
from scipy import ndimage

from common.dsp import band_prominence, spectrogram_db
from common.recording import Recording
from features import frames

FINE_DB = 14.0
NWIN, HOP = 1024, 128
MIN_RUN_S = 0.4
MERGE_GAP_S = 2.0
BEFORE_S, AFTER_S = 4.0, 14.0  # searched around each approximate start


def runs(x: np.ndarray, t0: float, kind: str) -> list[tuple[float, float]]:
    """Runs (start, end) where a partial of `kind` is present, in a stretch of audio starting at t0."""
    f, db = spectrogram_db(x, frames.FS, NWIN, HOP)
    t = t0 + (np.arange(db.shape[1]) * HOP + NWIN / 2) / frames.FS
    prom = np.array([band_prominence(db, f, fc) for fc in frames.CHIME_PARTIALS[kind]])
    on = ndimage.binary_closing((prom > FINE_DB).any(axis=0), np.ones(int(0.25 * frames.FS / HOP)))
    lab, _ = ndimage.label(on)
    out = [(t[s.start], t[s.stop - 1]) for (s,) in ndimage.find_objects(lab)]
    return [(a, b) for a, b in out if b - a >= MIN_RUN_S]


def chime(found: list[tuple[float, float]], near: float) -> list[tuple[float, float]]:
    """The runs of the one chime that starts nearest `near`, gaps under MERGE_GAP_S bridged."""
    groups: list[list[tuple[float, float]]] = []
    for r in found:
        if groups and r[0] - groups[-1][-1][1] < MERGE_GAP_S:
            groups[-1].append(r)
        else:
            groups.append([r])
    hits = [g for g in groups if g[0][0] - 0.5 <= near <= g[-1][1]]  # the proposal can fall mid-chime
    return hits[0] if hits else min(groups, key=lambda g: abs(g[0][0] - near), default=[])


def main(rid: str, opens: list[float], closes: list[float]) -> None:
    rec = Recording(rid)
    ta0, x = rec.audio(frames.FS)
    x = np.asarray(x)
    for kind, near_ts in (("open", opens), ("close", closes)):
        starts, ends = [], []
        for near in near_ts:
            w0 = max(near - BEFORE_S, ta0)
            i0, i1 = int((w0 - ta0) * frames.FS), int((near + AFTER_S - ta0) * frames.FS)
            parts = chime(runs(x[i0:i1], w0, kind), near)
            if not parts:
                print(f"{kind:5s} {near:8.2f}: nothing above {FINE_DB:.0f} dB")
                continue
            a, b = parts[0][0], parts[-1][1]
            edge = "  (reaches the end of the search: look)" if b > near + AFTER_S - 0.5 else ""
            print(f"{kind:5s} {near:8.2f}: {a:8.2f}-{b:8.2f} ({b - a:4.1f} s)  runs "
                  + " ".join(f"{p:.2f}-{q:.2f}" for p, q in parts) + edge)
            starts.append(a)
            ends.append(b)
        if starts:
            print(f"  {kind} starts: {' '.join(f'{v:.2f}' for v in starts)}")
            print(f"  {kind} ends:   {' '.join(f'{v:.2f}' for v in ends)}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(sys.argv[1], [float(v) for v in sys.argv[2].split()], [float(v) for v in sys.argv[3].split()])
