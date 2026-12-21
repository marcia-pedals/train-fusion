"""A first draft of phone.csv: resting / held / handled per second, from the phone's gyro,
merged into intervals. To be checked against the overview and check_phone before it becomes
a label: `held` against `handled` stays a judgement, and so do the edges (+-2 s).

Two per-second measures, added in log10 rad/s:
  - the gyro jitter (frames.gyro_rms: AC RMS within the second), which a hand raises;
  - the slow rotation away from the vertical: the mean rotation rate within the second
    (less the gyro's bias), without its component about gravity. A phone in a hand pitches
    and rolls as it wanders; one lying in a train only turns about the vertical, with the
    train in curves.
The tilt itself is no help while the train moves: its acceleration and curves shift the
measured gravity by a few degrees under a phone lying still.
Thresholds are fitted on the labelled rides (`--score` prints the agreement: 85 % of
labelled seconds; most of the rest is held against one of the others). A very
still hand can come out `resting`: the notes on stderr give each interval's tilt to catch it.

    python -m labels.propose_phone <recording-id>             # phone.csv on stdout, notes on stderr
    python -m labels.propose_phone --score [recording-id ...]  # agreement with labelled phone.csv
"""

import sys

import numpy as np
from scipy import ndimage

from common import paths
from features import frames
from labels import load
from labels.check_phone import tilt_deg

STATES = ("resting", "held", "handled")
SMOOTH_S = 9  # median of the score over this many seconds
RESTING_MAX = -3.8  # score (log10 rotation + log10 jitter) below this: resting
HANDLED_MIN = -2.1  # ... above this: handled; between: held
MIN_RUN_S = 3  # shorter runs join their neighbour


def per_second(rid: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(state index per second, smoothed score, tilt in degrees)."""
    f = frames.load(rid)
    a, g, jitter = f["acc_mean"], f["gyro_mean"], f["gyro_rms"]
    up = a / np.linalg.norm(a, axis=1, keepdims=True)
    g = g - np.median(g[jitter < np.nanpercentile(jitter, 20)], axis=0)  # bias, from the stillest seconds
    tumble = np.linalg.norm(g - (g * up).sum(axis=1, keepdims=True) * up, axis=1)
    score = ndimage.median_filter(np.nan_to_num(np.log10(tumble + 1e-6) + jitter), SMOOTH_S, mode="nearest")
    state = np.where(score < RESTING_MAX, 0, np.where(score > HANDLED_MIN, 2, 1))
    return state, score, tilt_deg(a)


def intervals(state: np.ndarray) -> list[tuple[int, int, int]]:
    runs = []
    for i, s in enumerate(state):
        if runs and runs[-1][2] == s:
            runs[-1][1] = i + 1
        else:
            runs.append([i, i + 1, int(s)])
    out = []
    for a, b, s in runs:
        if out and (b - a < MIN_RUN_S or out[-1][2] == s):
            out[-1][1] = b
        else:
            out.append([a, b, s])
    if len(out) > 1 and out[0][1] - out[0][0] < MIN_RUN_S:
        out[1][0] = 0
        out.pop(0)
    return [tuple(r) for r in out]


def propose(rid: str) -> None:
    state, score, tilt = per_second(rid)
    print("t0,t1,state")
    notes = []
    for a, b, s in intervals(state):
        print(f"{a},{b},{STATES[s]}")
        notes.append(f"# {a:5d}-{b:<5d} {STATES[s]:8s} tilt {np.median(tilt[a:b]):5.1f} deg "
                     f"(range {np.ptp(tilt[a:b]):5.1f}), score {np.median(score[a:b]):6.2f}")
    print("\n".join(notes), file=sys.stderr)


def score(ids: list[str]) -> None:
    """Share of labelled seconds the proposal gets right, and the confusion matrix."""
    total = np.zeros((3, 3), int)
    for rid in ids:
        state = per_second(rid)[0]
        truth = np.full(len(state), -1)
        for t0, t1, s in load.phone(rid):
            truth[int(np.ceil(t0)):min(int(t1), len(state))] = STATES.index(s)
        m = truth >= 0
        cm = np.zeros((3, 3), int)
        np.add.at(cm, (truth[m], state[m]), 1)
        total += cm
        print(f"{rid} ({load.describe(rid)}): {np.trace(cm) / cm.sum():.0%}")
    print(f"all: {np.trace(total) / total.sum():.0%} of {total.sum()} s; rows labelled, columns proposed "
          f"({', '.join(STATES)}):\n{total}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "--score":
        score(a[1:] or paths.labelled_ids())
    elif len(a) == 1:
        propose(a[0])
    else:
        sys.exit(__doc__)
