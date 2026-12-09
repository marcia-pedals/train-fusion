"""Is the train's acceleration in the accelerometer when the phone isn't lying still?

The readings are turned into the gyro frame (features/frames.py: axes that don't turn with
the phone) and made horizontal (features/motion.py horizontal()). Against the labelled
speed change, per ride and labelled phone state:

 1. how much of it shows (the slope of the horizontal acceleration on the labelled speed
    change; 1 = all) and what is left over, with the direction and zero fitted per five
    minutes. With the vertical taken from two minutes instead of ten, to show what a short
    memory for gravity costs (iOS's own split, exploration/fused.py, has a shorter one yet);
 2. whether slow sideways sway tells standing from moving: the rms over 5 s of the second
    difference of the per-second horizontal acceleration. It does (a train that stands
    doesn't sway), but in the model it added nothing to the along-track acceleration.

    python -m exploration.gyro_frame
"""

import numpy as np
from scipy.ndimage import uniform_filter1d

from common import paths
from features import frames, motion
from labels import load
from labels.frames import MOVING, PHONE_STATES, frame_labels

BLOCK_S = 300


def followed(h, dv, ok):
    """(median slope, residual sd) of h [T, 2] on dv over the seconds `ok`, in blocks."""
    idx = np.flatnonzero(ok)
    slopes, res = [], []
    for b in np.unique(idx // BLOCK_S):
        j = idx[idx // BLOCK_S == b]
        if len(j) < 20 or np.std(dv[j]) < 0.05:
            continue
        coef, *_ = np.linalg.lstsq(np.c_[dv[j], np.ones(len(j))], h[j], rcond=None)
        gain = np.linalg.norm(coef[0])
        slopes.append(gain)
        res.append((h[j] - coef[1]) @ (coef[0] / gain) - gain * dv[j])
    return (float(np.median(slopes)), float(np.concatenate(res).std())) if slopes else (np.nan, np.nan)


def sway(h):
    d2 = np.r_[np.zeros((1, 2)), h[2:] - 2 * h[1:-1] + h[:-2], np.zeros((1, 2))]
    return np.log10(np.sqrt(uniform_filter1d((d2**2).sum(axis=1), 5)) + 1e-4)


def main():
    swayed = {(k, m): [] for k in range(3) for m in ("standing", "moving")}
    print("1. the labelled speed change in the horizontal acceleration: slope, residual sd (m/s^2), seconds")
    for rid in paths.labelled_ids():
        f, lab = frames.load(rid), frame_labels(rid)
        T = min(len(lab.v), len(f["acc_frame"]))
        v = np.where(lab.confident, lab.v, np.nan)[:T]
        dv = np.r_[np.nan, (v[2:] - v[:-2]) / 2, np.nan]  # centred on each second
        line = f"   {load.describe(rid)[:34]:34s}"
        for base in (motion.BASE_S, 120):
            saved, motion.BASE_S = motion.BASE_S, base
            h = motion.horizontal(f)["h"][:T]
            motion.BASE_S = saved
            line += f"  | vertical over {base:3d} s:"
            for k, name in enumerate(PHONE_STATES):
                ok = np.isfinite(dv) & (lab.phone[:T] == k)
                slope, sd = followed(h, dv, ok)
                line += f" {name} {slope:4.2f} {sd:4.2f} ({ok.sum():4d})" if np.isfinite(slope) else f" {name}    -    - ({ok.sum():4d})"
        print(line)
        s = sway(motion.horizontal(f)["h"][:T])
        on = lab.on_train[:T] == 1
        for k in range(3):
            swayed[k, "standing"].append(s[on & (lab.phone[:T] == k) & (lab.mode[:T] > MOVING)])
            swayed[k, "moving"].append(s[on & (lab.phone[:T] == k) & (lab.mode[:T] == MOVING)])
    print("2. sway (log10 m/s^2), 10th / 50th / 90th percentile")
    for (k, m), xs in swayed.items():
        x = np.concatenate(xs)
        if len(x) > 50:
            print(f"   {PHONE_STATES[k]:8s} {m:9s} {np.quantile(x, 0.1):+.2f} {np.median(x):+.2f} {np.quantile(x, 0.9):+.2f}   ({len(x)} s)")


if __name__ == "__main__":
    main()
