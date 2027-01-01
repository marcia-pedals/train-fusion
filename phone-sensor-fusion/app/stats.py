"""Read the app's Layer 1 sufficient statistics (a shared measurement's `.psf1.gz`), and
rebuild from them, with the model.json they were made with, what the app believed.

    python -m app.stats <file.psf1.gz> [--model ../ios/TrainRecorder/model.json] [--trajectory <measurement.json>]

The file (ios/TrainRecorder/GzipWriter.swift, SufficientStatsWriter): gzip of a one-line
JSON header, a newline, then per settled second t one record: a flags byte, then
little-endian float32s:

  emit     n_stopped + n_v: the emission likelihoods (scaled to a maximum of 1) of the
           standing states, then of the moving speeds (the same in every regime)
  factor   (flags & 0x02) the acceleration's weight on each speed change of the step into
           t: over every speed change in `dvs` (flags & 0x04), else over `real_dv_idx` only
  ar       (flags & 0x10) the rumble's AR(1) observation on that step: y, sd

flags & 0x08: a door-open chime is heard in t, so the online filter may re-anchor into it;
flags & 0x01: likewise for the smoothing (the first door-open chime only).

`rebuild` reruns the app's forward filter (Engine.swift, advance/weighed) and its backward
pass (smooth) from these alone. With --trajectory (a measurement's JSON, as uploaded), it
compares its smoothed speed with the measurement's trajectory.
"""
from __future__ import annotations

import argparse
import gzip
import json
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "ios" / "TrainRecorder" / "model.json"


@dataclass
class Stats:
    header: dict
    flags: np.ndarray  # [T] uint8
    emit: np.ndarray  # [T, n_stopped + n_v]
    factor: list  # [T] of [len(dvs)] or None (expanded: speed changes left out weigh 0)
    ar: list  # [T] of (y, sd) or None


def read(path: Path) -> Stats:
    data = gzip.decompress(path.read_bytes())
    head, body = data.split(b"\n", 1)
    h = json.loads(head)
    if h.get("format") != "psf_l1_stats" or h.get("version") != 1:
        raise ValueError(f"not a version-1 psf_l1_stats file: {h.get('format')} {h.get('version')}")
    n_emit, dvs, real = h["n_stopped"] + h["n_v"], h["dvs"], h["real_dv_idx"]
    T = h["n_seconds"]
    flags, emit, factor, ar = np.zeros(T, np.uint8), np.zeros((T, n_emit)), [], []
    i = 0
    for t in range(T):
        f = body[i]
        i += 1
        flags[t] = f
        emit[t] = struct.unpack_from(f"<{n_emit}f", body, i)
        i += 4 * n_emit
        fac = None
        if f & 0x02:
            if f & 0x04:
                fac = np.array(struct.unpack_from(f"<{len(dvs)}f", body, i))
                i += 4 * len(dvs)
            else:
                fac = np.zeros(len(dvs))
                fac[real] = struct.unpack_from(f"<{len(real)}f", body, i)
                i += 4 * len(real)
        factor.append(fac)
        if f & 0x10:
            ar.append(struct.unpack_from("<2f", body, i))
            i += 8
        else:
            ar.append(None)
    if i != len(body):
        raise ValueError(f"{len(body) - i} bytes left over after {T} records")
    return Stats(h, flags, emit, factor, ar)


def rebuild(st: Stats, model: dict) -> tuple[np.ndarray, np.ndarray]:
    """(filtered, smoothed) mean speed per second, as the app's engine has them."""
    h = st.header
    nS, nV, nR = h["n_stopped"], h["n_v"], h["n_r"]
    n = nS + nR * nV
    if (model["n_stopped"], model["n_v"], model["n_r"]) != (nS, nV, nR):
        raise ValueError("the model's state space differs from the file's")
    V = np.asarray(model["v"])
    tr = np.asarray(model["transitions"])
    fr, to, p = tr[:, 0].astype(int), tr[:, 1].astype(int), tr[:, 2]
    dv_index = {d: k for k, d in enumerate(h["dvs"])}
    edge_dv = np.array([dv_index[0.0] if (i < nS and j < nS) else dv_index[V[j] - V[i]] for i, j in zip(fr, to)])
    re_dv = np.array([dv_index[-x] for x in V])
    pr, open_chime, close_chime = model["p_reanchor"], model["open_chime_state"], model["close_chime_state"]
    q = model["level"].get("rumble") or {}
    mu = np.asarray(q.get("mu", np.zeros(n)))
    dmu = mu[to] - q.get("ar_phi", 0.0) * mu[fr]
    out, floor, w_ar = model["level_outlier"], model["level_floor"], q.get("ar_weight", 1.0)

    def b_of(t):
        e = st.emit[t]
        return np.concatenate([e[:nS], np.tile(e[nS:], nR)])

    def weights(t):  # the transition's probabilities into second t, weighed as the app weighs them
        w = p.copy()
        if st.ar[t] is not None:
            y, sd = st.ar[t]
            z = (y - dmu) / sd
            w = w * ((1 - out) * np.exp(-0.5 * z * z) + out * floor) ** w_ar
        if st.factor[t] is not None:
            w = w * st.factor[t][edge_dv]
        return w

    T = len(st.flags)
    alpha = np.zeros((T, n))
    a = np.asarray(model["prior"]) * b_of(0)
    alpha[0] = a / a.sum()
    for t in range(1, T):
        a = np.bincount(to, weights(t) * alpha[t - 1][fr], minlength=n)
        ho = bool(st.flags[t] & 0x08)
        hc = bool(st.flags[t] & 0x40)
        if ho or hc:
            n_t = int(ho) + int(hc)
            f = st.factor[t]
            into = float(alpha[t - 1] @ (f[re_dv] if f is not None else np.ones(n)))
            a = (1 - n_t * pr) * a
            if ho:
                a[open_chime] += pr * into
            if hc:
                a[close_chime] += pr * into
        a = a * b_of(t)
        alpha[t] = a / a.sum() if a.sum() > 0 else np.asarray(model["prior"])
    v_filt = alpha @ V
    beta = np.ones(n)
    v_smooth = np.zeros(T)
    for t in range(T - 1, -1, -1):
        if t < T - 1:
            nx = b_of(t + 1) * beta
            beta = np.bincount(fr, weights(t + 1) * nx[to], minlength=n)
            ho = bool(st.flags[t + 1] & 0x01)
            hc = bool(st.flags[t + 1] & 0x20)
            if ho or hc:
                n_t = int(ho) + int(hc)
                f = st.factor[t + 1]
                ys = (nx[open_chime] if ho else 0.0) + (nx[close_chime] if hc else 0.0)
                beta = (1 - n_t * pr) * beta + pr * ys * (f[re_dv] if f is not None else 1.0)
            beta /= beta.max()
        g = alpha[t] * beta
        v_smooth[t] = (g / g.sum()) @ V
    return v_filt, v_smooth


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("file", type=Path)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--trajectory", type=Path, help="the measurement as uploaded (JSON), to compare its trajectory")
    a = ap.parse_args(argv)
    st = read(a.file)
    h = st.header
    counts = {name: int(np.sum(st.flags & bit > 0)) for name, bit in
              (("heard (smoothing)", 1), ("acceleration", 2), ("all speed changes", 4), ("heard (online)", 8), ("rumble AR(1)", 16))}
    print(f"{h['n_seconds']} seconds, {h['n_stopped']} standing states + {h['n_r']} x {h['n_v']} moving; seconds with: {counts}")
    raw = a.model.read_bytes()
    import hashlib
    same = hashlib.sha256(raw).hexdigest() == h.get("model_hash")
    print(f"model.json is the one it was made with: {same}")
    v_filt, v_smooth = rebuild(st, json.loads(raw))
    print(f"rebuilt: mean speed filtered {v_filt.mean():.2f} m/s, smoothed {v_smooth.mean():.2f} m/s")
    if a.trajectory:
        m = json.loads(a.trajectory.read_text())
        tr = m["trajectory"]
        step = int(tr["step_s"])
        mine = v_smooth[::step][:len(tr["speed_mps"])]
        d = np.abs(mine - np.asarray(tr["speed_mps"]))
        print(f"against the uploaded trajectory ({len(tr['speed_mps'])} samples): |diff| median {np.median(d):.4f}, "
              f"max {d.max():.4f} m/s")


if __name__ == "__main__":
    main(sys.argv[1:])
