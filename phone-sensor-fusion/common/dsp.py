"""Small signal-processing helpers shared by labels/ and features/."""

import numpy as np
import polars as pl
from scipy import signal


def spectrogram_db(x, fs, nwin, hop, nfft=None):
    """(f, dB[f, frame]); frame i covers samples [i*hop, i*hop + nwin)."""
    f, _, S = signal.spectrogram(x, fs=fs, nperseg=nwin, nfft=nfft or nwin, noverlap=nwin - hop)
    if S.dtype == np.float32:
        return f, np.float32(10.0) * np.log10(S + np.float32(1e-16))
    return f, 10 * np.log10(S + 1e-16)


def band_prominence(db, f, fc, half=25.0, bg=(100.0, 400.0)):
    """Per frame: dB of the strongest bin within +-half Hz of fc, over the median of the
    bins bg[0]..bg[1] Hz away on either side. A pure tone at fc scores high; broadband
    noise and speech score ~0."""
    inb = np.abs(f - fc) <= half
    side = (np.abs(f - fc) >= bg[0]) & (np.abs(f - fc) <= bg[1])
    return db[inb].max(axis=0) - np.median(db[side], axis=0)


def line_prominence(db, f, bg_hz):
    """dB above the median of the surrounding +-bg_hz/2: narrow spectral lines stand out,
    the smooth spectrum shape is removed. Causal (uses only the frame itself)."""
    k = int(bg_hz / (f[1] - f[0])) | 1
    half = k // 2
    # Pad each frame's spectrum by half on each end (equivalent to mode="nearest") and run
    # Polars's O(log k) sliding median across the flattened [T, F + 2*half] rows; valid
    # windows [k - 1:] never cross a row boundary.
    padded = np.pad(np.ascontiguousarray(db.T), ((0, 0), (half, half)), mode="edge")
    med = pl.Series(padded.ravel()).rolling_median(window_size=k).to_numpy().reshape(padded.shape)[:, k - 1:].T
    return db - med


def quat_rotate(q, v):
    """Rotate vectors v [n,3] (or one [3]) by unit quaternions q [n,4] given as (x, y, z, w)."""
    v = np.broadcast_to(v, (len(q), 3))
    u, w = q[:, :3], q[:, 3:4]
    t = 2 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def quat_mul(a, b):
    """Products a[i] * b[i] of quaternions [n,4] given as (x, y, z, w): rotate by b, then by a."""
    x1, y1, z1, w1 = a.T
    x2, y2, z2, w2 = b.T
    return np.stack([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2], axis=-1)


def quat_conj(q):
    """The inverse rotations of unit quaternions [n,4] (x, y, z, w)."""
    return q * [-1, -1, -1, 1]


def integrate_gyro(rate, fs):
    """Rotation rates [n,3] (rad/s, in the turning body's own axes, fs per second) -> unit
    quaternions [n,4] (x, y, z, w) turning the body's axes at sample k into its axes at
    sample 0: the attitude a gyroscope alone gives, which drifts only as fast as its errors
    add up. The running product of the per-sample rotations, by doubling (n log n)."""
    ang = np.asarray(rate, float) / fs
    th = np.linalg.norm(ang, axis=1, keepdims=True)
    half = np.where(th > 1e-12, np.sin(th / 2) / np.maximum(th, 1e-12), 0.5)
    q = np.r_[[[0.0, 0.0, 0.0, 1.0]], np.c_[half * ang, np.cos(th / 2)][:-1]]
    step = 1
    it = 0
    while step < len(q):
        q[step:] = quat_mul(q[:-step], q[step:])
        it += 1
        if it % 4 == 0:
            q[step:] /= np.linalg.norm(q[step:], axis=1, keepdims=True)
        step *= 2
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return q
