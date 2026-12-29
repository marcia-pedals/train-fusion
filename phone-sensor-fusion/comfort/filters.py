"""EN 12299 / ISO 2631-1 frequency-weighting filters for railway passenger comfort.

Implements the standard analog Laplace transfer functions discretized per second-order
section via bilinear transform:

  W_b  vertical (z-axis) comfort weighting (EN 12299 / BS 6841 / ISO 2631-4):
         band-limiting f1 = 0.4 Hz, f2 = 100 Hz (2nd-order Butterworth each)
         a-v transition f3 = 16 Hz, f4 = 16 Hz, Q4 = 0.63
         upward step    f5 = 2.5 Hz, Q5 = 0.80, f6 = 4.0 Hz, Q6 = 0.80, K = 0.4

  W_d  horizontal (x longitudinal, y lateral) comfort weighting (EN 12299 / ISO 2631-1):
         band-limiting f1 = 0.4 Hz, f2 = 100 Hz (2nd-order Butterworth each)
         a-v transition f3 = 2.0 Hz, f4 = 2.0 Hz, Q4 = 0.63
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage, signal

Q_BUTTER = 1.0 / math.sqrt(2.0)

# EN 12299 Clause 8 (Table 7) discrete-event comfort constants (standing passengers):
#   P_DE(t) = 100 * max(a * y_pp(t) + b * |y_2s(t)| - c, 0)
PDE_A_STANDING = 0.1662  # s^2 / m
PDE_B_STANDING = 0.2701  # s^2 / m
PDE_C_STANDING = 0.37
PDE_LP_HZ = 2.0  # low-pass cutoff (Hz) for lateral discrete events


def _section_to_sos(b: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Pad a 1st- or 2nd-order digital transfer function (b, a) to a 6-element SOS row."""
    b = np.asarray(b, float)
    a = np.asarray(a, float)
    assert len(b) <= 3 and len(a) <= 3
    row = np.zeros(6, float)
    row[:len(b)] = b / a[0]
    row[3:3 + len(a)] = a / a[0]
    return row


def _bilinear_sos(b_s: list[float], a_s: list[float], fs: float) -> np.ndarray:
    b_z, a_z = signal.bilinear(b_s, a_s, fs=fs)
    return _section_to_sos(b_z, a_z)


def _bandlimit_sos(fs: float, f1: float = 0.4, f2: float = 100.0) -> list[np.ndarray]:
    w1 = 2.0 * math.pi * f1
    w2 = 2.0 * math.pi * f2
    hp = _bilinear_sos([1.0, 0.0, 0.0], [1.0, w1 / Q_BUTTER, w1 * w1], fs)
    lp = _bilinear_sos([w2 * w2], [1.0, w2 / Q_BUTTER, w2 * w2], fs)
    return [hp, lp]


def wd_sos(fs: float) -> np.ndarray:
    """SOS matrix for EN 12299 / ISO 2631-1 horizontal weighting W_d at sample rate `fs`."""
    w3 = 2.0 * math.pi * 2.0
    w4 = 2.0 * math.pi * 2.0
    q4 = 0.63
    ht = _bilinear_sos([w4 * w4 / w3, w4 * w4], [1.0, w4 / q4, w4 * w4], fs)
    return np.vstack([*_bandlimit_sos(fs), ht])


def wb_sos(fs: float) -> np.ndarray:
    """SOS matrix for EN 12299 / BS 6841 vertical weighting W_b at sample rate `fs`."""
    w3 = 2.0 * math.pi * 16.0
    w4 = 2.0 * math.pi * 16.0
    q4 = 0.63
    w5 = 2.0 * math.pi * 2.5
    q5 = 0.80
    w6 = 2.0 * math.pi * 4.0
    q6 = 0.80
    k_step = 0.4
    ht = _bilinear_sos([w4 * w4 / w3, w4 * w4], [1.0, w4 / q4, w4 * w4], fs)
    scale = k_step * (w6 / w5) ** 2
    hs = _bilinear_sos(
        [scale, scale * (w5 / q5), scale * w5 * w5],
        [1.0, w6 / q6, w6 * w6],
        fs,
    )
    return np.vstack([*_bandlimit_sos(fs), ht, hs])


def apply_weighting(x: np.ndarray, sos: np.ndarray) -> np.ndarray:
    """Filter 1-D acceleration `x` (m/s^2) with SOS filter `sos`, removing median offset
    and initializing steady state to avoid startup transients."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) == 0:
        return x.copy()
    x0 = x - float(np.median(x))
    zi = signal.sosfilt_zi(sos) * x0[0]
    y, _ = signal.sosfilt(sos, x0, zi=zi)
    return y


def moving_rms(x: np.ndarray, win_samples: int, step: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Centred moving RMS over `win_samples` samples, evaluated every `step` samples.

    Returns `(centers, rms)` where `centers` are sample indices (float) at the middle of
    each window and `rms` is the RMS over `[i0, i0 + win_samples)`."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n < win_samples or win_samples < 1:
        return np.empty(0, float), np.empty(0, float)
    cs = np.empty(n + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(x * x, out=cs[1:])
    starts = np.arange(0, n - win_samples + 1, step)
    ms = np.maximum((cs[starts + win_samples] - cs[starts]) / win_samples, 0.0)
    return starts + 0.5 * win_samples, np.sqrt(ms)


def pde_lp_sos(fs: float, cutoff_hz: float = PDE_LP_HZ) -> np.ndarray:
    """4th-order Butterworth low-pass filter at `cutoff_hz` (2 Hz) for EN 12299 P_DE."""
    return signal.butter(4, cutoff_hz, btype="low", fs=fs, output="sos")


def discrete_event_pde(ay: np.ndarray, fs: float, win_s: float = 2.0, step_s: float = 0.1,
                       a: float = PDE_A_STANDING, b: float = PDE_B_STANDING,
                       c: float = PDE_C_STANDING) -> tuple[np.ndarray, np.ndarray]:
    """EN 12299 Clause 8 Comfort on Discrete Events P_DE(t) (% dissatisfied, 0..100).

    `ay` is drift-free lateral acceleration (m/s^2) at sample rate `fs`. Low-pass filters at
    2 Hz, then over each centred `win_s` (2 s) window computes peak-to-peak `y_pp` and
    absolute mean `|y_2s|`, returning `(centers_samples, pde_pct)` every `step_s` seconds.
    """
    ay = np.asarray(ay, dtype=np.float64)
    win_n = int(round(win_s * fs))
    step_n = max(1, int(round(step_s * fs)))
    n = len(ay)
    if n < win_n or win_n < 1:
        return np.empty(0, float), np.empty(0, float)

    sos = pde_lp_sos(fs)
    zi = signal.sosfilt_zi(sos) * ay[0]
    y, _ = signal.sosfilt(sos, ay, zi=zi)

    # Exact window [s, s + win_n) max/min (with default origin=0, index s + win_n // 2 covers [s, s + win_n))
    y_max = ndimage.maximum_filter1d(y, size=win_n, mode="nearest")
    y_min = ndimage.minimum_filter1d(y, size=win_n, mode="nearest")
    cs = np.empty(n + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(y, out=cs[1:])

    starts = np.arange(0, n - win_n + 1, step_n)
    mid_idx = starts + (win_n // 2)
    y_pp = y_max[mid_idx] - y_min[mid_idx]
    y_2s = np.abs((cs[starts + win_n] - cs[starts]) / win_n)
    pde = np.clip(100.0 * (a * y_pp + b * y_2s - c), 0.0, 100.0)
    return starts + 0.5 * win_n, pde
