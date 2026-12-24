"""Stage 1 of the features: raw per-second measurements, straight from the sensors.

Everything here is deterministic and causal up to a couple of seconds (a frame needs only
samples from its own second, except `accel_spec`, whose 5 s window is centred on it), so
it can run on the phone as the samples arrive. Nothing here knows about labels or the map.

Frame n covers recording time [n, n+1) s. Per recording, features/<id>.frames.npz holds:

  open_chime, close_chime [T]  fraction of the second in which the door-open /
                               door-close chime's partials are present (0..1); for
                               the open chime, not while a tone an octave below sounds;
                               for the close chime, only with its fundamental
  tone_spec [T, F], tone_f [F] audio line spectrum 0..2.4 kHz: dB above the local
                               spectral floor, pooled over +-6 Hz and the 4 sub-frames
  rumble_db [T]                audio level, 20..70 Hz (rolling noise), dB
  accel_spec [T, Fa], accel_f  line spectrum of |acceleration|, 0..50 Hz
  vib_db [T]                   |acceleration| level in 2..10 Hz, dB
  gyro_rms [T]                 log10 of the per-second low-pass AC gyroscope RMS (rad/s;
                               4th-order Butterworth LP at GYRO_LP_HZ, 1 s mean subtracted)
  acc_mean, gyro_mean [T, 3]   mean specific force (g) and rotation rate (rad/s), phone axes
  acc_frame [T, 3]             mean specific force (g) in the gyro frame: axes that don't turn
                               with the phone (below)
  frame_q [T, 4]               the phone's attitude in the gyro frame at the second's middle, a
                               quaternion (x, y, z, w) turning phone axes into the frame's
  sway_cov_frame, roll_cov_frame [T, 3, 3]
                               per-second covariances in the gyro frame of causal 0.5-1.5 Hz
                               acceleration ((m/s^2)^2, lateral carbody sway) and 1.0-3.0 Hz
                               rotation rate ((rad/s)^2, carbody roll)
  acc_live [T, 3], live_q [T, 4], live_ok [T], sway_cov_live, roll_cov_live [T, 3, 3]
                               the causal equivalents of the gyro-frame arrays above

Only in recordings that have the sensor (absent otherwise, and everything downstream copes):

  att_q [T, 4]                 iOS's fused attitude as a quaternion (x, y, z, w) turning phone
                               axes into world axes: x magnetic north, y west, z up
  mag_accuracy [T]             int8 magnetometer calibration accuracy at each second's middle
                               (-1 uncalibrated, 0 low, 1 medium, 2 high)

    python -m features.frames [recording-id ...]   # (re)build: these, or every recording;
                                                   # with the viewer's audio spectrogram (spectrogram.py)
    python -m features.frames --jobs N [...]       # ... N recordings at a time (default: one per core)

The gyro frame. The accelerometer reads gravity plus what the train does plus what the hand
does, in the phone's own axes, which turn whenever the phone is moved. Turning each reading
back by the rotation the gyroscope has measured since the recording started (its rates
integrated: common/dsp.py integrate_gyro) puts them all in one set of axes that stays put
however the phone is held, turned over or carried, and only drifts as fast as the gyro's
errors add up (a few hundredths of a m/s^2 of gravity leaking sideways per minute). In it
gravity is a near-constant vector and the train's acceleration a horizontal one along the
track, in a hand as on a table (features/motion.py horizontal(), model/along.py). The gyro's
bias is taken out first: its median over the recording's quietest seconds (GYRO_QUIET; the
one thing here that looks ahead).

The same again without looking ahead (`acc_live`, `live_q`: what a phone has at each
moment, for the model's online filter): where the recording has OS-calibrated
`device_motion["rot"]`, we track its implied gyro bias (`g - rot`) causally on quiet
seconds (`live_gyro_rate`) and integrate raw `g` minus that tracked bias — avoiding both
OS smoothing/timestamp lag during sharp handling knocks and discrete OS recalibration
plateaus, while still following slow thermal drift. Otherwise the bias is taken from the
still seconds so far (`still_bias`), which is much the worse at first: the bias is 6 mrad/s,
a phone carried onto a train isn't still for minutes, and until it is the frame turns by a
degree every three seconds, which is 0.06 m/s^2 more of gravity leaking sideways every
second. `live_ok` says from when the frame can be used: always with `device_motion`,
otherwise once there have been GYRO_STILL_MIN still seconds.

`load` builds what is missing the first time a recording is asked for (`build`).
"""

import argparse
from pathlib import Path

import numpy as np
from scipy import ndimage, signal

from common import parallel, paths
from common.dsp import band_prominence, integrate_gyro, line_prominence, quat_rotate, spectrogram_db
from common.recording import Recording
from features import spectrogram

DT = 1.0
FS = 16000  # audio sample rate used throughout
IMU_FS = 100

# door chimes (exploration/tones.py): partials, and how present a partial must be
CHIME_PARTIALS = {"open": (2200.0, 4400.0, 6600.0), "close": (3520.0, 5280.0, 7040.0)}
CHIME_DB = 12.0  # a partial counts if it is this far above the neighbouring spectrum
CHIME_MIN_PARTIALS = 2
# ... unless a tone an octave below is sounding: a 1100 Hz tone's even harmonics land on all
# three door-open partials (on one ride, a short tone while braking into a stop). The chime
# itself has nothing at the odd ones. A frame doesn't count if both of these are present.
CHIME_VETO = {"open": (1100.0, 3300.0), "close": ()}
# The door-close chime's partials are the 2nd to 4th harmonics of 1760 Hz, and it sounds
# that fundamental too; a train's horn (approaching a platform) has harmonics that land on
# 3520 and 5280 but nothing at 1760. A frame counts only if the fundamental is present too
# (a little: it is often weaker than the partials). Labelled rides: no false close chime
# before boarding, against 76 s of them without this.
CHIME_FUNDAMENTAL = {"open": None, "close": 1760.0}
CHIME_FUNDAMENTAL_DB = 6.0
CHIME_NWIN, CHIME_HOP = 1024, 256  # 64 ms window, 16 ms hop

TONE_NWIN, TONE_NFFT, TONE_HOP = 4096, 8192, 4000  # 0.26 s window, ~2 Hz bins, 4 per second
TONE_FMAX = 2400.0
TONE_BG_HZ = 160.0
TONE_POOL_BINS = 3  # +-6 Hz: the tone moves up to ~16 Hz within a second

ACC_NWIN, ACC_NFFT = 512, 2048  # 5.12 s window, 0.05 Hz bins
ACC_BG_HZ = 3.0
ACC_POOL_BINS = 2

# uniform_imu's low-pass, as the Android app's Resampler.kt has it
LP_FAST_HZ = 150.0  # samples that come at least this fast are filtered
LP_HALF = 0.08  # s, its reach to either side
LP_CUTOFF = 45.0  # Hz, where it is down to half: nearly nothing left above 60
LP_RECENT = 16  # samples the rate is judged from
LP_GAP = 0.02  # s: with samples further apart than this in reach, not filtered

RUMBLE_BAND = (20.0, 70.0)  # below the pitch of voices
NEWEST = "sway_cov_live"  # a cache without this array was written by older code: rebuilt (_needs)
FRAMES_VERSION = 8  # bump when an existing cached array's definition changes (_needs)
G = 9.80665
SWAY_BAND = (0.5, 1.5)  # Hz: lateral carbody sway band (accel in gyro frame, perpendicular to track)
ROLL_BAND = (1.0, 3.0)  # Hz: carbody roll band (gyro rate in gyro frame, rotation axis along track)
GYRO_LP_HZ = 10.0  # low-pass cutoff (Hz) for gyro_ac_rms: rejects 20-40 Hz surface rocking resonances
GYRO_QUIET = 0.3  # the gyro's bias is its median over this share of the seconds, those it turned least in
GYRO_STILL = 0.02  # still_bias: a second with less rotation than this (rad/s rms) shows the bias
GYRO_STILL_MIN = 10  # ... and after this many of them the bias is known well enough to use the frame
LIVE_QUIET_RMS = 0.05  # live_gyro_rate: rad/s rms of device_motion["rot"] below which a second is quiet
LIVE_BIAS_INIT = 5  # ... quiet seconds collected for initial / re-anchored median bias
LIVE_BIAS_JUMP = 4e-4  # ... ignore a step larger than this (rad/s): false OS recalibration plateau
LIVE_BIAS_SLEW = 3e-6  # ... max change per quiet second (rad/s): follows thermal drift, damps noise
LIVE_REANCHOR_AC = 0.01  # ... raw gyro AC rms (rad/s) below which raw g agreeing with b_os verifies true bias
VIB_BAND = (2.0, 10.0)


def aligned_audio(rec: Recording) -> np.ndarray:
    """Audio with sample k at recording time k / FS (front padded / trimmed)."""
    t_first, x = rec.audio(FS)
    x = np.asarray(x)
    shift = int(round(t_first * FS))
    if shift > 0:
        return np.r_[np.zeros(shift, np.float32), x]
    return x[-shift:] if shift < 0 else x


def uniform_imu(t, x):
    """Resample onto a uniform IMU_FS grid starting at t = 0 (edges held): linearly between
    samples, but where they come at LP_FAST_HZ or more (an Android phone's) through a low-pass,
    so that what is above IMU_FS / 2 isn't folded onto the frequencies read here."""
    grid = np.arange(0, t[-1], 1 / IMU_FS)
    out = np.stack([np.interp(grid, t, x[:, i]) for i in range(x.shape[1])], axis=1)
    _low_pass_fast(grid, np.asarray(t), np.asarray(x), out)
    return out


def _low_pass_fast(grid, t, x, out):
    """Overwrite `out` at the points of `grid` where the samples are fast, and cover the
    filter's reach without a gap: a windowed sinc over them, each weighed by the time around it
    (they needn't be evenly spaced). The Android app does the same (Resampler.kt)."""
    if len(t) < LP_RECENT:
        return
    end = np.searchsorted(t, grid + LP_HALF)  # the first sample at or beyond the reach
    first = np.searchsorted(t, grid - LP_HALF)
    last = np.minimum(end, len(t) - 1)
    span = t[last] - t[np.maximum(last - LP_RECENT + 1, 0)]
    gaps = np.r_[0, np.cumsum(np.diff(t) > LP_GAP)]  # up to each sample
    ok = ((end < len(t)) & (last >= LP_RECENT - 1) & (span > 0) & (span * LP_FAST_HZ <= LP_RECENT - 1)
          & (t[np.minimum(first, last)] - (grid - LP_HALF) <= LP_GAP) & (gaps[last] == gaps[np.minimum(first, last)]))
    around = np.r_[t[1:], t[-1]] - np.r_[t[0], t[:-1]]
    for at in np.array_split(np.flatnonzero(ok), ok.sum() // 20_000 + 1):
        if not len(at):
            continue
        k = first[at, None] + np.arange((end - first)[at].max())
        d = t[np.minimum(k, len(t) - 1)] - grid[at, None]
        w = np.sinc(2 * LP_CUTOFF * d) * (0.5 + 0.5 * np.cos(np.pi * d / LP_HALF)) * (k < end[at, None])
        k = np.minimum(k, len(t) - 1)
        w *= around[k]
        out[at] = np.einsum("ij,ijk->ik", w, x[k]) / w.sum(axis=1, keepdims=True)


def per_second(values, per_s, T, how=np.mean):
    """Reduce an array with `per_s` leading entries per second to T frames."""
    n = T * per_s
    v = values[:n]
    if len(v) < n:
        v = np.r_[v, np.repeat(v[-1:], n - len(v), axis=0)]
    return how(v.reshape(T, per_s, *v.shape[1:]), axis=1)


def gyro_ac_rms(g: np.ndarray, T: int) -> np.ndarray:
    """[T] log10 of the per-second low-pass AC gyroscope RMS (rad/s): causal 4th-order
    Butterworth low-pass at GYRO_LP_HZ (rejecting 20-40 Hz surface rocking resonances while
    preserving hand motion, initialized on g[0] to avoid DC startup transient), then
    subtracting each second's 3-axis mean to remove hardware DC gyro bias and steady
    train-curve yaw."""
    g64 = np.asarray(g, dtype=np.float64)
    sos = signal.butter(4, GYRO_LP_HZ, btype="low", fs=IMU_FS, output="sos")
    gf = signal.sosfilt(sos, g64 - g64[:1], axis=0)
    var = per_second(gf, IMU_FS, T, how=np.var).sum(axis=1)
    return (0.5 * np.log10(var + 1e-12)).astype(np.float32)


def band_db(x, fs, band, T, chunk_s: int = 60):
    sos = signal.butter(4, band, btype="band", fs=fs, output="sos")
    zi = np.zeros((sos.shape[0], 2), dtype=np.float64)
    n_have = min(len(x), T * fs)
    mean_p = np.empty(T, dtype=np.float64)
    last_y = 0.0
    step = chunk_s * fs
    s = 0
    for pos in range(0, n_have, step):
        y, zi = signal.sosfilt(sos, x[pos:min(pos + step, n_have)], zi=zi)  # causal
        y *= y
        last_y = float(y[-1])
        full = len(y) // fs
        if full:
            mean_p[s:s + full] = y[:full * fs].reshape(full, fs).mean(axis=1)
            s += full
        rem = len(y) - full * fs
        if rem:
            mean_p[s] = (float(y[full * fs:].sum()) + (fs - rem) * last_y) / fs
            s += 1
    if s < T:
        mean_p[s:] = last_y
    return 10 * np.log10(mean_p + 1e-16)


def whole_bias(g: np.ndarray) -> np.ndarray:
    """[3] the gyro's bias: the median of its samples `g` over the recording's quietest seconds."""
    energy = per_second((g**2).sum(axis=1), IMU_FS, len(g) // IMU_FS)
    quiet = np.repeat(energy <= np.quantile(energy, GYRO_QUIET), IMU_FS)
    return np.median(g[:len(quiet)][quiet], axis=0)


def still_bias(g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """([len(g), 3] the gyro's bias as known at each sample: the median over the still
    seconds (GYRO_STILL) before the one the sample is in, 0 until there has been one;
    [seconds] how many still seconds there had been before each)."""
    n = len(g) // IMU_FS
    sec = g[:n * IMU_FS].reshape(n, IMU_FS, 3)
    still = np.sqrt((sec**2).sum(axis=2).mean(axis=1)) < GYRO_STILL
    med = np.median(sec, axis=1)
    still_meds = med[still]
    cnt = np.cumsum(still)
    bias = np.zeros((n + 1, 3))
    for t in range(1, n + 1):
        bias[t] = np.median(still_meds[:cnt[t - 1]], axis=0) if still[t - 1] else bias[t - 1]
    return np.repeat(bias, IMU_FS, axis=0)[:len(g)], np.r_[0, cnt]


def live_gyro_rate(g: np.ndarray, rot: np.ndarray) -> np.ndarray:
    """[min(len(g), len(rot)), 3] causal bias-corrected rotation rate (rad/s) from raw gyro
    `g` and OS-calibrated `device_motion["rot"]`, both uniform at IMU_FS.

    Integrates raw `g` minus a causally tracked estimate of the OS's implied bias (g - rot):
      - Using raw `g` avoids OS smoothing/timestamp lag during sharp handling knocks and
        discrete OS recalibration plateaus that otherwise tilt the gyro frame.
      - Requiring two consecutive quiet seconds (RMS of `rot` < LIVE_QUIET_RMS) skips
        post-handling filter tails and startup edge clamping at t = 0.
      - Updates are capped at LIVE_BIAS_SLEW per quiet second and gated by LIVE_BIAS_JUMP,
        following slow thermal drift while rejecting discrete OS bias steps.
      - Initializes from the component-wise median of the first LIVE_BIAS_INIT quiet seconds
        so a single transient startup reading cannot lock out the jump gate, falling back to
        `rot` until initialized; updates take effect on the following second so every sample
        depends strictly on completed past seconds.
      - Re-anchors across LIVE_BIAS_JUMP (recovering from stale OS startup bias or fast
        warm-up drift) only when LIVE_BIAS_INIT mutually consistent quiet seconds are
        self-verified: low raw gyro AC RMS (< LIVE_REANCHOR_AC, resting) and raw gyro mean
        agreeing with OS bias (|mean(rot)| < LIVE_BIAS_JUMP). A false mid-ride OS bias
        plateau > LIVE_BIAS_JUMP on a still phone produces |mean(rot)| > LIVE_BIAS_JUMP and
        cannot trigger a re-anchor.
    """
    n = min(len(g), len(rot))
    ns = n // IMU_FS
    out = rot[:n].copy()
    if ns < 2:
        return out
    g_s = g[:ns * IMU_FS].reshape(ns, IMU_FS, 3)
    r_s = rot[:ns * IMU_FS].reshape(ns, IMU_FS, 3)
    g_m = g_s.mean(axis=1)
    r_m = r_s.mean(axis=1)
    b_os = g_m - r_m
    q1 = np.sqrt((r_s**2).sum(axis=2).mean(axis=1)) < LIVE_QUIET_RMS
    quiet = np.zeros(ns, bool)
    quiet[1:] = q1[1:] & q1[:-1]
    g_ac = np.sqrt(g_s.var(axis=1).sum(axis=1))
    verified = quiet & (g_ac < LIVE_REANCHOR_AC) & (np.linalg.norm(r_m, axis=1) < LIVE_BIAS_JUMP)

    cur = None
    init_buf: list[np.ndarray] = []
    reanchor_buf: list[np.ndarray] = []
    for t in range(ns):
        if cur is not None:
            out[t * IMU_FS:(t + 1) * IMU_FS] = g_s[t] - cur
        if quiet[t]:
            if cur is None:
                init_buf.append(b_os[t])
                if len(init_buf) >= LIVE_BIAS_INIT:
                    cur = np.median(init_buf, axis=0)
            else:
                diff = b_os[t] - cur
                if float(np.linalg.norm(diff)) <= LIVE_BIAS_JUMP:
                    cur = cur + np.clip(diff, -LIVE_BIAS_SLEW, LIVE_BIAS_SLEW)
                    reanchor_buf.clear()
                elif verified[t]:
                    if reanchor_buf and float(np.linalg.norm(b_os[t] - reanchor_buf[0])) > LIVE_BIAS_JUMP:
                        reanchor_buf = [b_os[t]]
                    else:
                        reanchor_buf.append(b_os[t])
                    if len(reanchor_buf) >= LIVE_BIAS_INIT:
                        cur = np.median(reanchor_buf, axis=0)
                        reanchor_buf.clear()
    if cur is not None and ns * IMU_FS < n:
        out[ns * IMU_FS:n] = g[ns * IMU_FS:n] - cur
    return out


def gyro_frame(a: np.ndarray, rate: np.ndarray, T: int) -> tuple[np.ndarray, np.ndarray]:
    """([T, 3] per-second mean of the accelerometer's readings `a` turned into the gyro frame,
    [T, 4] the phone's attitude in it at each second's middle), from uniform IMU_FS samples
    of the accelerometer and of the rotation rate (`rate`, rad/s, its bias taken out)."""
    n = min(len(a), len(rate))
    q = integrate_gyro(rate[:n], IMU_FS)
    mid = np.minimum(np.arange(T) * IMU_FS + IMU_FS // 2, n - 1)
    return per_second(quat_rotate(q, a[:n]), IMU_FS, T), q[mid]


def vibration_covs(a_frame: np.ndarray, g_frame: np.ndarray, T: int) -> tuple[np.ndarray, np.ndarray]:
    """([T, 3, 3] per-second covariance of causal 0.5-1.5 Hz acceleration in (m/s^2)^2,
    [T, 3, 3] per-second covariance of causal 1.0-3.0 Hz rotation rate in (rad/s)^2),
    from uniform IMU_FS samples already rotated into the gyro frame."""
    sos_sway = signal.butter(2, SWAY_BAND, btype="bandpass", fs=IMU_FS, output="sos")
    sos_roll = signal.butter(2, ROLL_BAND, btype="bandpass", fs=IMU_FS, output="sos")
    a_sw = signal.sosfilt(sos_sway, a_frame - a_frame[:1], axis=0) * G
    g_rl = signal.sosfilt(sos_roll, g_frame, axis=0)
    n_need = T * IMU_FS
    if len(a_sw) < n_need:
        pad = n_need - len(a_sw)
        a_sw = np.r_[a_sw, np.repeat(a_sw[-1:], pad, axis=0)]
        g_rl = np.r_[g_rl, np.repeat(g_rl[-1:], pad, axis=0)]
    a_s = a_sw[:n_need].reshape(T, IMU_FS, 3)
    g_s = g_rl[:n_need].reshape(T, IMU_FS, 3)
    sway_cov = (np.einsum("tki,tkj->tij", a_s, a_s) / IMU_FS).astype(np.float32)
    roll_cov = (np.einsum("tki,tkj->tij", g_s, g_s) / IMU_FS).astype(np.float32)
    return sway_cov, roll_cov


def _gyro_frame_all(a: np.ndarray, rate: np.ndarray, T: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = min(len(a), len(rate))
    q = integrate_gyro(rate[:n], IMU_FS)
    a_fr = quat_rotate(q, a[:n])
    g_fr = quat_rotate(q, rate[:n])
    mid = np.minimum(np.arange(T) * IMU_FS + IMU_FS // 2, n - 1)
    sway_cov, roll_cov = vibration_covs(a_fr, g_fr, T)
    return per_second(a_fr, IMU_FS, T), q[mid], sway_cov, roll_cov


def _extract_audio(x: np.ndarray, T: int) -> dict:
    out = {}

    n_chime = max(0, (len(x) - CHIME_NWIN) // CHIME_HOP + 1)
    counts = np.zeros(T, np.int64)
    hits = {name: np.zeros(T, np.int64) for name in CHIME_PARTIALS}
    chunk_chime = 4096  # ~65 s (~35 MB scratch instead of ~2.5 GB for a full recording)
    for i0 in range(0, n_chime, chunk_chime):
        i1 = min(i0 + chunk_chime, n_chime)
        seg = x[i0 * CHIME_HOP:(i1 - 1) * CHIME_HOP + CHIME_NWIN]
        f, db = spectrogram_db(seg, FS, CHIME_NWIN, CHIME_HOP)
        frame_of = ((np.arange(i0, i1) * CHIME_HOP + CHIME_NWIN / 2) / FS).astype(int)
        counts += np.bincount(frame_of, minlength=T)[:T]
        for name, partials in CHIME_PARTIALS.items():
            prom = np.array([band_prominence(db, f, fc) for fc in partials])
            on = (prom > CHIME_DB).sum(axis=0) >= CHIME_MIN_PARTIALS
            if CHIME_VETO[name] and on.any():
                hit = np.flatnonzero(on)
                sub = db[:, hit]
                on[hit] &= ~np.all([band_prominence(sub, f, fc) > CHIME_DB for fc in CHIME_VETO[name]], axis=0)
            if CHIME_FUNDAMENTAL[name] and on.any():
                hit = np.flatnonzero(on)
                on[hit] &= band_prominence(db[:, hit], f, CHIME_FUNDAMENTAL[name]) > CHIME_FUNDAMENTAL_DB
            hits[name] += np.bincount(frame_of[on], minlength=T)[:T]
    for name in CHIME_PARTIALS:
        out[f"{name}_chime"] = (hits[name] / np.maximum(counts, 1)).astype(np.float32)

    sub_per_s = FS // TONE_HOP
    n_tone = max(0, (len(x) - TONE_NWIN) // TONE_HOP + 1)
    n_need = T * sub_per_s
    n_use = min(n_tone, n_need)
    f_all = np.fft.rfftfreq(TONE_NFFT, 1.0 / FS)
    keep = f_all <= TONE_FMAX
    tone_f = f_all[keep]
    tone_spec = np.empty((T, len(tone_f)), dtype=np.float16)
    chunk_tone = 64 * sub_per_s  # 64 s
    for i0 in range(0, n_use, chunk_tone):
        i1 = min(i0 + chunk_tone, n_use)
        seg = x[i0 * TONE_HOP:(i1 - 1) * TONE_HOP + TONE_NWIN]
        f, db = spectrogram_db(seg, FS, TONE_NWIN, TONE_HOP, TONE_NFFT)
        tone_f = f[keep]
        prom = line_prominence(db[keep], tone_f, TONE_BG_HZ)
        prom = ndimage.maximum_filter1d(prom, 2 * TONE_POOL_BINS + 1, axis=0)
        pT = prom.T
        if i1 == n_use and n_use < n_need:
            pT = np.r_[pT, np.repeat(pT[-1:], n_need - n_use, axis=0)]
        s0 = i0 // sub_per_s
        s1 = s0 + len(pT) // sub_per_s
        tone_spec[s0:s1] = pT.reshape(s1 - s0, sub_per_s, len(tone_f)).mean(axis=1).astype(np.float16)
    out["tone_spec"] = tone_spec
    out["tone_f"] = tone_f
    out["rumble_db"] = band_db(x, FS, RUMBLE_BAND, T).astype(np.float32)
    return out


def _extract_imu(rec: Recording, T: int) -> dict:
    out = {}
    ta, a = rec.accel
    tg, g = rec.gyro
    a, g = uniform_imu(ta, a), uniform_imu(tg, g)
    rec.__dict__.pop("accel", None)
    rec.__dict__.pop("gyro", None)
    mag = np.linalg.norm(a, axis=1)
    # 5.12 s windows centred on each frame's middle
    pad = ACC_NWIN // 2 - IMU_FS // 2
    end_pad = max(ACC_NWIN, T * IMU_FS - len(mag) + ACC_NWIN)
    f, db = spectrogram_db(np.r_[np.full(pad, mag[0]), mag - 0, np.full(end_pad, mag[-1])] - mag.mean(),
                           IMU_FS, ACC_NWIN, IMU_FS, ACC_NFFT)
    prom = line_prominence(db, f, ACC_BG_HZ)
    prom = ndimage.maximum_filter1d(prom, 2 * ACC_POOL_BINS + 1, axis=0)
    out["accel_spec"] = prom.T[:T].astype(np.float16)
    out["accel_f"] = f
    out["vib_db"] = band_db(mag, IMU_FS, VIB_BAND, T).astype(np.float32)
    out["gyro_rms"] = gyro_ac_rms(g, T)
    out["acc_mean"] = per_second(a, IMU_FS, T).astype(np.float32)
    out["gyro_mean"] = per_second(g, IMU_FS, T).astype(np.float32)
    acc_frame, frame_q, sway_cov_frame, roll_cov_frame = _gyro_frame_all(a, g - whole_bias(g), T)
    out["acc_frame"], out["frame_q"] = acc_frame.astype(np.float32), frame_q.astype(np.float32)
    out["sway_cov_frame"], out["roll_cov_frame"] = sway_cov_frame, roll_cov_frame
    if rec.has("device_motion"):
        rot = uniform_imu(rec.device_motion["t"], rec.device_motion["rot"])
        live, ok = live_gyro_rate(g, rot), np.ones(T, bool)
    else:
        bias, n_still = still_bias(g)
        live = g - bias
        ok = np.r_[n_still, np.repeat(n_still[-1:], T)][:T] >= GYRO_STILL_MIN
    acc_live, live_q, sway_cov_live, roll_cov_live = _gyro_frame_all(a, live, T)
    out["acc_live"], out["live_q"], out["live_ok"] = acc_live.astype(np.float32), live_q.astype(np.float32), ok
    out["sway_cov_live"], out["roll_cov_live"] = sway_cov_live, roll_cov_live
    # optional sensors (newer recordings); absent keys = sensor not recorded
    centres = np.arange(T) + 0.5
    if rec.has("device_motion"):
        dm = rec.device_motion
        i = np.clip(np.searchsorted(dm["t"], centres), 0, len(dm["t"]) - 1)  # the sample at each second's middle
        q = dm["q"][i] / np.linalg.norm(dm["q"][i], axis=1, keepdims=True)
        # store the rotation phone -> world (x magnetic north, y west, z up): whichever sense
        # of iOS's quaternion sends the measured gravity straight down
        down = quat_rotate(q, dm["gravity"][i])[:, 2].mean()
        if down > quat_rotate(q * [-1, -1, -1, 1], dm["gravity"][i])[:, 2].mean():
            q = q * [-1, -1, -1, 1]
        out["att_q"] = q.astype(np.float32)
        out["mag_accuracy"] = np.rint(dm["mag_accuracy"][i]).astype(np.int8)
        rec.__dict__.pop("device_motion", None)
    return out


def extract(rec: Recording, x: np.ndarray | None = None) -> dict:
    """x: the recording's aligned_audio(), if already decoded."""
    T = int(rec.duration // DT)
    out = _extract_audio(aligned_audio(rec) if x is None else x, T)
    out.update(_extract_imu(rec, T))
    for k, v in out.items():
        assert k.endswith("_f") or len(v) == T, (k, v.shape, T)
    return out


def path(rid: str) -> Path:
    return paths.derived("features", f"{rid}.frames.npz")


def build(rid: str, recompute: bool = False) -> None:
    """Write what is drawn from the recording itself, where it isn't there yet: its frames
    (when missing, or `recompute`) and the viewer's audio spectrogram (spectrogram.py; also
    when drawn with other settings). The audio is decoded once for both, and freed before
    the IMU streams are loaded."""
    need_frames, need_spec = _needs(rid, recompute)
    if not (need_frames or need_spec):
        return
    rec = Recording(rid)
    x = aligned_audio(rec)
    if need_spec:
        spectrogram.write(rid, x, FS)
    if need_frames:
        T = int(rec.duration // DT)
        out = _extract_audio(x, T)
        del x
        out.update(_extract_imu(rec, T))
        for k, v in out.items():
            assert k.endswith("_f") or len(v) == T, (k, v.shape, T)
        np.savez_compressed(path(rid), **out, _version=np.int32(FRAMES_VERSION))


def _needs(rid: str, recompute: bool) -> tuple[bool, bool]:
    """Whether `build` has to write the frames (missing, or cached before the newest
    measurement here existed), and the spectrogram."""
    if recompute or not path(rid).exists():
        stale = True
    else:
        with np.load(path(rid)) as z:
            keys = set(z.files)
            ver = int(z["_version"]) if "_version" in keys else 0
        stale = (ver != FRAMES_VERSION or NEWEST not in keys
                 or ("att_q" in keys and "mag_accuracy" not in keys) or "baro_alt" in keys)
    return stale, recompute or not spectrogram.current(rid)


def build_all(ids, recompute: bool = False, jobs: int = 1) -> None:
    """`build` each recording that needs it, `jobs` at a time in worker processes (1: here,
    one after the other). Each worker holds one recording's decoded audio at a time."""
    todo = [rid for rid in ids if any(_needs(rid, recompute))]
    if not todo:
        return
    jobs = min(jobs, len(todo))
    print(f"building features of {len(todo)} recording(s)" + (f", {jobs} at a time" if jobs > 1 else ""),
          flush=True)
    if jobs == 1:
        for rid in todo:
            build(rid, recompute)
            print(f"  {rid}", flush=True)
        return
    with parallel.pool(jobs) as ex:
        for rid, _ in zip(todo, ex.map(build, todo, [recompute] * len(todo))):
            print(f"  {rid}", flush=True)


def load(rid: str, check: bool = True, exclude: tuple[str, ...] = ()) -> dict:
    """A recording's frames, built first if they (or its spectrogram) aren't there yet."""
    if check:
        build(rid)
    skip = set(exclude) | {"_version"}
    with np.load(path(rid)) as z:
        return {k: z[k] for k in z.files if k not in skip}


def load_array(rid: str, key: str) -> np.ndarray:
    """Load one array from a recording's cached frames."""
    with np.load(path(rid)) as z:
        return z[key]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*", help="recordings to rebuild (default: every recording)")
    ap.add_argument("--jobs", type=int, default=parallel.default_jobs(),
                    help="recordings built at once (default: one per core); 1 builds them here, without workers")
    args = ap.parse_args()
    if args.jobs < 1:
        raise SystemExit("--jobs: at least 1")
    ids = args.ids or paths.recording_ids()
    build_all(ids, recompute=True, jobs=args.jobs)
    for rid in ids:
        print(rid, {k: v.shape for k, v in load(rid).items()})


if __name__ == "__main__":
    main()
