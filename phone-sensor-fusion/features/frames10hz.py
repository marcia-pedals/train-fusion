"""10 Hz causal feature extractor for stop-event timing (wheel stop, door chimes, wheel start).

Frame k covers recording time [k * 0.1, (k + 1) * 0.1) s. Every array except `acc_frame`
and `sway_db_frame` (the offline whole-bias gyro frame, used only by the full-ride smoother)
is strictly causal: bin k depends only on audio/IMU samples at time <= (k + 1) * 0.1 s.

Cached per recording in `data/phone-sensor-fusion/features10hz/<id>.npz`:

  open_p1, open_p2 [T10]    max and 2nd-max prominence (dB) of door-open partials (2200,
                            4400, 6600 Hz) over STFT hops ending in bin k (0 if vetoed)
  open_frac [T10]           fraction of STFT hops in bin k passing the 2-partial + veto test
  close_p1, close_p2 [T10]  max and 2nd-max prominence (dB) of door-close partials (3520,
                            5280, 7040 Hz) over STFT hops ending in bin k
  close_fund [T10]          max prominence (dB) of the 1760 Hz close-chime fundamental
  close_frac [T10]          fraction of STFT hops in bin k passing 2-partial + fundamental
  rumble_db [T10]           20-70 Hz audio power (dB), causal Butterworth bandpass
  acc_live [T10, 3]         mean specific force (g) in the causal gyro frame
  acc_frame [T10, 3]        mean specific force (g) in the offline whole-bias gyro frame
  vib_db [T10]              2-10 Hz |accel| power (dB), causal Butterworth bandpass
  sway_db_live [T10]        0.5-1.5 Hz gyro-frame accel power (dB of (m/s^2)^2), causal
  sway_db_frame [T10]       same in the offline gyro frame (for the full-ride smoother)
  gyro_rms [T10]            log10 of causal 0.5 s low-pass AC gyro RMS (rad/s)

    python -m features.frames10hz [recording-id ...] [--jobs N]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy import signal

from common import parallel, paths
from common.dsp import band_prominence, integrate_gyro, quat_rotate, spectrogram_db
from common.recording import Recording
from features import frames

DT = 0.1
HZ = 10
FS = frames.FS
IMU_FS = frames.IMU_FS
SAMPLES_AUD = FS // HZ      # 1600 audio samples per 0.1 s bin
SAMPLES_IMU = IMU_FS // HZ  # 10 IMU samples per 0.1 s bin
GYRO_WIN_S = 0.5            # causal rolling window (s) for 10 Hz gyro AC RMS
VERSION = 1


def _band_db_10hz(x: np.ndarray, fs: int, band: tuple[float, float], T10: int, chunk_s: int = 60) -> np.ndarray:
    """Causal 4th-order Butterworth bandpass power per 0.1 s bin (dB)."""
    sos = signal.butter(4, band, btype="band", fs=fs, output="sos")
    zi = np.zeros((sos.shape[0], 2), dtype=np.float64)
    per_bin = fs // HZ
    n_have = min(len(x), T10 * per_bin)
    mean_p = np.empty(T10, dtype=np.float64)
    last_y = 0.0
    step = chunk_s * fs
    b = 0
    for pos in range(0, n_have, step):
        y, zi = signal.sosfilt(sos, x[pos:min(pos + step, n_have)], zi=zi)
        y *= y
        last_y = float(y[-1])
        full = len(y) // per_bin
        if full:
            mean_p[b:b + full] = y[:full * per_bin].reshape(full, per_bin).mean(axis=1)
            b += full
        rem = len(y) - full * per_bin
        if rem and b < T10:
            mean_p[b] = (float(y[full * per_bin:].sum()) + (per_bin - rem) * last_y) / per_bin
            b += 1
    if b < T10:
        mean_p[b:] = last_y
    return (10.0 * np.log10(mean_p + 1e-16)).astype(np.float32)


def _gyro_ac_rms_10hz(g: np.ndarray, T10: int) -> np.ndarray:
    """[T10] log10 of causal GYRO_WIN_S low-pass AC gyro RMS (rad/s) ending at each 0.1 s bin."""
    g64 = np.asarray(g, dtype=np.float64)
    sos = signal.butter(4, frames.GYRO_LP_HZ, btype="low", fs=IMU_FS, output="sos")
    gf = signal.sosfilt(sos, g64 - g64[:1], axis=0)
    n_need = T10 * SAMPLES_IMU
    if len(gf) < n_need:
        gf = np.r_[gf, np.repeat(gf[-1:], n_need - len(gf), axis=0)]
    gf = gf[:n_need]
    # Prefix sums of gf and gf^2 for O(1) causal rolling variance over W samples
    W = int(round(GYRO_WIN_S * IMU_FS))
    cs = np.vstack([np.zeros((1, 3)), np.cumsum(gf, axis=0)])
    cs2 = np.vstack([np.zeros((1, 3)), np.cumsum(gf * gf, axis=0)])
    ends = np.arange(1, T10 + 1) * SAMPLES_IMU
    starts = np.maximum(0, ends - W)
    cnt = (ends - starts)[:, None].astype(np.float64)
    mean = (cs[ends] - cs[starts]) / cnt
    var = np.maximum((cs2[ends] - cs2[starts]) / cnt - mean * mean, 0.0).sum(axis=1)
    return (0.5 * np.log10(var + 1e-12)).astype(np.float32)


def _sway_db_10hz(a_fr: np.ndarray, T10: int) -> np.ndarray:
    """[T10] causal 0.5-1.5 Hz acceleration power in dB of (m/s^2)^2 per 0.1 s bin."""
    sos = signal.butter(2, frames.SWAY_BAND, btype="bandpass", fs=IMU_FS, output="sos")
    a_sw = signal.sosfilt(sos, a_fr - a_fr[:1], axis=0) * frames.G
    n_need = T10 * SAMPLES_IMU
    if len(a_sw) < n_need:
        a_sw = np.r_[a_sw, np.repeat(a_sw[-1:], n_need - len(a_sw), axis=0)]
    p = (a_sw[:n_need] ** 2).sum(axis=1).reshape(T10, SAMPLES_IMU).mean(axis=1)
    return (10.0 * np.log10(np.maximum(p, 1e-12))).astype(np.float32)


def _bin_10hz_mean(arr: np.ndarray, T10: int) -> np.ndarray:
    n_need = T10 * SAMPLES_IMU
    v = arr[:n_need]
    if len(v) < n_need:
        v = np.r_[v, np.repeat(v[-1:], n_need - len(v), axis=0)]
    return v.reshape(T10, SAMPLES_IMU, *v.shape[1:]).mean(axis=1).astype(np.float32)


def _extract_audio_10hz(x: np.ndarray, T10: int) -> dict[str, np.ndarray]:
    n_chime = max(0, (len(x) - frames.CHIME_NWIN) // frames.CHIME_HOP + 1)
    counts = np.zeros(T10, np.int32)
    open_hits = np.zeros(T10, np.int32)
    close_hits = np.zeros(T10, np.int32)
    open_p1 = np.full(T10, -1e9, np.float32)
    open_p2 = np.full(T10, -1e9, np.float32)
    close_p1 = np.full(T10, -1e9, np.float32)
    close_p2 = np.full(T10, -1e9, np.float32)
    close_fund = np.full(T10, -1e9, np.float32)

    chunk_chime = 4096
    for i0 in range(0, n_chime, chunk_chime):
        i1 = min(i0 + chunk_chime, n_chime)
        seg = x[i0 * frames.CHIME_HOP:(i1 - 1) * frames.CHIME_HOP + frames.CHIME_NWIN]
        f, db = spectrogram_db(seg, FS, frames.CHIME_NWIN, frames.CHIME_HOP)
        # Strictly causal binning: assign STFT hop by its window END time (<= (k + 1) * 0.1 s)
        end_t = (np.arange(i0, i1) * frames.CHIME_HOP + frames.CHIME_NWIN) / FS
        bins = (end_t * HZ).astype(np.int64)
        valid = bins < T10
        if not np.any(valid):
            continue
        if not np.all(valid):
            bins = bins[valid]
            db = db[:, valid]
        counts += np.bincount(bins, minlength=T10)[:T10]

        op = np.array([band_prominence(db, f, fc) for fc in frames.CHIME_PARTIALS["open"]], dtype=np.float32)
        op_on = (op > frames.CHIME_DB).sum(axis=0) >= frames.CHIME_MIN_PARTIALS
        if frames.CHIME_VETO["open"]:
            veto = np.all([band_prominence(db, f, fc) > frames.CHIME_DB for fc in frames.CHIME_VETO["open"]], axis=0)
            if np.any(veto):
                op[:, veto] = 0.0
                op_on &= ~veto
        op_s = np.sort(op, axis=0)
        np.maximum.at(open_p1, bins, op_s[-1])
        np.maximum.at(open_p2, bins, op_s[-2])
        open_hits += np.bincount(bins[op_on], minlength=T10)[:T10]

        cl = np.array([band_prominence(db, f, fc) for fc in frames.CHIME_PARTIALS["close"]], dtype=np.float32)
        cf = band_prominence(db, f, frames.CHIME_FUNDAMENTAL["close"]).astype(np.float32)
        cl_on = ((cl > frames.CHIME_DB).sum(axis=0) >= frames.CHIME_MIN_PARTIALS) & (cf > frames.CHIME_FUNDAMENTAL_DB)
        cl_s = np.sort(cl, axis=0)
        np.maximum.at(close_p1, bins, cl_s[-1])
        np.maximum.at(close_p2, bins, cl_s[-2])
        np.maximum.at(close_fund, bins, cf)
        close_hits += np.bincount(bins[cl_on], minlength=T10)[:T10]

    empty = counts == 0
    for arr in (open_p1, open_p2, close_p1, close_p2, close_fund):
        arr[empty] = 0.0
    denom = np.maximum(counts, 1)
    return {
        "open_p1": open_p1,
        "open_p2": open_p2,
        "open_frac": (open_hits / denom).astype(np.float32),
        "close_p1": close_p1,
        "close_p2": close_p2,
        "close_fund": close_fund,
        "close_frac": (close_hits / denom).astype(np.float32),
        "rumble_db": _band_db_10hz(x, FS, frames.RUMBLE_BAND, T10),
    }


def _extract_imu_10hz(rec: Recording, T10: int) -> dict[str, np.ndarray]:
    ta, a = rec.accel
    tg, g = rec.gyro
    a, g = frames.uniform_imu(ta, a), frames.uniform_imu(tg, g)
    rec.__dict__.pop("accel", None)
    rec.__dict__.pop("gyro", None)
    mag = np.linalg.norm(a, axis=1)

    # Offline gyro frame (whole_bias)
    n_off = min(len(a), len(g))
    q_off = integrate_gyro(g[:n_off] - frames.whole_bias(g[:n_off]), IMU_FS)
    a_fr_off = quat_rotate(q_off, a[:n_off])

    # Causal gyro frame (exact same rate as features/frames.py)
    if rec.has("device_motion"):
        rot = frames.uniform_imu(rec.device_motion["t"], rec.device_motion["rot"])
        rec.__dict__.pop("device_motion", None)
        live = frames.live_gyro_rate(g, rot)
    else:
        bias, _ = frames.still_bias(g)
        live = g - bias
    n_live = min(len(a), len(live))
    q_live = integrate_gyro(live[:n_live], IMU_FS)
    a_fr_live = quat_rotate(q_live, a[:n_live])

    return {
        "acc_live": _bin_10hz_mean(a_fr_live, T10),
        "acc_frame": _bin_10hz_mean(a_fr_off, T10),
        "vib_db": _band_db_10hz(mag - mag[0], IMU_FS, frames.VIB_BAND, T10),
        "sway_db_live": _sway_db_10hz(a_fr_live, T10),
        "sway_db_frame": _sway_db_10hz(a_fr_off, T10),
        "gyro_rms": _gyro_ac_rms_10hz(g, T10),
    }


def extract(rec: Recording, x: np.ndarray | None = None) -> dict[str, np.ndarray]:
    T10 = int(rec.duration // frames.DT) * HZ
    out = _extract_audio_10hz(frames.aligned_audio(rec) if x is None else x, T10)
    out.update(_extract_imu_10hz(rec, T10))
    for k, v in out.items():
        assert len(v) == T10, (k, v.shape, T10)
    return out


def path(rid: str) -> Path:
    return paths.derived("features10hz", f"{rid}.npz")


def _needs(rid: str, recompute: bool) -> bool:
    p = path(rid)
    if recompute or not p.exists():
        return True
    with np.load(p) as z:
        return int(z["_version"]) != VERSION if "_version" in z.files else True


def build(rid: str, recompute: bool = False) -> None:
    if not _needs(rid, recompute):
        return
    rec = Recording(rid)
    out = extract(rec)
    np.savez_compressed(path(rid), **out, _version=np.int32(VERSION))


def build_all(ids, recompute: bool = False, jobs: int = 1) -> None:
    todo = [rid for rid in ids if _needs(rid, recompute)]
    if not todo:
        return
    jobs = min(jobs, len(todo))
    print(f"building 10 Hz features of {len(todo)} recording(s)" + (f", {jobs} at a time" if jobs > 1 else ""),
          flush=True)
    if jobs == 1:
        for rid in todo:
            build(rid, recompute)
            print(f"  {rid}", flush=True)
        return
    with parallel.pool(jobs) as ex:
        for rid, _ in zip(todo, ex.map(build, todo, [recompute] * len(todo))):
            print(f"  {rid}", flush=True)


def load(rid: str, check: bool = True) -> dict[str, np.ndarray]:
    if check:
        build(rid)
    with np.load(path(rid)) as z:
        return {k: z[k] for k in z.files if k != "_version"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*", help="recordings to build (default: all labelled)")
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--jobs", type=int, default=parallel.default_jobs())
    args = ap.parse_args()
    ids = args.ids or paths.labelled_ids()
    build_all(ids, recompute=args.recompute, jobs=args.jobs)


if __name__ == "__main__":
    main()
