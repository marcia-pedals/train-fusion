"""Resample resting 100 Hz vertical acceleration onto uniform track distance s = integral(v dt)
and compute spatial-lag transforms (cepstrum & whitened autocorrelation) over 0..28 m,
so physical train dimensions (wheel circumference, bogie wheelbase, bogie-center spacing,
car length, tie spacing) appear directly at their metre lags.

Writes data/phone-sensor-fusion/exploration/spatial_geometry.json for the viewer's
#/geometry page.

    python -m exploration.spatial_geometry
"""

from __future__ import annotations

import json
import re
from collections import Counter

import numpy as np
from scipy import ndimage, signal

from common import parallel, paths
from common.recording import Recording
from labels import load
from labels.frames import frame_labels

DS = 0.05  # m per spatial sample (20 samples/m; Nyquist = 10 cycles/m, min wavelength 0.10 m)
BLOCK_M = 64.0  # m per spatial analysis block (supports lags up to ~28 m cleanly)
BLOCK_N = int(round(BLOCK_M / DS))  # 1280 samples
STEP_N = BLOCK_N // 2  # 50% overlap (32 m hop)
LAG_MAX_M = 30.0  # m: covers one full 26.2 m KISS car + leading bogie of the next car
LAG_N = int(round(LAG_MAX_M / DS)) + 1  # 601 bins (0.00 .. 30.00 m)
MIN_V = 10.0  # m/s: minimum speed for clean distance resampling
MIN_STRETCH_S = 10.0
HP_HZ = 1.5  # high-pass vertical accel to remove slow grade/tilt wander

# Spatial frequency (cycles/m) band used for cepstrum & whitened autocorrelation:
# 0.12 .. 3.5 cycles/m covers wavelengths 0.29 m .. 8.3 m (tie spacing, wheel harmonics, bogie & car combs)
K_LO, K_HI = 0.12, 3.5

# Speed bins for the (lag x speed) 2-D heatmap (m/s)
SPEED_EDGES = np.arange(10.0, 38.0, 2.0)  # 13 bins: 10-12 .. 34-36 m/s

# Temporal frequency bands (Hz) for the (lag x frequency) 2-D heatmap
FREQ_BANDS = [
    (2.0, 5.0),
    (4.0, 8.0),
    (6.0, 11.0),
    (8.0, 14.0),
    (10.0, 17.0),
    (13.0, 21.0),
    (16.0, 26.0),
    (20.0, 32.0),
    (25.0, 38.0),
    (30.0, 45.0),
]


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def _car_info(meta: dict, j: dict) -> tuple[str, str]:
    rm = meta.get("ride") or {}
    if rm.get("car_number") is not None:
        car = str(rm["car_number"]).strip()
    elif "trainset" in j:
        m = re.search(r"car number[^0-9]*([0-9]+)", j["trainset"], re.I)
        car = m.group(1) if m else ""
    else:
        car = ""
    pos = str(rm.get("car_position") or "")
    return car, pos


def _block_transforms(blocks: np.ndarray, k_grid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Given [B, BLOCK_N] spatial acceleration blocks, return:
      - cepstrum [B, LAG_N]: inverse FFT of band-limited, envelope-subtracted log power
      - autocorr [B, LAG_N]: whitened (PHAT-like) autocorrelation via inverse FFT of flattened power
      - power    [B, K]:     raw power spectrum in dB on k_grid
    """
    win = signal.windows.hann(BLOCK_N, sym=False)[None, :]
    X = np.fft.rfft(blocks * win, axis=1)
    P = (X.real ** 2 + X.imag ** 2) + 1e-18
    logP = np.log(P)

    # Smooth spectral envelope in k (running median over ~0.35 cycles/m) so broad spectral
    # shape (lag ~0) is removed and sharp comb/periodic echoes stand out cleanly
    dk = float(k_grid[1] - k_grid[0])
    med_w = max(int(round(0.35 / dk)) | 1, 5)
    env = ndimage.median_filter(logP, size=(1, med_w), mode="nearest")
    resid = logP - env

    # Smooth cosine taper on [K_LO, K_HI]
    taper = np.zeros_like(k_grid)
    inb = (k_grid >= K_LO) & (k_grid <= K_HI)
    taper[inb] = 1.0
    # 0.08 cycles/m cosine edges to avoid Gibbs ringing in lag space
    lo_edge = (k_grid >= K_LO) & (k_grid < K_LO + 0.08)
    hi_edge = (k_grid > K_HI - 0.25) & (k_grid <= K_HI)
    taper[lo_edge] = 0.5 * (1.0 - np.cos(np.pi * (k_grid[lo_edge] - K_LO) / 0.08))
    taper[hi_edge] = 0.5 * (1.0 + np.cos(np.pi * (k_grid[hi_edge] - (K_HI - 0.25)) / 0.25))

    # 1. Real spatial cepstrum
    cep = np.fft.irfft(resid * taper[None, :], n=BLOCK_N, axis=1)[:, :LAG_N]

    # 2. Whitened spatial autocorrelation (ratio P / exp(env), clipped for robustness)
    flat = np.minimum(np.exp(np.clip(resid, -6.0, 6.0)) - 1.0, 20.0)
    ac = np.fft.irfft(flat * taper[None, :], n=BLOCK_N, axis=1)[:, :LAG_N]
    # Normalize each block by its zero-lag energy so quiet & loud stretches weight evenly
    ac_norm = ac / np.maximum(np.abs(ac[:, :1]), 1e-9)

    return cep, ac_norm, (10.0 / np.log(10.0)) * resid


def _process_ride(rid: str) -> dict | None:
    rec = Recording(rid)
    lab = frame_labels(rid)
    j = load.journey(rid)
    desc = load.describe(rid)
    car, cpos = _car_info(rec.meta, j)

    # Resting, confident, moving >= MIN_V frames
    v = np.nan_to_num(lab.v, nan=0.0)
    ok_sec = (lab.on_train == 1) & (lab.phone == 0) & lab.confident & np.isfinite(lab.v) & (v >= MIN_V)
    stretches = [(a, b) for a, b in _runs(ok_sec) if (b - a) >= MIN_STRETCH_S]
    if not stretches:
        return None

    t_acc, acc = rec.accel
    if len(t_acc) < 1000:
        return None
    fs = 1.0 / float(np.median(np.diff(t_acc)))
    sos_hp = signal.butter(4, HP_HZ, btype="highpass", fs=fs, output="sos")
    band_sos = [signal.butter(4, [lo, min(hi, 0.48 * fs)], btype="bandpass", fs=fs, output="sos")
                for lo, hi in FREQ_BANDS]

    sec_t = np.arange(len(v)) + 0.5
    k_grid = np.fft.rfftfreq(BLOCK_N, d=DS)

    blocks_all = []
    block_v = []
    # Also band-filtered blocks per frequency band for the (lag x freq) heatmap
    band_blocks = [[] for _ in FREQ_BANDS]

    for a, b in stretches:
        i0 = int(np.searchsorted(t_acc, a))
        i1 = int(np.searchsorted(t_acc, b))
        if i1 - i0 < int(MIN_STRETCH_S * fs):
            continue
        t_seg = t_acc[i0:i1]
        xyz = acc[i0:i1]
        # Vertical projection along this resting stretch's mean gravity vector
        g_vec = xyz.mean(axis=0)
        g_hat = g_vec / max(float(np.linalg.norm(g_vec)), 1e-9)
        av = (xyz - g_vec) @ g_hat
        av_hp = signal.sosfiltfilt(sos_hp, av)

        # Interpolate speed to 100 Hz and integrate distance s(t)
        v_seg = np.interp(t_seg, sec_t[a:b], v[a:b])
        dt = np.diff(t_seg, prepend=t_seg[0])
        dt[0] = 1.0 / fs
        s_seg = np.cumsum(v_seg * dt)
        s_seg -= s_seg[0]
        if s_seg[-1] < BLOCK_M:
            continue

        s_grid = np.arange(0.0, s_seg[-1], DS)
        av_s = np.interp(s_grid, s_seg, av_hp)
        v_s = np.interp(s_grid, s_seg, v_seg)

        # Pre-filter temporal frequency bands and resample onto the same s_grid
        band_s = [np.interp(s_grid, s_seg, signal.sosfiltfilt(sos, av)) for sos in band_sos]

        n_s = len(av_s)
        for start in range(0, n_s - BLOCK_N + 1, STEP_N):
            end = start + BLOCK_N
            blocks_all.append(av_s[start:end])
            block_v.append(float(np.mean(v_s[start:end])))
            for bi in range(len(FREQ_BANDS)):
                band_blocks[bi].append(band_s[bi][start:end])

    if not blocks_all:
        return None

    blocks = np.asarray(blocks_all, dtype=np.float64)
    bv = np.asarray(block_v, dtype=np.float64)
    cep, ac, p_db = _block_transforms(blocks, k_grid)

    # Speed-binned sums & counts
    n_sp = len(SPEED_EDGES) - 1
    sp_idx = np.digitize(bv, SPEED_EDGES) - 1
    sp_cep_sum = np.zeros((n_sp, LAG_N))
    sp_ac_sum = np.zeros((n_sp, LAG_N))
    sp_cnt = np.zeros(n_sp, dtype=int)
    for bi in range(n_sp):
        m = sp_idx == bi
        if m.any():
            sp_cep_sum[bi] = cep[m].sum(axis=0)
            sp_ac_sum[bi] = ac[m].sum(axis=0)
            sp_cnt[bi] = int(m.sum())

    # Frequency-band autocorrelation (lag x temporal frequency band):
    # Each band is already narrow-bandpass filtered in time, so plain normalized spatial
    # autocorrelation of each band's spatial signal shows which lags carry energy in which Hz band!
    win = signal.windows.hann(BLOCK_N, sym=False)[None, :]
    fb_ac_sum = np.zeros((len(FREQ_BANDS), LAG_N))
    for fi in range(len(FREQ_BANDS)):
        B = np.asarray(band_blocks[fi], dtype=np.float64)
        X = np.fft.rfft(B * win, axis=1)
        P = X.real ** 2 + X.imag ** 2
        ac_f = np.fft.irfft(P, n=BLOCK_N, axis=1)[:, :LAG_N]
        ac_f /= np.maximum(ac_f[:, :1], 1e-18)
        fb_ac_sum[fi] = ac_f.sum(axis=0)

    # Also keep spatial power spectrum over 0.15 .. 2.0 cycles/m for reference
    k_sel = (k_grid >= 0.15) & (k_grid <= 2.0)

    return {
        "rid": rid,
        "desc": desc,
        "car": car,
        "pos": cpos,
        "dir": j["direction"],
        "n_blocks": int(len(blocks)),
        "cep_mean": cep.mean(axis=0),
        "ac_mean": ac.mean(axis=0),
        "p_db_mean": p_db[:, k_sel].mean(axis=0),
        "k_sel": k_grid[k_sel],
        "sp_cep_sum": sp_cep_sum,
        "sp_ac_sum": sp_ac_sum,
        "sp_cnt": sp_cnt,
        "fb_ac_sum": fb_ac_sum,
    }


def main():
    ids = [rid for rid in paths.labelled_ids() if (paths.LABELS / rid / "speed.csv").exists()]
    jobs = min(parallel.default_jobs(), len(ids))
    print(f"Computing spatial cepstrum & autocorrelation on {len(ids)} rides ({jobs} workers)...")
    with parallel.pool(jobs) as ex:
        raw = [r for r in ex.map(_process_ride, ids) if r is not None]

    if not raw:
        raise SystemExit("no resting stretches found")

    lags = np.arange(LAG_N) * DS
    k_axis = raw[0]["k_sel"]
    total_blocks = sum(r["n_blocks"] for r in raw)

    # Fleet aggregates (weighted by block count)
    cep_all = sum(r["cep_mean"] * r["n_blocks"] for r in raw) / total_blocks
    ac_all = sum(r["ac_mean"] * r["n_blocks"] for r in raw) / total_blocks
    p_db_all = sum(r["p_db_mean"] * r["n_blocks"] for r in raw) / total_blocks

    sp_cnt = sum(r["sp_cnt"] for r in raw)
    sp_cep = np.where(sp_cnt[:, None] > 0, sum(r["sp_cep_sum"] for r in raw) / np.maximum(sp_cnt[:, None], 1), 0.0)
    sp_ac = np.where(sp_cnt[:, None] > 0, sum(r["sp_ac_sum"] for r in raw) / np.maximum(sp_cnt[:, None], 1), 0.0)
    fb_ac = sum(r["fb_ac_sum"] for r in raw) / total_blocks

    # Sort rides by car count descending, then car number, then description
    counts = Counter(r["car"] for r in raw if r["car"])
    def _sort(r):
        c = r["car"]
        if not c:
            return (1, 0, 99999, r["desc"])
        return (0, -counts[c], int(c) if c.isdigit() else 99999, r["desc"])
    raw.sort(key=_sort)

    # Print top peaks in 0.4..28.0 m for immediate inspection
    for label, arr in [("Spatial Cepstrum", cep_all), ("Whitened Autocorr", ac_all)]:
        sel = lags >= 0.40
        pks, props = signal.find_peaks(arr[sel], prominence=np.std(arr[sel]) * 0.5, distance=4)
        idx0 = int(np.flatnonzero(sel)[0])
        order = np.argsort(-arr[idx0 + pks])[:15]
        print(f"\n=== Top peaks: {label} (0.4 .. {LAG_MAX_M:.0f} m, {total_blocks} blocks across {len(raw)} rides) ===")
        for o in order:
            p = idx0 + pks[o]
            print(f"  lag = {lags[p]:6.2f} m   val = {arr[p]:+.4f}   (1/lag = {1.0/lags[p]:.4f} cyc/m)")

    # Also print negative peaks (anti-correlated lags, e.g. half-wavelength or pitch-opposite bounce!)
    sel = lags >= 0.40
    pks_n, _ = signal.find_peaks(-ac_all[sel], prominence=np.std(ac_all[sel]) * 0.5, distance=4)
    idx0 = int(np.flatnonzero(sel)[0])
    order_n = np.argsort(ac_all[idx0 + pks_n])[:8]
    print("\n=== Top NEGATIVE peaks (anti-correlated lags): Whitened Autocorr ===")
    for o in order_n:
        p = idx0 + pks_n[o]
        print(f"  lag = {lags[p]:6.2f} m   val = {ac_all[p]:+.4f}")

    out = {
        "ds_m": DS,
        "block_m": BLOCK_M,
        "k_band": [K_LO, K_HI],
        "n_blocks": int(total_blocks),
        "lags_m": np.round(lags, 3).tolist(),
        "cep_mean": np.round(cep_all, 5).tolist(),
        "ac_mean": np.round(ac_all, 5).tolist(),
        "k_axis": np.round(k_axis, 4).tolist(),
        "p_db_mean": np.round(p_db_all, 3).tolist(),
        "speed_edges": SPEED_EDGES.tolist(),
        "speed_counts": sp_cnt.tolist(),
        "speed_cep": np.round(sp_cep, 5).tolist(),
        "speed_ac": np.round(sp_ac, 5).tolist(),
        "freq_bands": [[lo, hi] for lo, hi in FREQ_BANDS],
        "freq_ac": np.round(fb_ac, 5).tolist(),
        "rides": [
            {
                "id": r["rid"],
                "label": r["desc"],
                "car": r["car"],
                "pos": r["pos"],
                "dir": r["dir"],
                "n_blocks": r["n_blocks"],
                "cep": np.round(r["cep_mean"], 5).tolist(),
                "ac": np.round(r["ac_mean"], 5).tolist(),
            }
            for r in raw
        ],
    }
    dest = paths.derived("exploration", "spatial_geometry.json")
    dest.write_text(json.dumps(out, separators=(",", ":")))
    print(f"\nWrote {dest} ({dest.stat().st_size / 1e3:.0f} KB)")


if __name__ == "__main__":
    main()
