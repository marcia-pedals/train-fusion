"""Learned feature: speed from spectral lines whose frequency is proportional to speed.

Used twice: on the audio line spectrum (traction-motor tone, ~26 Hz per m/s, and its
partials) and on the accelerometer line spectrum (wheel rotation, ~0.35 Hz per m/s, and
its harmonics).

What is learned from the speed labels:

  ratios   which frequency/speed ratios carry a line: the peaks of the "ratio spectrum"
           (the mean line prominence at f = ratio x speed, exploration/tone_vs_speed.py)
  llr      per ratio and per speed band, a table over line prominence z of
           log p(z | a partial is here) - log p(z | no partial here).
           "Here" = the bin at ratio x labelled speed; "not here" = the same frames at
           detuned frequencies. Where a partial can't be seen (the motor tone below
           ~10 m/s) the two distributions coincide and the table is ~0 by itself.

Applied: for every candidate speed v, sum the tables at the bins ratio_i x v. Under the
assumption that bins are independent given speed, that sum is log p(spectrum | v) minus
log p(spectrum | no lines at all), which is exactly the term an HMM needs; standing still
gets 0.
"""

import json
import weakref

import numpy as np
from scipy import ndimage, signal

from common import parallel, paths

Z_EDGES = np.arange(0.0, 24.1, 2.0)  # dB bins of line prominence (plus one below, one above)
Z2_EDGES = np.array([0.0, 3.0, 6.0, 10.0, 15.0])  # coarser 6-bin prominence grid for 2-D joint tables
V_EDGES = np.array([5.0, 10.0, 15.0, 20.0, 25.0, 30.0])  # m/s bands (plus below / above)
DETUNE = np.array([0.62, 0.71, 0.8, 0.88, 1.13, 1.21, 1.33, 1.46])
MIN_V = 1.0  # labelled speeds below this aren't used
PEAK_MIN_V = 8.0  # the ratio spectrum is averaged over frames faster than this
PEAK_PROMINENCE_DB = 1.0
WHEEL_PEAK_PROMINENCE_DB = 0.55  # picks up the fainter car-geometry lines (0.43, 0.49 Hz per m/s)
WHEEL_MAX_PARTIALS = 6
WB_LOC_MIN_V = 25.0  # m/s: above this 0.350 and 0.370 Hz per m/s separate cleanly (> 2 FFT bins)
WB_LOC_REL_WIDTH = 0.015  # narrow centroid window around wheelbase peak so the 1x wheel shoulder doesn't pull it
MAX_PARTIALS = 4
SMOOTH = 2.0  # pseudo-count per 1-D table cell
SMOOTH_2D = 0.5  # pseudo-count per 2-D joint table cell
LLR_CLIP = (-2.0, 5.0)
MIN_FRAMES = 200  # fewer labelled frames than this: no feature


def _sample_rows(spec, rows, f, freq):
    """spec[rows[t], bin nearest freq[t]]; nan where freq is outside the spectrum."""
    df = f[1] - f[0]
    idx = np.round(freq / df).astype(int)
    ok = (idx >= 1) & (idx < len(f))
    out = np.full(len(freq), np.nan)
    r_idx = np.flatnonzero(ok) if rows is None else rows[ok]
    out[ok] = spec[r_idx, idx[ok]]
    return out


def _ratio_accum(spec, rows, f, v, ratios, tot, cnt):
    if len(v) == 0:
        return
    spec = np.ascontiguousarray(spec)
    flat = spec.ravel()
    F = spec.shape[1]
    row_off = (np.arange(spec.shape[0], dtype=np.intp) if rows is None else np.asarray(rows, dtype=np.intp)) * F
    v_df = v / (f[1] - f[0])
    chunk = 32
    for i in range(0, len(ratios), chunk):
        r = ratios[i:i + chunk]
        idx = np.rint(r[:, None] * v_df[None, :]).astype(np.intp)
        ok = (idx >= 1) & (idx < F)
        vals = flat[row_off[None, :] + np.where(ok, idx, 0)].astype(np.float32, copy=False)
        ok &= np.isfinite(vals)
        cnt[i:i + chunk] += ok.sum(axis=1)
        tot[i:i + chunk] += np.where(ok, vals, np.float32(0.0)).sum(axis=1, dtype=np.float64)


def ratio_spectrum(spec, f, v, ratios):
    """Mean line prominence at f = ratio * v over the frames given."""
    tot = np.zeros(len(ratios), dtype=np.float64)
    cnt = np.zeros(len(ratios), dtype=np.int64)
    _ratio_accum(spec, None, f, v, ratios, tot, cnt)
    return np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)


def _centroid(ratios, rs, i, rel_width=0.025):
    """Centre of mass of the peak at index i: the labels' speed scale differs a little from
    leg to leg (where exactly the train stopped), which smears the peak; its centre is the
    best single ratio."""
    m = np.abs(ratios / ratios[i] - 1) <= rel_width
    w = rs[m] - rs[m].min()
    return float(np.sum(w * ratios[m]) / np.sum(w))


def _isotonic(y, w):
    """Weighted least-squares non-decreasing fit (pool adjacent violators)."""
    blocks = [[float(v), float(wt), 1] for v, wt in zip(y, w)]  # mean, weight, length
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            a, b = blocks[i], blocks.pop(i + 1)
            a[0], a[1], a[2] = (a[0] * a[1] + b[0] * b[1]) / (a[1] + b[1]), a[1] + b[1], a[2] + b[2]
            i = max(i - 1, 0)
        else:
            i += 1
    return np.concatenate([np.full(n, m) for m, _, n in blocks])


def _prepare_items(specs, vs, masks) -> tuple[list, int]:
    """Per-recording (spec, row indices, speeds, speed-band indices) for masked frames with v >= MIN_V."""
    items = []
    n_total = 0
    for s, x, m in zip(specs, vs, masks):
        rows = np.flatnonzero(m & (x >= MIN_V))
        if len(rows):
            vi = np.asarray(x[rows], dtype=np.float64)
            items.append((s, rows, vi, np.digitize(vi, V_EDGES)))
            n_total += len(rows)
    return items, n_total


def _ratio_spectrum_items(items: list, f: np.ndarray, ratios: np.ndarray,
                          min_v: float) -> tuple[np.ndarray, int]:
    """Stream ratio_spectrum over `items` for frames with `v >= min_v` without copying spectra."""
    tot = np.zeros(len(ratios), dtype=np.float64)
    cnt = np.zeros(len(ratios), dtype=np.int64)
    n_used = 0
    for s, rows, vi, _ in items:
        sel = vi >= min_v
        n_sel = int(sel.sum())
        if n_sel:
            n_used += n_sel
            _ratio_accum(s, rows[sel], f, vi[sel], ratios, tot, cnt)
    return np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan), n_used


def _fit_table_detail(items: list, f: np.ndarray, r: float) -> tuple[list, dict]:
    """Fit one isotonic LLR lookup table for ratio `r`, returning (llr_table, diagnostics)."""
    nz, nv = len(Z_EDGES) + 1, len(V_EDGES) + 1
    on = np.zeros((nv, nz), dtype=float)
    off = np.zeros((nv, nz), dtype=float)
    n_ok = 0
    z_on_sum = np.zeros(nv)
    z_on_cnt = np.zeros(nv)
    z_off_sum = np.zeros(nv)
    z_off_cnt = np.zeros(nv)
    for s, rows, vi, vbi in items:
        z = _sample_rows(s, rows, f, r * vi)
        ok = np.isfinite(z)
        if ok.any():
            n_ok += int(ok.sum())
            on += np.bincount(vbi[ok] * nz + np.digitize(z[ok], Z_EDGES), minlength=nv * nz).reshape(nv, nz)
            z_on_sum += np.bincount(vbi[ok], weights=z[ok], minlength=nv)
            z_on_cnt += np.bincount(vbi[ok], minlength=nv)
        for d in DETUNE:
            zd = _sample_rows(s, rows, f, r * vi * d)
            okd = np.isfinite(zd)
            if okd.any():
                off += np.bincount(vbi[okd] * nz + np.digitize(zd[okd], Z_EDGES), minlength=nv * nz).reshape(nv, nz)
                z_off_sum += np.bincount(vbi[okd], weights=zd[okd], minlength=nv)
                z_off_cnt += np.bincount(vbi[okd], minlength=nv)
    p_on = (on + SMOOTH) / (on + SMOOTH).sum(axis=1, keepdims=True)
    p_off = (off + SMOOTH) / (off + SMOOTH).sum(axis=1, keepdims=True)
    raw = np.log(p_on / p_off)
    # more prominence can't be less evidence: per speed band, the non-decreasing
    # table closest to the raw log-ratios (weighted by how many frames each cell has),
    # then shifted so that a spectrum without the partial averages a ratio of 1
    llr = np.stack([_isotonic(raw[b], on[b] + off[b] / len(DETUNE) + SMOOTH)
                    for b in range(nv)])
    llr -= np.log(np.sum(p_off * np.exp(llr), axis=1, keepdims=True))
    # a speed band with hardly any data says nothing
    band_cnt = on.sum(axis=1)
    llr[band_cnt < 30] = 0.0
    llr_clipped = np.clip(llr, *LLR_CLIP)
    table = llr_clipped.round(3).tolist()
    detail = {
        "n_frames": int(n_ok),
        "band_counts": band_cnt.astype(int).tolist(),
        "llr": table,
        "raw_llr": np.round(raw, 3).tolist(),
        "p_on": np.round(p_on, 5).tolist(),
        "p_off": np.round(p_off, 5).tolist(),
        "mean_llr_on": np.round((p_on * llr_clipped).sum(axis=1), 4).tolist(),
        "mean_llr_off": np.round((p_off * llr_clipped).sum(axis=1), 4).tolist(),
        "mean_z_on": [round(float(z_on_sum[b] / z_on_cnt[b]), 2) if z_on_cnt[b] > 0 else None for b in range(nv)],
        "mean_z_off": [round(float(z_off_sum[b] / z_off_cnt[b]), 2) if z_off_cnt[b] > 0 else None for b in range(nv)],
    }
    return table, detail


def _fit_table(items: list, f: np.ndarray, r: float) -> list:
    """Fit one isotonic LLR lookup table for ratio `r`."""
    return _fit_table_detail(items, f, r)[0]


def _find_wheel_collision(chosen: list[float]) -> tuple[int, float] | None:
    """Locate a merged 1x wheel/wheelbase peak: a peak near half of a 2x harmonic that also
    has a matching 3x harmonic (within 2 %). Returns (index_of_1x, r_wheel = r_2x / 2)."""
    for i2, r2 in enumerate(chosen):
        if not any(abs(r3 / (1.5 * r2) - 1.0) <= 0.02 for r3 in chosen):
            continue
        r_wheel = 0.5 * r2
        near = [i1 for i1, r1 in enumerate(chosen) if abs(r1 / r_wheel - 1.0) <= 0.08]
        if near:
            i1 = min(near, key=lambda i: abs(chosen[i] - r_wheel))
            return i1, r_wheel
    return None


def _isotonic_2d(y: np.ndarray, w: np.ndarray, n_iter: int = 30) -> np.ndarray:
    """Weighted 2-D isotonic regression (non-decreasing along both axes) via Dykstra's
    alternating projections using 1-D `_isotonic`."""
    x = np.asarray(y, dtype=float).copy()
    p = np.zeros_like(x)
    q = np.zeros_like(x)
    nr, nc = x.shape
    for _ in range(n_iter):
        t = x + p
        xr = np.empty_like(x)
        for i in range(nr):
            xr[i] = _isotonic(t[i], w[i])
        p = t - xr
        t = xr + q
        xc = np.empty_like(x)
        for j in range(nc):
            xc[:, j] = _isotonic(t[:, j], w[:, j])
        q = t - xc
        if np.max(np.abs(xc - x)) < 1e-6:
            return xc
        x = xc
    return x


def _locate_wheelbase(items: list, f: np.ndarray, ratios: np.ndarray,
                      r_wheel: float) -> tuple[float, np.ndarray] | None:
    """Locate the bogie wheelbase peak (~1.055 * r_wheel) from high-speed frames (v >= WB_LOC_MIN_V)
    without splitting recordings. Returns (r_wb, rs_hi) or None if too few high-speed frames."""
    rs_hi, n_hi = _ratio_spectrum_items(items, f, ratios, WB_LOC_MIN_V)
    if n_hi < 100:
        return None
    band = (ratios >= r_wheel * 1.03) & (ratios <= r_wheel * 1.09)
    if not band.any() or not np.isfinite(rs_hi[band]).any():
        return None
    pk = int(np.flatnonzero(band)[int(np.nanargmax(rs_hi[band]))])
    return _centroid(ratios, rs_hi, pk, rel_width=WB_LOC_REL_WIDTH), rs_hi


def _fit_joint_table_detail(items: list, f: np.ndarray, r1: float, r2: float,
                            z_edges: np.ndarray = Z2_EDGES) -> tuple[list, dict]:
    """Fit a joint 2-D [nv, nz, nz] isotonic LLR table over (z1, z2) for a pair of nearby
    ratios (r1, r2) on all frames. Sampling detuned null pairs at the same factor `d` captures
    bin overlap automatically at low speed (preventing double-counting) while rewarding both
    peaks appearing simultaneously at high speed."""
    nz, nv = len(z_edges) + 1, len(V_EDGES) + 1
    on = np.zeros((nv, nz, nz), dtype=float)
    off = np.zeros((nv, nz, nz), dtype=float)
    n_ok = 0
    z1_on_sum = np.zeros(nv)
    z2_on_sum = np.zeros(nv)
    z_on_cnt = np.zeros(nv)
    z1_off_sum = np.zeros(nv)
    z2_off_sum = np.zeros(nv)
    z_off_cnt = np.zeros(nv)
    for s, rows, vi, vbi in items:
        z1 = _sample_rows(s, rows, f, r1 * vi)
        z2 = _sample_rows(s, rows, f, r2 * vi)
        ok = np.isfinite(z1) & np.isfinite(z2)
        if ok.any():
            n_ok += int(ok.sum())
            b1 = np.digitize(z1[ok], z_edges)
            b2 = np.digitize(z2[ok], z_edges)
            on += np.bincount(vbi[ok] * (nz * nz) + b1 * nz + b2, minlength=nv * nz * nz).reshape(nv, nz, nz)
            z1_on_sum += np.bincount(vbi[ok], weights=z1[ok], minlength=nv)
            z2_on_sum += np.bincount(vbi[ok], weights=z2[ok], minlength=nv)
            z_on_cnt += np.bincount(vbi[ok], minlength=nv)
        for d in DETUNE:
            z1d = _sample_rows(s, rows, f, r1 * vi * d)
            z2d = _sample_rows(s, rows, f, r2 * vi * d)
            okd = np.isfinite(z1d) & np.isfinite(z2d)
            if okd.any():
                b1d = np.digitize(z1d[okd], z_edges)
                b2d = np.digitize(z2d[okd], z_edges)
                off += np.bincount(vbi[okd] * (nz * nz) + b1d * nz + b2d, minlength=nv * nz * nz).reshape(nv, nz, nz)
                z1_off_sum += np.bincount(vbi[okd], weights=z1d[okd], minlength=nv)
                z2_off_sum += np.bincount(vbi[okd], weights=z2d[okd], minlength=nv)
                z_off_cnt += np.bincount(vbi[okd], minlength=nv)

    p_on = (on + SMOOTH_2D) / (on + SMOOTH_2D).sum(axis=(1, 2), keepdims=True)
    p_off = (off + SMOOTH_2D) / (off + SMOOTH_2D).sum(axis=(1, 2), keepdims=True)
    raw = np.log(p_on / p_off)

    band_cnt = on.sum(axis=(1, 2))
    llr = np.zeros((nv, nz, nz), dtype=float)
    for b in range(nv):
        if band_cnt[b] < 30:
            continue
        w = on[b] + off[b] / len(DETUNE) + SMOOTH_2D
        iso = _isotonic_2d(raw[b], w)
        iso -= np.log(np.sum(p_off[b] * np.exp(iso)))
        llr[b] = np.clip(iso, *LLR_CLIP)

    table = llr.round(3).tolist()
    detail = {
        "z_edges": z_edges.tolist(),
        "n_frames": int(n_ok),
        "band_counts": band_cnt.astype(int).tolist(),
        "llr": table,
        "raw_llr": np.round(raw, 3).tolist(),
        "p_on": np.round(p_on, 5).tolist(),
        "p_off": np.round(p_off, 5).tolist(),
        "mean_llr_on": np.round((p_on * llr).sum(axis=(1, 2)), 4).tolist(),
        "mean_llr_off": np.round((p_off * llr).sum(axis=(1, 2)), 4).tolist(),
        "mean_z1_on": [round(float(z1_on_sum[b] / z_on_cnt[b]), 2) if z_on_cnt[b] > 0 else None for b in range(nv)],
        "mean_z2_on": [round(float(z2_on_sum[b] / z_on_cnt[b]), 2) if z_on_cnt[b] > 0 else None for b in range(nv)],
        "mean_z1_off": [round(float(z1_off_sum[b] / z_off_cnt[b]), 2) if z_off_cnt[b] > 0 else None for b in range(nv)],
        "mean_z2_off": [round(float(z2_off_sum[b] / z_off_cnt[b]), 2) if z_off_cnt[b] > 0 else None for b in range(nv)],
    }
    return table, detail


def _fit_joint_table(items: list, f: np.ndarray, r1: float, r2: float) -> list:
    """Fit one joint 2-D isotonic LLR lookup table for pair `(r1, r2)`."""
    return _fit_joint_table_detail(items, f, r1, r2)[0]


def fit(specs, f, vs, masks, ratio_range, ratio_step, *,
        peak_prominence: float = PEAK_PROMINENCE_DB,
        max_partials: int = MAX_PARTIALS,
        joint_wheel_1x: bool = False) -> dict | None:
    """specs: [T, F] per recording; vs: labelled speed; masks: frames to learn from.

    With `joint_wheel_1x=True` (resting accelerometer), the merged 1x wheel/wheelbase peak
    near 0.365 Hz per m/s is replaced by a joint 2-D isotonic LLR table over the true 1x wheel
    harmonic (`r_2x / 2`, ~0.350) and the bogie wheelbase line (~0.369, located at high speed
    without splitting recordings)."""
    items, n_total = _prepare_items(specs, vs, masks)
    if n_total < MIN_FRAMES:
        return None
    ratios = np.arange(ratio_range[0], ratio_range[1], ratio_step)
    rs, _ = _ratio_spectrum_items(items, f, ratios, PEAK_MIN_V)
    peaks, props = signal.find_peaks(rs, prominence=peak_prominence)
    order = np.argsort(-props["prominences"])[:max_partials]
    chosen = sorted(_centroid(ratios, rs, peaks[i]) for i in order)

    collision = _find_wheel_collision(chosen) if joint_wheel_1x else None
    wb_loc = _locate_wheelbase(items, f, ratios, collision[1]) if collision is not None else None

    out_ratios, tables, joints = [], [], []
    for i, r in enumerate(chosen):
        if wb_loc is not None and i == collision[0]:
            r_w = collision[1]
            r_wb, _ = wb_loc
            joints.append({
                "r1": float(r_w),
                "r2": float(r_wb),
                "z_edges": Z2_EDGES.tolist(),
                "llr": _fit_joint_table(items, f, r_w, r_wb),
            })
        else:
            out_ratios.append(r)
            tables.append(_fit_table(items, f, r))
    out = {"ratios": out_ratios, "llr": tables, "n_frames": int(n_total),
           "ratio_spectrum_peaks": [(float(ratios[p]), float(rs[p])) for p in peaks]}
    if joints:
        out["joints"] = joints
    return out


def fit_diagnostics(specs, f, vs, masks, ratio_range, ratio_step, *,
                    peak_prominence: float = PEAK_PROMINENCE_DB,
                    max_partials: int = MAX_PARTIALS,
                    joint_wheel_1x: bool = False) -> dict | None:
    """Same fit as `fit()`, returning full ratio spectrum, peak list, joint 2-D tables,
    on/off prominence distributions, raw vs isotonic LLR, and per-band evidence for the
    viewer's #/combs page (model/comb_view.py)."""
    items, n_total = _prepare_items(specs, vs, masks)
    if n_total < MIN_FRAMES:
        return None
    ratios = np.arange(ratio_range[0], ratio_range[1], ratio_step)
    rs, n_fast = _ratio_spectrum_items(items, f, ratios, PEAK_MIN_V)
    peaks, props = signal.find_peaks(rs, prominence=peak_prominence)
    order = np.argsort(-props["prominences"])[:max_partials]
    selected_set = set(order.tolist())
    detected_peaks = sorted(
        (
            {
                "ratio_peak": round(float(ratios[p]), 5),
                "centroid": _centroid(ratios, rs, p),
                "height_db": round(float(rs[p]), 3),
                "prominence_db": round(float(props["prominences"][k]), 3),
                "selected": k in selected_set,
            }
            for k, p in enumerate(peaks)
        ),
        key=lambda d: d["centroid"],
    )
    chosen_peaks = [d for d in detected_peaks if d["selected"]]
    chosen = [d["centroid"] for d in chosen_peaks]

    collision = _find_wheel_collision(chosen) if joint_wheel_1x else None
    wb_loc = _locate_wheelbase(items, f, ratios, collision[1]) if collision is not None else None

    partials, joints = [], []
    for i, pk in enumerate(chosen_peaks):
        r = pk["centroid"]
        if wb_loc is not None and i == collision[0]:
            r_w = collision[1]
            r_wb, rs_hi = wb_loc
            _, det = _fit_joint_table_detail(items, f, r_w, r_wb)
            j1 = int(np.argmin(np.abs(ratios - r_w)))
            j2 = int(np.argmin(np.abs(ratios - r_wb)))
            joints.append({
                "index": len(joints),
                "r1": round(float(r_w), 5),
                "r2": round(float(r_wb), 5),
                "wavelength1_m": round(1.0 / float(r_w), 4),
                "wavelength2_m": round(1.0 / float(r_wb), 4),
                "merged_ratio": round(float(r), 5),
                "r_2x_ref": round(float(r_w * 2.0), 5),
                "loc_min_v": WB_LOC_MIN_V,
                "height1_db": round(float(rs_hi[j1]), 3) if np.isfinite(rs_hi[j1]) else pk["height_db"],
                "height2_db": round(float(rs_hi[j2]), 3) if np.isfinite(rs_hi[j2]) else pk["height_db"],
                "prominence_db": pk["prominence_db"],
                "rs_hi": [None if np.isnan(x) else round(float(x), 3) for x in rs_hi],
                **det,
            })
        else:
            _, det = _fit_table_detail(items, f, r)
            partials.append({
                "index": len(partials),
                "ratio": round(float(r), 5),
                "wavelength_m": round(1.0 / float(r), 4),
                "height_db": pk["height_db"],
                "prominence_db": pk["prominence_db"],
                **det,
            })

    return {
        "config": {
            "ratio_range": [float(ratio_range[0]), float(ratio_range[1])],
            "ratio_step": float(ratio_step),
            "peak_prominence_db": float(peak_prominence),
            "max_partials": int(max_partials),
            "joint_wheel_1x": bool(joint_wheel_1x),
        },
        "n_frames": int(n_total),
        "n_fast_frames": int(n_fast),
        "ratios_grid": np.round(ratios, 5).tolist(),
        "ratio_spectrum": [None if np.isnan(x) else round(float(x), 3) for x in rs],
        "detected_peaks": [{**d, "centroid": round(float(d["centroid"]), 5)} for d in detected_peaks],
        "partials": partials,
        "joints": joints,
    }


def _apply_partial(r: float, table: np.ndarray, spec: np.ndarray, f: np.ndarray,
                   v_grid: np.ndarray, vb: np.ndarray, df: float, pooled_bins: int) -> np.ndarray:
    """[T, len(v_grid)] LLR contribution of one 1-D partial ratio."""
    part = np.zeros((len(spec), len(v_grid)))
    idx = np.round(r * v_grid / df).astype(int)
    ok = (idx >= 1) & (idx < len(f))
    extra = int(np.ceil(r * (v_grid[1] - v_grid[0]) / (2 * df))) - pooled_bins
    z = ndimage.maximum_filter1d(spec, 2 * extra + 1, axis=1) if extra > 0 else spec
    zb = np.digitize(z[:, idx[ok]], Z_EDGES)
    part[:, ok] = table[vb[ok][None, :], zb]
    return part


def _apply_joint(j: dict, spec: np.ndarray, f: np.ndarray,
                 v_grid: np.ndarray, vb: np.ndarray, df: float, pooled_bins: int) -> np.ndarray:
    """[T, len(v_grid)] LLR contribution of one 2-D joint pair `(r1, r2)`."""
    part = np.zeros((len(spec), len(v_grid)))
    r1, r2 = j["r1"], j["r2"]
    z_edges = np.asarray(j["z_edges"])
    table = np.asarray(j["llr"])
    idx1 = np.round(r1 * v_grid / df).astype(int)
    idx2 = np.round(r2 * v_grid / df).astype(int)
    ok = (idx1 >= 1) & (idx1 < len(f)) & (idx2 >= 1) & (idx2 < len(f))
    dv = v_grid[1] - v_grid[0]
    e1 = int(np.ceil(r1 * dv / (2 * df))) - pooled_bins
    e2 = int(np.ceil(r2 * dv / (2 * df))) - pooled_bins
    z1 = ndimage.maximum_filter1d(spec, 2 * e1 + 1, axis=1) if e1 > 0 else spec
    z2 = ndimage.maximum_filter1d(spec, 2 * e2 + 1, axis=1) if e2 > 0 else spec
    b1 = np.digitize(z1[:, idx1[ok]], z_edges)
    b2 = np.digitize(z2[:, idx2[ok]], z_edges)
    part[:, ok] = table[vb[ok][None, :], b1, b2]
    return part


def apply(p: dict | None, spec, f, v_grid, pooled_bins: int = 0) -> np.ndarray:
    """log p(spectrum | v) - log p(spectrum | no lines), [T, len(v_grid)].

    `pooled_bins`: the spectrum is already max-pooled over +- this many bins. A grid speed
    stands for every speed within half a grid step, so each partial is looked up as the
    maximum over the bins that range of speeds covers, if that is wider. Joint pairs in
    `p["joints"]` are scored through their 2-D LLR tables and summed alongside the 1-D
    partials."""
    out = np.zeros((len(spec), len(v_grid)))
    if p is None:
        return out
    df = f[1] - f[0]
    vb = np.digitize(v_grid, V_EDGES)
    spec = np.asarray(spec, dtype=np.float32)
    for r, table in zip(p["ratios"], p["llr"]):
        out += _apply_partial(r, np.asarray(table), spec, f, v_grid, vb, df, pooled_bins)
    for j in p.get("joints", ()):
        out += _apply_joint(j, spec, f, v_grid, vb, df, pooled_bins)
    return out


# What `steady_removed` takes out of each line spectrum before the tables see it: per bin, a
# statistic of the excess power over the last WINDOW seconds, ending GAP seconds before the
# frame. Without it, a steady line that isn't the train (a hum while the train stands, a
# platform's tones, a hand's tremor) reads as motion at whatever speed puts a partial there,
# for as long as it lasts, and nothing else in the model can outvote it.
#   tone   the 80th percentile: removes a line that is there at least a quarter of the time,
#          even one that flickers (a mean leaves half of such a line in), and ignores a
#          second or two of a loud transient (a maximum would subtract a real tone for 10 s
#          after one). Gap 3 s: the spectrum is pooled +-6 Hz, and under gentle traction
#          the tone's first partial moves ~4 Hz/s, so the last two seconds still overlap
#          this one's line and would take a slowly changing tone out with them.
#   wheel  the mean. Gap 5 s: an accel frame's 5 s window is centred on it, so the four
#          before it share samples with it.
# A line at a steady speed (a cruise) is removed too: the dynamics carry the speed through
# it. Leave-one-out against no subtraction: 90th-percentile leg distance error 11.1 -> 4.8 %
# filtered, 4.2 -> 2.2 % smoothed; worst leg (smoothed) 304 -> 63 %.
BACKGROUND = {"tone_spec": (10, 3, "p80"), "accel_spec": (10, 5, "mean")}  # window s, gap s, statistic


def subtract_background(spec: np.ndarray, window: int, gap: int, stat: str) -> np.ndarray:
    """[T, F] line prominence (dB above the spectral floor, features/frames.py) -> the same
    with what was steady over the recent past taken out: per bin, the excess power over the
    floor minus its mean (`stat` "mean") or a percentile ("p80") over the `window` frames
    ending `gap` frames before (fewer at the start), clipped at 0, back to dB. Causal."""
    e = np.maximum(10 ** (np.asarray(spec, dtype=np.float32) / 10) - 1, 0)
    T = len(e)
    hi = np.maximum(np.arange(T) - gap + 1, 0)  # the background of frame t is frames [hi - window, hi)
    lo = np.maximum(hi - window, 0)
    if stat == "mean":
        c = np.r_[np.zeros((1, e.shape[1]), np.float64), np.cumsum(e, axis=0, dtype=np.float64)]
        bg = (c[hi] - c[lo]) / np.maximum(hi - lo, 1)[:, None]
    else:
        q = float(stat.removeprefix("p"))
        bg = np.zeros_like(e)
        full_start = window + gap - 1
        for t in range(gap, min(full_start, T)):
            bg[t] = np.percentile(e[lo[t]:hi[t]], q, axis=0)
        if T > full_start:
            win = np.lib.stride_tricks.sliding_window_view(e, window, axis=0)[:T - full_start]
            pos = (q / 100.0) * (window - 1)
            k0, k1 = int(np.floor(pos)), int(np.ceil(pos))
            frac = np.float32(pos - k0)
            chunk = 256
            for start in range(0, T - full_start, chunk):
                w_c = win[start:start + chunk]
                dst = bg[full_start + start:full_start + start + len(w_c)]
                if k0 == k1:
                    dst[:] = np.partition(w_c, k0, axis=-1)[..., k0]
                else:
                    part = np.partition(w_c, (k0, k1), axis=-1)
                    dst[:] = (np.float32(1.0) - frac) * part[..., k0] + frac * part[..., k1]
    return (10 * np.log10(1 + np.maximum(e - bg, 0))).astype(spec.dtype)


_steady = {}  # id(spec) -> (weakref to spec, steady_removed of it as float32); an entry goes with its spec
_BG_JSON = json.dumps({k: list(v) for k, v in BACKGROUND.items()}, sort_keys=True)


def steady_path(rid: str, key: str):
    return paths.derived("features", f"{rid}.steady.{key}.npy")


def _steady_meta_path(rid: str):
    return paths.derived("features", f"{rid}.steady.json")


def _steady_current(rid: str) -> bool:
    from features import frames
    mp, fp = _steady_meta_path(rid), frames.path(rid)
    if not mp.exists() or not fp.exists() or mp.stat().st_mtime < fp.stat().st_mtime:
        return False
    if not all(steady_path(rid, k).exists() for k in BACKGROUND):
        return False
    return mp.read_text() == _BG_JSON


def build_steady(rid: str, recompute: bool = False) -> None:
    """Cache steady-removed tone_spec and accel_spec for `rid` as plain .npy files (keyed by
    BACKGROUND and newer than frames.npz) so CV workers can mmap them read-only and share one
    physical copy in page cache."""
    if not recompute and _steady_current(rid):
        return
    from features import frames
    f = frames.load(rid, check=False)
    for k, params in BACKGROUND.items():
        np.save(steady_path(rid, k), subtract_background(f[k], *params))
    _steady_meta_path(rid).write_text(_BG_JSON)


def build_steady_all(ids, recompute: bool = False, jobs: int = 1) -> None:
    todo = [rid for rid in ids if recompute or not _steady_current(rid)]
    if not todo:
        return
    jobs = min(jobs, len(todo))
    if jobs == 1:
        for rid in todo:
            build_steady(rid, recompute)
        return
    with parallel.pool(jobs) as ex:
        list(ex.map(build_steady, todo, [recompute] * len(todo)))


def preload_steady(f: dict, rid: str) -> None:
    """Attach a recording's cached steady-removed spectra to `f` as read-only memory maps,
    sharing one physical copy across every worker process."""
    for k in BACKGROUND:
        f[f"_steady_{k}"] = np.load(steady_path(rid, k), mmap_mode="r")


def steady_removed(f: dict, key: str) -> np.ndarray:
    """A recording's `tone_spec` or `accel_spec` (features/frames.py) as the tables are
    fitted on and applied to: with BACKGROUND taken out. Read-only, cached as float32."""
    pre = f.get(f"_steady_{key}")
    if pre is not None:
        return pre
    spec = f[key]
    hit = _steady.get(id(spec))
    if hit is not None and hit[0]() is spec:
        return hit[1]
    out = subtract_background(spec, *BACKGROUND[key]).astype(np.float32)
    out.flags.writeable = False
    k = id(spec)
    _steady[k] = (weakref.ref(spec, lambda _: _steady.pop(k, None)), out)
    return out
