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
V_EDGES = np.array([5.0, 10.0, 15.0, 20.0, 25.0, 30.0])  # m/s bands (plus below / above)
DETUNE = np.array([0.62, 0.71, 0.8, 0.88, 1.13, 1.21, 1.33, 1.46])
MIN_V = 1.0  # labelled speeds below this aren't used
PEAK_MIN_V = 8.0  # the ratio spectrum is averaged over frames faster than this
PEAK_PROMINENCE_DB = 1.0
MAX_PARTIALS = 4
SMOOTH = 2.0  # pseudo-count per table cell
LLR_CLIP = (-2.0, 5.0)
MIN_FRAMES = 200  # fewer labelled frames than this: no feature


def _sample(spec, f, freq):
    """spec[t, bin nearest freq[t]]; nan where freq is outside the spectrum."""
    df = f[1] - f[0]
    idx = np.round(freq / df).astype(int)
    ok = (idx >= 1) & (idx < len(f))
    out = np.full(len(freq), np.nan)
    out[ok] = spec[np.flatnonzero(ok), idx[ok]]
    return out


def ratio_spectrum(spec, f, v, ratios):
    """Mean line prominence at f = ratio * v over the frames given."""
    spec = np.ascontiguousarray(spec)
    flat = spec.ravel()
    n, F = spec.shape
    row_off = np.arange(n, dtype=np.intp) * F
    v_df = v / (f[1] - f[0])
    has_nan = bool(np.isnan(spec).any())
    out = np.empty(len(ratios), dtype=float)
    chunk = 32
    for i in range(0, len(ratios), chunk):
        r = ratios[i:i + chunk]
        idx = np.rint(r[:, None] * v_df[None, :]).astype(np.intp)
        ok = (idx >= 1) & (idx < F)
        vals = flat[row_off[None, :] + np.where(ok, idx, 0)]
        if has_nan:
            ok &= np.isfinite(vals)
        cnt = ok.sum(axis=1)
        tot = np.where(ok, vals, 0.0).sum(axis=1, dtype=np.float64)
        out[i:i + chunk] = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
    return out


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


def fit(specs, f, vs, masks, ratio_range, ratio_step) -> dict | None:
    """specs: [T, F] per recording; vs: labelled speed; masks: frames to learn from."""
    spec = np.concatenate([s[m] for s, m in zip(specs, masks)])
    if spec.dtype != np.float32:
        spec = spec.astype(np.float32)
    v = np.concatenate([x[m] for x, m in zip(vs, masks)])
    keep = v >= MIN_V
    spec, v = spec[keep], v[keep]
    if len(v) < MIN_FRAMES:
        return None
    ratios = np.arange(ratio_range[0], ratio_range[1], ratio_step)
    fast = v >= PEAK_MIN_V
    rs = ratio_spectrum(spec[fast], f, v[fast], ratios)
    peaks, props = signal.find_peaks(rs, prominence=PEAK_PROMINENCE_DB)
    order = np.argsort(-props["prominences"])[:MAX_PARTIALS]
    chosen = sorted(_centroid(ratios, rs, peaks[i]) for i in order)
    vb = np.digitize(v, V_EDGES)
    nz, nv = len(Z_EDGES) + 1, len(V_EDGES) + 1
    tables = []
    for r in chosen:
        z = _sample(spec, f, r * v)
        ok = np.isfinite(z)
        on = np.bincount(vb[ok] * nz + np.digitize(z[ok], Z_EDGES), minlength=nv * nz).reshape(nv, nz).astype(float)
        off = np.zeros((nv, nz))
        for d in DETUNE:
            z = _sample(spec, f, r * v * d)
            ok = np.isfinite(z)
            off += np.bincount(vb[ok] * nz + np.digitize(z[ok], Z_EDGES), minlength=nv * nz).reshape(nv, nz)
        p_on = (on + SMOOTH) / (on + SMOOTH).sum(axis=1, keepdims=True)
        p_off = (off + SMOOTH) / (off + SMOOTH).sum(axis=1, keepdims=True)
        # more prominence can't be less evidence: per speed band, the non-decreasing
        # table closest to the raw log-ratios (weighted by how many frames each cell has),
        # then shifted so that a spectrum without the partial averages a ratio of 1
        llr = np.stack([_isotonic(np.log(p_on[b] / p_off[b]), on[b] + off[b] / len(DETUNE) + SMOOTH)
                        for b in range(nv)])
        llr -= np.log(np.sum(p_off * np.exp(llr), axis=1, keepdims=True))
        # a speed band with hardly any data says nothing
        llr[on.sum(axis=1) < 30] = 0.0
        tables.append(np.clip(llr, *LLR_CLIP).round(3).tolist())
    return {"ratios": chosen, "llr": tables, "n_frames": int(len(v)),
            "ratio_spectrum_peaks": [(float(ratios[p]), float(rs[p])) for p in peaks]}


def apply(p: dict | None, spec, f, v_grid, pooled_bins: int = 0) -> np.ndarray:
    """log p(spectrum | v) - log p(spectrum | no lines), [T, len(v_grid)].

    `pooled_bins`: the spectrum is already max-pooled over +- this many bins. A grid speed
    stands for every speed within half a grid step, so each partial is looked up as the
    maximum over the bins that range of speeds covers, if that is wider."""
    out = np.zeros((len(spec), len(v_grid)))
    if p is None:
        return out
    df = f[1] - f[0]
    vb = np.digitize(v_grid, V_EDGES)
    spec = np.asarray(spec, dtype=np.float32)
    for r, table in zip(p["ratios"], p["llr"]):
        table = np.asarray(table)
        idx = np.round(r * v_grid / df).astype(int)
        ok = (idx >= 1) & (idx < len(f))
        extra = int(np.ceil(r * (v_grid[1] - v_grid[0]) / (2 * df))) - pooled_bins
        z = ndimage.maximum_filter1d(spec, 2 * extra + 1, axis=1) if extra > 0 else spec
        zb = np.digitize(z[:, idx[ok]], Z_EDGES)
        out[:, ok] += table[vb[ok][None, :], zb]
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
            if k0 == k1:
                bg[full_start:] = np.partition(win, k0, axis=-1)[..., k0]
            else:
                frac = np.float32(pos - k0)
                part = np.partition(win, (k0, k1), axis=-1)
                bg[full_start:] = (np.float32(1.0) - frac) * part[..., k0] + frac * part[..., k1]
    return (10 * np.log10(1 + np.maximum(e - bg, 0))).astype(spec.dtype)


_steady = {}  # id(spec) -> (weakref to spec, steady_removed of it as float32); an entry goes with its spec
_BG_JSON = json.dumps({k: list(v) for k, v in BACKGROUND.items()}, sort_keys=True)


def steady_path(rid: str):
    return paths.derived("features", f"{rid}.steady.npz")


def _steady_current(rid: str) -> bool:
    from features import frames
    sp, fp = steady_path(rid), frames.path(rid)
    if not sp.exists() or not fp.exists() or sp.stat().st_mtime < fp.stat().st_mtime:
        return False
    with np.load(sp) as z:
        return "settings" in z.files and str(z["settings"]) == _BG_JSON


def build_steady(rid: str, recompute: bool = False) -> None:
    """Cache steady-removed tone_spec and accel_spec for `rid` (uncompressed, keyed by
    BACKGROUND and newer than frames.npz) so CV workers don't recompute them per process."""
    if not recompute and _steady_current(rid):
        return
    from features import frames
    f = frames.load(rid, check=False)
    out = {k: subtract_background(f[k], *params) for k, params in BACKGROUND.items()}
    np.savez(steady_path(rid), settings=np.array(_BG_JSON), **out)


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
    """Attach a recording's cached steady-removed spectra to `f` (as float32, avoiding
    repeated float16 -> float32 casts in comb.fit and comb.apply)."""
    with np.load(steady_path(rid)) as z:
        for k in BACKGROUND:
            arr = z[k].astype(np.float32)
            arr.flags.writeable = False
            f[f"_steady_{k}"] = arr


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
