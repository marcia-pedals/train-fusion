"""EN 12299-style continuous ride comfort pipeline.

Takes a finished cross-validation run (`data/phone-sensor-fusion/eval/runs/<run>/`) and
each ride's raw IMU + cached stage-1 features (`features/<id>.frames.npz`), computes
frequency-weighted 5-second continuous comfort (C_Cx, C_Cy, C_Cz, and 3-axis combined C_C)
in the train's body frame, associates each sample to track position `s_m` on its track
(`sb` or `nb`), bins onto a uniform spatial grid, and writes `<run>/comfort.json` for
psf-view's Comfort page.

    python -m comfort                 # newest CV run
    python -m comfort --run NAME      # specific CV run
    python -m comfort --jobs 4        # worker processes (default: one per core)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import polars as pl

from comfort.filters import apply_weighting, discrete_event_pde, moving_rms, wb_sos, wd_sos
from comfort.joint import fit_joint_profile
from common import parallel, paths
from common.dsp import integrate_gyro, quat_conj, quat_mul, quat_rotate
from common.recording import Recording
from features import frames, motion, phone_state
from labels.frames import MOVING
from maps import track as trackmod
from model import along, emissions

AXES = ("x", "y", "z", "xyz")
AGGS = ("inferred", "p10", "p50", "p90", "mean")
WIN_S = 5.0  # EN 12299 continuous comfort RMS window (seconds)
EVAL_STEP_S = 0.25  # 4 Hz evaluation of the 5 s moving RMS
MTVV_WIN_S = 1.0  # ISO 2631-1 MTVV transient RMS window (seconds)
PDE_WIN_S = 2.0  # EN 12299 Clause 8 discrete-event window (seconds)
TRANSIENT_STEP_S = 0.10  # 10 Hz evaluation for MTVV and P_DE so narrow impulses aren't missed
BIN_M = 25.0  # spatial bin width along each track (metres)
MIN_SPEED_MS = 1.0  # exclude standing seconds at stations from track comfort bins
RESTING_PAD_S = 5  # require at least this many fully-resting seconds on each side
G = frames.G
IMU_FS = frames.IMU_FS


def latest_run() -> Path:
    """Most recently written finished run in `paths.RUNS`."""
    candidates = []
    if paths.RUNS.exists():
        for d in paths.RUNS.iterdir():
            m = d / "meta.json"
            if m.is_file():
                try:
                    meta = json.loads(m.read_text())
                    candidates.append((meta.get("written", ""), d))
                except Exception:
                    pass
    if not candidates:
        raise SystemExit(f"no finished CV runs found in {paths.RUNS}; run `just psf` first")
    candidates.sort(key=lambda pair: pair[0], reverse=True)
    return candidates[0][1]


def resolve_run(name: str | None) -> Path:
    if not name:
        return latest_run()
    run = paths.RUNS / name
    if not (run / "meta.json").is_file():
        raise SystemExit(f"run not found or unfinished: {run}")
    return run


def _train_axes_gyro_frame(f: dict, meta: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct per-second orthonormal train axes `(u3_along, c3_lat, up_vert)` in the
    offline gyro frame (`acc_frame`, `frame_q`) and the calm-stop mask `calm_stop` from
    stage-1 features + CV smoothed results.

    Mirrors the hindsight pass of `model/infer.py` without re-running the HMM.
    """
    T = int(meta["T"])
    hz = motion.horizontal(f)
    e1_h, e2_h = hz["e1"][:T].astype(float), hz["e2"][:T].astype(float)
    up = np.cross(e1_h, e2_h)
    up /= np.maximum(np.linalg.norm(up, axis=1, keepdims=True), 1e-9)
    if T <= 1:
        return e1_h, e2_h, up, np.zeros(T, bool)

    acc_off = f["acc_frame"][:T].astype(float)
    fq = f["frame_q"][:T].astype(float)
    dq_off = quat_mul(fq[1:], quat_conj(fq[:-1]))
    turn_off = along.turned(fq)
    C3_a_off = f["sway_cov_frame"][:T].astype(float)
    C3_g_off = f["roll_cov_frame"][:T].astype(float)

    series = meta["series"]
    v_s = np.asarray(series["v_smooth"], float)
    v_sd = np.asarray(series["v_smooth_sd"], float)
    mode_s = np.asarray(series["mode_smooth"], float)
    p_mov = mode_s[:, MOVING]
    phone = np.asarray(series["phone"], int)

    turning_1s = 10.0 ** np.asarray(f["gyro_rms"][:T], float)
    turning = np.maximum(turning_1s, np.r_[turning_1s[1:], turning_1s[-1]])
    chime_edge = float(meta["chime_edges"][0])
    open_ch_2s, close_ch_2s, cc_any, any_chime_20 = along.chime_flags(
        f["open_chime"][:T], f["close_chime"][:T], chime_edge,
    )

    is_stop_off = np.zeros(T, bool)
    u3_off = np.full((T, 3), np.nan)
    u_nem_off = np.full((T, 3), np.nan)
    cal_off = along.Live(np.array([0.0]), acc_off[0], emissions.ACCEL_OUTLIER)
    seen_ch = False
    for t in range(T - 1):
        if any_chime_20[t]:
            seen_ch = True
        cal_off.step(
            t, (acc_off[t] + acc_off[t + 1]) * 0.5, acc_off[t],
            C3_a_off[t], C3_g_off[t], float(turning[t]), float(turn_off[t]),
            int(phone[t]), int(phone[t - 1]) if t > 0 else int(phone[t]),
            dq_off[t - 1] if t > 0 else None,
            bool(open_ch_2s[t]), bool(close_ch_2s[t]), bool(cc_any[t]),
            bool(any_chime_20[t]), seen_ch, float(v_s[t]), float(p_mov[t]), all_dv=False,
        )
        is_stop_off[t] = cal_off.is_stop
        if cal_off.u_nem is not None:
            u_nem_off[t] = cal_off.u_nem_frame
        if cal_off.u_nem is not None and abs(cal_off.s_score) > 0.3:
            u_c = cal_off.u_nem if cal_off.s_score > 0.0 else -cal_off.u_nem
            u3_off[t] = u_c[0] * cal_off.e1 + u_c[1] * cal_off.e2
        elif math.hypot(float(cal_off.early_vec[0]), float(cal_off.early_vec[1])) > 0.6:
            ev = cal_off.early_vec / math.hypot(float(cal_off.early_vec[0]), float(cal_off.early_vec[1]))
            u3_off[t] = ev[0] * cal_off.e1 + ev[1] * cal_off.e2

    has_u = bool(np.isfinite(u3_off[:, 0]).any())
    if not has_u:
        vu = np.isfinite(u_nem_off[:, 0])
        if vu.any():
            u3_off[vu] = u_nem_off[vu]
            has_u = True

    if has_u:
        u3_off = along.fill_heading_3d(u3_off, phone, dq_off)
        _, _, u3_off, _ = along.smooth_along(
            acc_off, turning_1s, turning, turn_off, is_stop_off, u3_off,
            v_s, v_sd, p_mov, sign_threshold=0.0, per_leg_flip=True, up_override=up,
        )
        # Re-orthogonalize against `up` so (u3, c3, up) is strictly orthonormal.
        u3 = u3_off - (u3_off * up).sum(axis=1, keepdims=True) * up
        un = np.linalg.norm(u3, axis=1, keepdims=True)
        u3 = np.where(un > 0.1, u3 / np.maximum(un, 1e-9), e1_h)
    else:
        u3 = e1_h

    c3 = np.cross(up, u3)
    c3 /= np.maximum(np.linalg.norm(c3, axis=1, keepdims=True), 1e-9)
    calm_stop = is_stop_off & (turning_1s < along.CALM_TURNING)
    return u3, c3, up, calm_stop


def _remove_slow_lateral_drift(ay: np.ndarray, calm_stop: np.ndarray, f: dict, T: int) -> np.ndarray:
    """Remove slow gyro-frame gravity leak from 100 Hz lateral acceleration `ay` (m/s^2)
    while preserving 5-30 s quasi-static curving lateral acceleration for EN 12299 P_DE."""
    n = len(ay)
    ay_1s = frames.per_second(ay[:, None], IMU_FS, T)[:, 0].astype(float)
    turning_1s = 10.0 ** np.asarray(f["gyro_rms"][:T], float)
    turn = along.turned(f["frame_q"][:T].astype(float))
    r_lat = np.where(calm_stop, 0.03 ** 2, 0.25 ** 2 + (along.ZERO_SD_PER_RAD_S * turning_1s) ** 2)
    q_lat = along.ZERO_WALK ** 2 + (along.ZERO_WALK_PER_RAD * turn) ** 2
    drift_1s = along.smooth_walk(ay_1s, r_lat, q_lat)
    ts = np.arange(n, dtype=float) / IMU_FS
    tc = np.arange(T, dtype=float) + 0.5
    return ay - np.interp(ts, tc, drift_1s)


def _project_to_train_axes(a_fr: np.ndarray, u3: np.ndarray, c3: np.ndarray, up: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Interpolate per-second orthonormal train axes `(u3, c3, up)` to 100 Hz sample times
    and project gyro-frame acceleration `a_fr` ([N, 3], m/s^2) onto `(x, y, z)`."""
    n = len(a_fr)
    T = len(up)
    ts = np.arange(n, dtype=float) / IMU_FS
    tc = np.arange(T, dtype=float) + 0.5

    up_h = np.stack([np.interp(ts, tc, up[:, k]) for k in range(3)], axis=1)
    up_h /= np.maximum(np.linalg.norm(up_h, axis=1, keepdims=True), 1e-9)

    u3_h = np.stack([np.interp(ts, tc, u3[:, k]) for k in range(3)], axis=1)
    u3_h -= (u3_h * up_h).sum(axis=1, keepdims=True) * up_h
    u3_h /= np.maximum(np.linalg.norm(u3_h, axis=1, keepdims=True), 1e-9)

    c3_h = np.cross(up_h, u3_h)
    ax = (a_fr * u3_h).sum(axis=1)
    ay = (a_fr * c3_h).sum(axis=1)
    az = (a_fr * up_h).sum(axis=1)
    return ax, ay, az


def fully_resting_mask(phone: np.ndarray, pad_s: int = RESTING_PAD_S) -> np.ndarray:
    """Boolean mask of seconds where the phone is RESTING throughout `[t - pad_s, t + pad_s]`
    (inclusive, so any time inside second `t` has at least `pad_s` full seconds of resting on
    each side). Out-of-bounds edges count as not resting."""
    resting = np.asarray(phone) == phone_state.RESTING
    if pad_s <= 0:
        return resting.copy()
    k = 2 * pad_s + 1
    if len(resting) < k:
        return np.zeros(len(resting), dtype=bool)
    return np.convolve(resting.astype(np.int32), np.ones(k, dtype=np.int32), mode="same") == k


def leg_positions(v_smooth: np.ndarray, legs: list[dict], tr: trackmod.Line, direction: int,
                  t_eval: np.ndarray) -> np.ndarray:
    """Map evaluation times `t_eval` (seconds) to track distance `s_m` on `tr.profile(direction)`
    using each leg's start/end stations and CV smoothed speed `v_smooth` scaled to map leg
    distance. Returns NaN outside the ride's legs."""
    T = len(v_smooth)
    cum_d = np.r_[0.0, np.cumsum(np.maximum(v_smooth, 0.0))]
    t_grid = np.arange(T + 1, dtype=float)
    stand = tr.stand(direction)
    st_idx = {name: i for i, name in enumerate(tr.stations)}

    s_out = np.full(len(t_eval), np.nan, dtype=float)
    for leg in legs:
        t0 = float(leg["t_from_s"])
        t1 = float(leg["t_to_s"])
        if not (t1 > t0):
            continue
        ia = st_idx.get(leg["from_station"])
        ib = st_idx.get(leg["to_station"])
        if ia is None or ib is None:
            continue
        sa, sb = float(stand[ia]), float(stand[ib])
        if not (np.isfinite(sa) and np.isfinite(sb)):
            continue
        m = (t_eval >= t0) & (t_eval <= t1)
        if not m.any():
            continue
        d0 = float(np.interp(t0, t_grid, cum_d))
        d1 = float(np.interp(t1, t_grid, cum_d))
        dtot = d1 - d0
        if dtot > 1.0:
            frac = (np.interp(t_eval[m], t_grid, cum_d) - d0) / dtot
        else:
            frac = (t_eval[m] - t0) / (t1 - t0)
        s_out[m] = sa + np.clip(frac, 0.0, 1.0) * (sb - sa)
    return s_out


def bin_ride_series(s_eval: np.ndarray, vals: dict[str, np.ndarray], valid: np.ndarray,
                    n_bins: int, bin_m: float = BIN_M, reducer: str = "mean") -> dict[str, np.ndarray]:
    """Bin per-axis comfort samples into uniform `[k*bin_m, (k+1)*bin_m)` bins using
    `reducer` (`"mean"` for continuous comfort, `"max"` for transient MTVV and P_DE).
    Returns `{axis: [n_bins] float}` with NaN in bins without valid samples."""
    ok = valid & np.isfinite(s_eval)
    if not ok.any():
        return {ax: np.full(n_bins, np.nan) for ax in vals}
    idx = np.floor(s_eval[ok] / bin_m).astype(int)
    in_range = (idx >= 0) & (idx < n_bins)
    idx = idx[in_range]
    counts = np.bincount(idx, minlength=n_bins)
    out = {}
    for ax, arr in vals.items():
        v = arr[ok][in_range]
        if reducer == "max":
            res = np.full(n_bins, -np.inf, dtype=float)
            np.maximum.at(res, idx, v)
            out[ax] = np.where(counts > 0, res, np.nan)
        else:
            sums = np.bincount(idx, weights=v, minlength=n_bins)
            out[ax] = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
    return out


def compute_ride(args: tuple[str, Path, list[dict]]) -> dict | None:
    """Compute EN 12299 continuous comfort binned along track position for one ride."""
    rid, run, ride_legs = args
    meta_path = run / "rides" / rid / "meta.json"
    if not meta_path.is_file() or not ride_legs:
        return None
    meta = json.loads(meta_path.read_text())
    tr = trackmod.load()
    st_idx = {name: i for i, name in enumerate(tr.stations)}
    first_st = ride_legs[0]["from_station"]
    last_st = ride_legs[-1]["to_station"]
    if first_st not in st_idx or last_st not in st_idx or st_idx[first_st] == st_idx[last_st]:
        return None
    direction = trackmod.SOUTH if st_idx[last_st] > st_idx[first_st] else trackmod.NORTH
    track_key = "sb" if direction == trackmod.SOUTH else "nb"

    f = frames.load(rid, check=False, exclude=("tone_spec", "accel_spec"))
    u3, c3, up, calm_stop = _train_axes_gyro_frame(f, meta)

    # Load 100 Hz raw IMU and rotate into the exact same offline gyro frame as features/frames.py.
    rec = Recording(rid)
    ta, a_raw = rec.accel
    tg, g_raw = rec.gyro
    a = frames.uniform_imu(ta, a_raw)
    g = frames.uniform_imu(tg, g_raw)
    rec.__dict__.pop("accel", None)
    rec.__dict__.pop("gyro", None)
    n = min(len(a), len(g))
    if n < int(WIN_S * IMU_FS):
        return None
    q = integrate_gyro(g[:n] - frames.whole_bias(g[:n]), IMU_FS)
    a_fr = quat_rotate(q, a[:n]) * G  # m/s^2 in offline gyro frame

    ax, ay, az = _project_to_train_axes(a_fr, u3, c3, up)
    sos_d = wd_sos(IMU_FS)
    sos_b = wb_sos(IMU_FS)
    ax_w = apply_weighting(ax, sos_d)
    ay_w = apply_weighting(ay, sos_d)
    az_w = apply_weighting(az, sos_b)

    # Require at least RESTING_PAD_S fully-resting seconds on each side, and moving speed.
    v_smooth = np.asarray(meta["series"]["v_smooth"], float)
    phone_arr = np.asarray(meta["series"]["phone"], int)
    T = len(v_smooth)
    resting_ok = fully_resting_mask(phone_arr, RESTING_PAD_S)

    prof = tr.profile(direction)
    n_bins = int(math.ceil(float(prof.s[-1]) / BIN_M))

    def _valid_at(t_ev: np.ndarray) -> np.ndarray:
        sec = np.clip(np.floor(t_ev).astype(int), 0, T - 1)
        return resting_ok[sec] & (v_smooth[sec] >= MIN_SPEED_MS)

    # 1. EN 12299 continuous comfort (5 s RMS, mean per 25 m bin)
    win_n = int(round(WIN_S * IMU_FS))
    step_n = int(round(EVAL_STEP_S * IMU_FS))
    centers, cx = moving_rms(ax_w, win_n, step_n)
    _, cy = moving_rms(ay_w, win_n, step_n)
    _, cz = moving_rms(az_w, win_n, step_n)
    cxyz = np.sqrt(cx * cx + cy * cy + cz * cz)
    t_eval = centers / IMU_FS
    s_eval = leg_positions(v_smooth, ride_legs, tr, direction, t_eval)
    binned = bin_ride_series(s_eval, {"x": cx, "y": cy, "z": cz, "xyz": cxyz}, _valid_at(t_eval), n_bins, BIN_M)

    # 2. ISO 2631-1 MTVV (1 s running RMS, max per 25 m bin)
    m_win = int(round(MTVV_WIN_S * IMU_FS))
    m_step = int(round(TRANSIENT_STEP_S * IMU_FS))
    m_centers, mx = moving_rms(ax_w, m_win, m_step)
    _, my = moving_rms(ay_w, m_win, m_step)
    _, mz = moving_rms(az_w, m_win, m_step)
    mxyz = np.sqrt(mx * mx + my * my + mz * mz)
    t_mtvv = m_centers / IMU_FS
    s_mtvv = leg_positions(v_smooth, ride_legs, tr, direction, t_mtvv)
    mtvv_binned = bin_ride_series(
        s_mtvv, {"x": mx, "y": my, "z": mz, "xyz": mxyz}, _valid_at(t_mtvv), n_bins, BIN_M, reducer="max",
    )

    # 3. EN 12299 Clause 8 Comfort on Discrete Events P_DE (2 s lateral, max per 25 m bin, %)
    ay_cal = _remove_slow_lateral_drift(ay, calm_stop, f, T)
    p_centers, pde = discrete_event_pde(ay_cal, IMU_FS, win_s=PDE_WIN_S, step_s=TRANSIENT_STEP_S)
    t_pde = p_centers / IMU_FS
    s_pde = leg_positions(v_smooth, ride_legs, tr, direction, t_pde)
    pde_binned = bin_ride_series(
        s_pde, {"pde": pde}, _valid_at(t_pde), n_bins, BIN_M, reducer="max",
    )["pde"]

    # Determine dominant phone state across the ride's legs for display in the selector.
    leg_phones = [l.get("phone", "resting") for l in ride_legs]
    dom_phone = max(set(leg_phones), key=leg_phones.count) if leg_phones else "resting"

    return {
        "id": rid,
        "track": track_key,
        "from_station": first_st,
        "to_station": last_st,
        "phone": dom_phone,
        "binned": binned,
        "mtvv_binned": mtvv_binned,
        "pde_binned": pde_binned,
    }


def _round_list(arr: np.ndarray, nd: int = 3) -> list[float | None]:
    return [None if not np.isfinite(v) else round(float(v), nd) for v in arr]


def _agg_matrix(mat: np.ndarray, nd: int = 3) -> dict[str, list[float | None]]:
    n_bins = mat.shape[1]
    p10 = np.full(n_bins, np.nan)
    p50 = np.full(n_bins, np.nan)
    p90 = np.full(n_bins, np.nan)
    mean = np.full(n_bins, np.nan)
    counts = np.sum(np.isfinite(mat), axis=0) if mat.shape[0] else np.zeros(n_bins, int)
    for k in np.flatnonzero(counts > 0):
        col = mat[:, k]
        col = col[np.isfinite(col)]
        if len(col):
            q10, q50, q90 = np.percentile(col, [10, 50, 90])
            p10[k], p50[k], p90[k] = q10, q50, q90
            mean[k] = float(np.mean(col))
    return {
        "p10": _round_list(p10, nd),
        "p50": _round_list(p50, nd),
        "p90": _round_list(p90, nd),
        "mean": _round_list(mean, nd),
    }


def aggregate_track(ride_results: list[dict], tr: trackmod.Line, direction: int, bin_m: float = BIN_M) -> dict:
    """Pack one track's (`sb` or `nb`) rides, spatial station list, and cross-ride
    p10/p50/p90/mean aggregates into the JSON structure for the viewer."""
    prof = tr.profile(direction)
    length_m = float(prof.s[-1])
    n_bins = int(math.ceil(length_m / bin_m))
    stand = tr.stand(direction)
    stations = [
        {"name": name, "s_m": round(float(s), 1)}
        for name, s in zip(tr.stations, stand)
        if np.isfinite(s)
    ]

    ride_results = sorted(ride_results, key=lambda r: r["id"], reverse=True)
    n_rides = len(ride_results)
    stacks = {ax: np.full((n_rides, n_bins), np.nan, dtype=float) for ax in AXES}
    mtvv_stacks = {ax: np.full((n_rides, n_bins), np.nan, dtype=float) for ax in AXES}
    pde_stack = np.full((n_rides, n_bins), np.nan, dtype=float)
    for idx, r in enumerate(ride_results):
        for ax in AXES:
            stacks[ax][idx] = r["binned"][ax]
            if "mtvv_binned" in r:
                mtvv_stacks[ax][idx] = r["mtvv_binned"][ax]
        if "pde_binned" in r:
            pde_stack[idx] = r["pde_binned"]

    counts = np.sum(np.isfinite(stacks["xyz"]), axis=0) if n_rides else np.zeros(n_bins, int)
    agg: dict[str, dict[str, list[float | None]]] = {a: {} for a in AGGS}
    mtvv_agg: dict[str, dict[str, list[float | None]]] = {a: {} for a in AGGS}
    gains_by_ax: dict[str, np.ndarray] = {}
    mtvv_gains_by_ax: dict[str, np.ndarray] = {}
    for ax in AXES:
        a_res = _agg_matrix(stacks[ax], nd=3)
        m_res = _agg_matrix(mtvv_stacks[ax], nd=3)
        inf_prof, inf_gains, _ = fit_joint_profile(stacks[ax])
        mtvv_prof, mtvv_gains, _ = fit_joint_profile(mtvv_stacks[ax])
        gains_by_ax[ax] = inf_gains
        mtvv_gains_by_ax[ax] = mtvv_gains
        agg["inferred"][ax] = _round_list(inf_prof, nd=3)
        mtvv_agg["inferred"][ax] = _round_list(mtvv_prof, nd=3)
        for a in ("p10", "p50", "p90", "mean"):
            agg[a][ax] = a_res[a]
            mtvv_agg[a][ax] = m_res[a]
    pde_agg = _agg_matrix(pde_stack, nd=2)

    rides_out = []
    for idx, r in enumerate(ride_results):
        finite = np.isfinite(r["binned"]["xyz"])
        if "mtvv_binned" in r:
            finite = finite | np.isfinite(r["mtvv_binned"]["xyz"])
        if not finite.any():
            continue
        nz = np.flatnonzero(finite)
        i0, i1 = int(nz[0]), int(nz[-1]) + 1
        row = {
            "id": r["id"],
            "from_station": r["from_station"],
            "to_station": r["to_station"],
            "phone": r["phone"],
            "i0": i0,
            "gain": {ax: round(float(gains_by_ax[ax][idx]), 3) for ax in AXES},
            **{ax: _round_list(r["binned"][ax][i0:i1]) for ax in AXES},
        }
        if "mtvv_binned" in r:
            row["mtvv_gain"] = {ax: round(float(mtvv_gains_by_ax[ax][idx]), 3) for ax in AXES}
            for ax in AXES:
                row[f"mtvv_{ax}"] = _round_list(r["mtvv_binned"][ax][i0:i1])
        if "pde_binned" in r:
            row["pde"] = _round_list(r["pde_binned"][i0:i1], nd=2)
        rides_out.append(row)

    return {
        "length_m": round(length_m, 1),
        "n_bins": n_bins,
        "stations": stations,
        "n": counts.astype(int).tolist(),
        "agg": agg,
        "mtvv_agg": mtvv_agg,
        "pde_agg": pde_agg,
        "rides": rides_out,
    }


def export(run: Path, jobs: int = 1) -> Path:
    """Run the comfort pipeline for CV `run`, writing `<run>/comfort.json`."""
    legs_path = run / "legs.parquet"
    if not legs_path.is_file():
        raise SystemExit(f"missing {legs_path}; run the CV pipeline first")
    legs_df = pl.read_parquet(legs_path).filter(pl.col("variant") == "all measurements")
    by_ride: dict[str, list[dict]] = {}
    for row in legs_df.sort(["ride", "leg"]).iter_rows(named=True):
        by_ride.setdefault(row["ride"], []).append(row)

    ride_ids = sorted(by_ride)
    work = [(rid, run, by_ride[rid]) for rid in ride_ids]
    n_jobs = max(1, min(jobs, len(work))) if work else 1
    print(f"comfort: {len(work)} ride(s) from run {run.name}" + (f", {n_jobs} at a time" if n_jobs > 1 else ""),
          flush=True)

    results = []
    if n_jobs == 1:
        for item in work:
            r = compute_ride(item)
            if r is not None:
                results.append(r)
    else:
        with parallel.pool(n_jobs) as ex:
            for r in ex.map(compute_ride, work):
                if r is not None:
                    results.append(r)

    tr = trackmod.load()
    by_track = {"sb": [r for r in results if r["track"] == "sb"],
                "nb": [r for r in results if r["track"] == "nb"]}
    payload = {
        "run": run.name,
        "bin_m": BIN_M,
        "win_s": WIN_S,
        "mtvv_win_s": MTVV_WIN_S,
        "pde_win_s": PDE_WIN_S,
        "min_speed_ms": MIN_SPEED_MS,
        "resting_pad_s": RESTING_PAD_S,
        "axes": list(AXES),
        "tracks": {
            "sb": aggregate_track(by_track["sb"], tr, trackmod.SOUTH, BIN_M),
            "nb": aggregate_track(by_track["nb"], tr, trackmod.NORTH, BIN_M),
        },
    }
    out = run / "comfort.json"
    out.write_text(json.dumps(payload, separators=(",", ":")))
    n_sb = len(payload["tracks"]["sb"]["rides"])
    n_nb = len(payload["tracks"]["nb"]["rides"])
    print(f"wrote {out} (sb: {n_sb} rides, nb: {n_nb} rides)", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description="Compute EN 12299 continuous comfort for a CV run.")
    ap.add_argument("--run", help="CV run name in data/phone-sensor-fusion/eval/runs/ (default: newest)")
    ap.add_argument("--jobs", type=int, default=parallel.default_jobs(),
                    help="rides processed at once (default: one per core); 1 runs serially")
    args = ap.parse_args()
    if args.jobs < 1:
        raise SystemExit("--jobs: at least 1")
    export(resolve_run(args.run), jobs=args.jobs)


if __name__ == "__main__":
    main()
