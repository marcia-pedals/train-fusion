"""Wheel-stop and wheel-start times at each station from the accelerometer in a local
gyro-stabilised frame (works on both resting and held phones), plus manual app wheel-tap
matching from meta.json (`wheel_start_stop_uptime_s`).

For each stop, the gyro is integrated locally across `[t_ref - 30 s, t_ref + 35 s]` (using
OS-calibrated `device_motion["rot"]` when available, else quiet-median bias-corrected raw
gyro). Calm frames during the dwell define local gravity and zero longitudinal acceleration;
the horizontal principal axis over braking/pull-away is sign-aligned so braking is negative
and traction is positive:

  t_arrive = end of the last >= 1.5 s braking run (`a_rel < -0.08 m/s^2`) before `t_open`
  t_depart = start of the first >= 1.5 s traction run (`a_rel > +0.08 m/s^2`) after `t_close_end`

Candidates where the local +-2 s gyro RMS exceeds `TURN_GATE` (0.35 rad/s: walking or
actively handling the phone) are rejected and left blank.

Any manual app wheel taps recorded in `meta.json` (`wheel_start_stop_uptime_s`) are also
matched to stops and printed alongside the accelerometer times (and written to separate
`t_arrive_manual` / `t_depart_manual` columns with `--write`). Manual departure taps carry
a ~0.55 s human reaction lag, so they are kept separate from `t_arrive` / `t_depart` as a
sensor-independent evaluation set.

    python -m labels.stop_times_accel <recording-id>
    python -m labels.stop_times_accel <recording-id> "<opens>" "<closes>"
    python -m labels.stop_times_accel <recording-id> --write
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import sys

import numpy as np
from scipy import signal

from common import paths
from common.dsp import integrate_gyro, quat_rotate
from common.recording import Recording
from labels import load

G = 9.80665
IMU_FS = 100.0
THRESH_MPS2 = 0.08
PEAK_MPS2 = 0.22       # real braking / traction must reach at least this within 4 s of edge
RUN_SAMPLES = 150      # 1.5 s at 100 Hz
RUN_MIN_HIT = 140      # allow <= 0.1 s brief dip inside the 1.5 s run
TURN_GATE = 0.35       # rad/s RMS within +-2 s; above this, phone handling masks the rail signal
DEP_SEARCH_S = 70.0    # search up to 70 s after t_close_end for delayed departures


@dataclass
class WheelTimes:
    t_arrive: float       # gated by turn < TURN_GATE (nan if rejected or not found)
    arr_turn: float       # rad/s RMS within +-2 s of raw_arrive
    t_depart: float       # gated by turn < TURN_GATE (nan if rejected or not found)
    dep_turn: float       # rad/s RMS within +-2 s of raw_depart
    raw_arrive: float = np.nan
    raw_depart: float = np.nan


def long_accel(rec: Recording, t0: float, t1: float, fc: float = 1.0):
    """(t, low-passed horizontal acceleration along its principal axis, in g) over t0..t1.
    Used by labels/build_speed.py for resting-phone leg integration."""
    t, a = rec.accel
    m = (t >= t0) & (t <= t1)
    t, a = t[m], a[m]
    g = np.median(a, axis=0)
    up = g / np.linalg.norm(g)
    al = signal.sosfiltfilt(signal.butter(2, fc, fs=100, output="sos"), a - g, axis=0)
    horiz = al - np.outer(al @ up, up)
    _, v = np.linalg.eigh(np.cov(horiz.T))
    return t, horiz @ v[:, -1], v[:, -1], up


def _gyro_source(rec: Recording) -> tuple[np.ndarray, np.ndarray, bool]:
    if rec.has("device_motion"):
        dm = rec.device_motion
        return dm["t"], dm["rot"], True
    tg, g = rec.gyro
    return tg, g, False


def _edge_gyro_long_accel(
    rec: Recording,
    w0: float,
    w1: float,
    ref_lo: float,
    ref_hi: float,
    act_lo: float,
    act_hi: float,
    want_positive: bool,
    ta_a: tuple[np.ndarray, np.ndarray] | None = None,
    tg_g_dm: tuple[np.ndarray, np.ndarray, bool] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Compute 100 Hz sign-aligned longitudinal acceleration (m/s^2, locally dwell-zeroed)
    and gyro norm (rad/s) in a short local gyro-stabilised window around one edge."""
    ta, a = ta_a if ta_a is not None else rec.accel
    tg, g, has_dm = tg_g_dm if tg_g_dm is not None else _gyro_source(rec)
    w0 = max(0.0, float(w0))
    w1 = min(float(ta[-1]), float(w1))
    if w1 - w0 < 5.0:
        return None
    grid = np.arange(w0, w1, 1.0 / IMU_FS)
    a100 = np.stack([np.interp(grid, ta, a[:, i]) for i in range(3)], axis=1)
    g100 = np.stack([np.interp(grid, tg, g[:, i]) for i in range(3)], axis=1)
    dm_m = (grid >= ref_lo) & (grid <= ref_hi)
    if dm_m.sum() < 40:
        return None
    gm0 = np.linalg.norm(g100, axis=1)
    if not has_dm:
        qmask = gm0 <= np.quantile(gm0, 0.25)
        if qmask.sum() > 50:
            g100 = g100 - np.median(g100[qmask], axis=0)
    elif float(np.quantile(gm0, 0.95)) < 0.025 and float(np.max(np.std(g100[dm_m], axis=0))) < 0.003:
        # Truly stationary resting phone (std < 0.003 rad/s): zero out small residual OS
        # gyro warmup bias without touching gently-tilting held phones (std ~ 0.01+ rad/s).
        g100 = np.zeros_like(g100)

    q = integrate_gyro(g100, IMU_FS)
    af = quat_rotate(q, a100) * G
    af_lp = signal.sosfiltfilt(signal.butter(2, 1.0, fs=IMU_FS, output="sos"), af, axis=0)
    gm = np.linalg.norm(g100, axis=1)

    dm_calm = dm_m & (gm <= np.quantile(gm[dm_m], 0.5) + 0.02)
    ref_m = dm_calm if dm_calm.sum() >= 25 else dm_m

    g_dwell = np.median(af_lp[ref_m], axis=0)
    up = g_dwell / np.linalg.norm(g_dwell)
    da = af_lp - g_dwell
    horiz = da - np.outer(da @ up, up)
    hmag = np.linalg.norm(horiz, axis=1)

    act_base = (grid >= act_lo) & (grid <= act_hi) & (hmag < 2.2)
    # Focus PCA and sign-alignment on the single braking/traction episode adjacent to the stop
    # (last episode before arrival; first episode after departure) so later curves/braking in
    # a long search window cannot rotate the axis or flip its sign.
    act_strong = act_base & (hmag >= 0.20)
    act = act_base
    if act_strong.sum() >= 100:
        if want_positive:
            # First >= 1.0 s sustained motion run after c_end -> take [t_first, t_first + 18 s]
            run = np.convolve(act_strong.astype(int), np.ones(100, dtype=int), "valid") >= 90
            if run.any():
                t_ep = float(grid[int(np.argmax(run))])
                ep = act_strong & (grid >= t_ep) & (grid <= t_ep + 18.0)
                act = ep if ep.sum() >= 100 else act_strong
            else:
                act = act_strong
        else:
            # Last >= 1.0 s sustained motion run before t_open -> take [t_last - 18 s, t_last]
            run = np.convolve(act_strong.astype(int), np.ones(100, dtype=int), "valid") >= 90
            if run.any():
                t_ep = float(grid[int(np.flatnonzero(run)[-1]) + 99])
                ep = act_strong & (grid >= t_ep - 18.0) & (grid <= t_ep)
                act = ep if ep.sum() >= 100 else act_strong
            else:
                act = act_strong
    if act.sum() < 80:
        return None
    # Uncentered direction: during a single braking or traction episode, the median horizontal
    # acceleration vector points directly along the track (immune to lateral sway and sign flips).
    d_vec = np.median(horiz[act], axis=0)
    d_norm = float(np.linalg.norm(d_vec))
    if d_norm >= 0.12:
        axis = (d_vec / d_norm) if want_positive else (-d_vec / d_norm)
        along = horiz @ axis
    else:
        _, vecs = np.linalg.eigh(horiz[act].T @ horiz[act])
        along = horiz @ vecs[:, -1]
        med_act = float(np.median(along[act]))
        if (want_positive and med_act < 0) or ((not want_positive) and med_act > 0):
            along = -along

    rest = float(np.median(along[ref_m]))
    return grid, along - rest, gm


def local_gyro_long_accel(
    rec: Recording,
    t_open: float,
    t_close: float,
    t_close_end: float = np.nan,
    edge: str = "arrive",
    ta_a: tuple[np.ndarray, np.ndarray] | None = None,
    tg_g_dm: tuple[np.ndarray, np.ndarray, bool] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Compute 100 Hz sign-aligned longitudinal acceleration (m/s^2, dwell-zeroed) and gyro
    norm (rad/s) in a local gyro-stabilised frame for one stop edge (`edge="arrive"` or
    `edge="depart"`). Using separate short windows anchored to each chime eliminates gyro
    drift across long dwells."""
    c_end = t_close_end if np.isfinite(t_close_end) else t_close
    c_start = t_close if np.isfinite(t_close) else c_end
    if edge == "arrive":
        if not np.isfinite(t_open):
            return None
        ref_hi = min(t_open + 7.5, c_start - 0.5) if np.isfinite(c_start) and c_start > t_open + 2.0 else t_open + 7.5
        return _edge_gyro_long_accel(
            rec, t_open - 32.0, max(t_open + 9.0, ref_hi + 1.0),
            t_open + 0.5, ref_hi,
            t_open - 22.0, t_open - 1.5,
            want_positive=False, ta_a=ta_a, tg_g_dm=tg_g_dm,
        )
    if edge == "depart":
        if not np.isfinite(c_end):
            return None
        ref_lo = max(t_open + 0.5, c_end - 8.0) if np.isfinite(t_open) and c_end > t_open + 2.0 else c_end - 8.0
        return _edge_gyro_long_accel(
            rec, min(c_end - 10.0, ref_lo - 1.0), c_end + DEP_SEARCH_S + 5.0,
            ref_lo, c_end - 0.5,
            c_end + 1.0, c_end + DEP_SEARCH_S,
            want_positive=True, ta_a=ta_a, tg_g_dm=tg_g_dm,
        )
    raise ValueError(f"unknown edge {edge!r}")


def detect_wheel_times(
    rec: Recording,
    t_open: float,
    t_close: float,
    t_close_end: float = np.nan,
    turn_gate: float = TURN_GATE,
    ta_a: tuple[np.ndarray, np.ndarray] | None = None,
    tg_g_dm: tuple[np.ndarray, np.ndarray, bool] | None = None,
) -> WheelTimes:
    """Detect wheel-stop (`t_arrive`) and wheel-start (`t_depart`) around one stop using
    separate local gyro-stabilised arrival and departure windows."""
    c_end = t_close_end if np.isfinite(t_close_end) else t_close
    raw_a = a_turn = raw_d = d_turn = np.nan

    if np.isfinite(t_open):
        res_a = local_gyro_long_accel(rec, t_open, t_close, c_end, edge="arrive", ta_a=ta_a, tg_g_dm=tg_g_dm)
        if res_a is not None:
            grid, a_rel, gm = res_a
            under = (grid < t_open) & (grid > t_open - 25.0) & (a_rel < -THRESH_MPS2)
            if len(under) >= RUN_SAMPLES:
                run = np.convolve(under.astype(int), np.ones(RUN_SAMPLES, dtype=int), "valid") >= RUN_MIN_HIT
                idxs = np.flatnonzero(run)
                for idx in idxs[::-1]:
                    end_i = int(idx) + RUN_SAMPLES - 1
                    lo_i = max(0, end_i - int(4.0 * IMU_FS))
                    if float(np.min(a_rel[lo_i:end_i + 1])) <= -PEAK_MPS2:
                        raw_a = round(float(grid[end_i]), 2)
                        mq = (grid >= raw_a - 2.0) & (grid <= raw_a + 2.0)
                        a_turn = round(float(np.sqrt(np.mean(gm[mq] ** 2))), 3)
                        break

    if np.isfinite(c_end):
        res_d = local_gyro_long_accel(rec, t_open, t_close, c_end, edge="depart", ta_a=ta_a, tg_g_dm=tg_g_dm)
        if res_d is not None:
            grid, a_rel, gm = res_d
            over = (grid > c_end) & (grid < c_end + DEP_SEARCH_S) & (a_rel > THRESH_MPS2)
            if len(over) >= RUN_SAMPLES:
                run = np.convolve(over.astype(int), np.ones(RUN_SAMPLES, dtype=int), "valid") >= RUN_MIN_HIT
                idxs = np.flatnonzero(run)
                for idx in idxs:
                    st_i = int(idx)
                    hi_i = min(len(a_rel), st_i + int(4.0 * IMU_FS))
                    if float(np.max(a_rel[st_i:hi_i])) >= PEAK_MPS2:
                        raw_d = round(float(grid[st_i]), 2)
                        mq = (grid >= raw_d - 2.0) & (grid <= raw_d + 2.0)
                        d_turn = round(float(np.sqrt(np.mean(gm[mq] ** 2))), 3)
                        break

    arr = raw_a if (np.isfinite(raw_a) and a_turn < turn_gate) else np.nan
    dep = raw_d if (np.isfinite(raw_d) and d_turn < turn_gate) else np.nan
    return WheelTimes(arr, a_turn, dep, d_turn, raw_a, raw_d)


def refine_hold_bounds(
    rec: Recording,
    t_start: float,
    t_end: float,
    turn_gate: float = TURN_GATE,
    ta_a: tuple[np.ndarray, np.ndarray] | None = None,
    tg_g_dm: tuple[np.ndarray, np.ndarray, bool] | None = None,
) -> tuple[float, float, float, float]:
    """Refine a non-station hold's `(t_start, t_end)` using local gyro-frame braking/traction
    acceleration when calm. Returns `(new_start, start_turn, new_end, end_turn)`."""
    ta, a = ta_a if ta_a is not None else rec.accel
    tg, g, has_dm = tg_g_dm if tg_g_dm is not None else _gyro_source(rec)
    w0 = max(0.0, t_start - 25.0)
    w1 = min(float(ta[-1]), t_end + 25.0)
    if w1 - w0 < 10.0:
        return t_start, np.nan, t_end, np.nan

    grid = np.arange(w0, w1, 1.0 / IMU_FS)
    a100 = np.stack([np.interp(grid, ta, a[:, i]) for i in range(3)], axis=1)
    g100 = np.stack([np.interp(grid, tg, g[:, i]) for i in range(3)], axis=1)
    if not has_dm:
        gm0 = np.linalg.norm(g100, axis=1)
        qmask = gm0 <= np.quantile(gm0, 0.25)
        if qmask.sum() > 50:
            g100 = g100 - np.median(g100[qmask], axis=0)

    q = integrate_gyro(g100, IMU_FS)
    af = quat_rotate(q, a100) * G
    af_lp = signal.sosfiltfilt(signal.butter(2, 1.0, fs=IMU_FS, output="sos"), af, axis=0)
    gm = np.linalg.norm(g100, axis=1)

    dm_m = (grid >= t_start + 2.0) & (grid <= t_end - 2.0)
    if dm_m.sum() < 100:
        return t_start, np.nan, t_end, np.nan
    dm_calm = dm_m & (gm <= np.quantile(gm[dm_m], 0.4) + 0.02)
    ref_m = dm_calm if dm_calm.sum() >= 50 else dm_m

    g_dwell = np.median(af_lp[ref_m], axis=0)
    up = g_dwell / np.linalg.norm(g_dwell)
    da = af_lp - g_dwell
    horiz = da - np.outer(da @ up, up)

    act = (((grid >= t_start - 18.0) & (grid <= t_start - 1.0)) |
           ((grid >= t_end + 1.0) & (grid <= t_end + 18.0))) & (np.linalg.norm(horiz, axis=1) < 2.0)
    if act.sum() < 100:
        return t_start, np.nan, t_end, np.nan
    _, vecs = np.linalg.eigh(np.cov(horiz[act].T))
    along = horiz @ vecs[:, -1]
    b_m = (grid >= t_start - 12.0) & (grid <= t_start - 1.5)
    if b_m.any() and np.median(along[b_m]) > 0:
        along = -along
    a_rel = along - float(np.median(along[ref_m]))

    new_s, turn_s = t_start, np.nan
    under = (grid >= t_start - 15.0) & (grid <= t_start + 6.0) & (a_rel < -THRESH_MPS2)
    if len(under) >= RUN_SAMPLES:
        run = np.convolve(under.astype(int), np.ones(RUN_SAMPLES, dtype=int), "valid") >= RUN_MIN_HIT
        if run.any():
            cand = float(grid[int(np.flatnonzero(run)[-1]) + RUN_SAMPLES - 1])
            mq = (grid >= cand - 2.0) & (grid <= cand + 2.0)
            ts_turn = float(np.sqrt(np.mean(gm[mq] ** 2)))
            if ts_turn < turn_gate and abs(cand - t_start) <= 4.0:
                new_s, turn_s = round(cand, 2), round(ts_turn, 3)

    new_e, turn_e = t_end, np.nan
    over = (grid >= t_end - 6.0) & (grid <= t_end + 15.0) & (a_rel > THRESH_MPS2)
    if len(over) >= RUN_SAMPLES:
        run = np.convolve(over.astype(int), np.ones(RUN_SAMPLES, dtype=int), "valid") >= RUN_MIN_HIT
        if run.any():
            cand = float(grid[int(np.argmax(run))])
            mq = (grid >= cand - 2.0) & (grid <= cand + 2.0)
            te_turn = float(np.sqrt(np.mean(gm[mq] ** 2)))
            if te_turn < turn_gate and abs(cand - t_end) <= 4.0:
                new_e, turn_e = round(cand, 2), round(te_turn, 3)

    if new_e - new_s < 0.65 * (t_end - t_start):
        return t_start, np.nan, t_end, np.nan
    return new_s, turn_s, new_e, turn_e


def _fmt(v: float) -> str:
    return "" if not np.isfinite(v) else f"{v:.2f}"


def _stops_from_args(opens: list[float], closes: list[float]) -> list[load.Stop]:
    """Pair CLI open and close chime timestamps into temporary Stop records."""
    out: list[load.Stop] = []
    used_c: set[int] = set()
    for i, o in enumerate(opens):
        match = [(ci, c) for ci, c in enumerate(closes) if ci not in used_c and o < c <= o + 240.0]
        if match:
            ci, c = match[0]
            used_c.add(ci)
        else:
            c = np.nan
        out.append(load.Stop(f"Stop {i + 1}", np.nan, o, np.nan, c, c, np.nan))
    # Leading close chime with no open chime (boarded through already-open doors)
    first_o = opens[0] if opens else np.inf
    for ci, c in enumerate(closes):
        if ci not in used_c and c < first_o:
            out.insert(0, load.Stop("Stop 0", np.nan, np.nan, np.nan, c, c, np.nan))
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rid", help="Recording ID")
    ap.add_argument("opens", nargs="?", default=None, help="Space-separated open-chime start times (s)")
    ap.add_argument("closes", nargs="?", default=None, help="Space-separated close-chime end (or start) times (s)")
    ap.add_argument("--write", action="store_true",
                    help="Update t_arrive, t_depart, t_arrive_manual, t_depart_manual in stops.csv")
    ap.add_argument("--turn-gate", type=float, default=TURN_GATE,
                    help=f"Max +-2 s gyro RMS (rad/s) to accept accel wheel times (default {TURN_GATE})")
    args = ap.parse_args(argv)

    rec = Recording(args.rid)
    ta_a = rec.accel
    tg_g_dm = _gyro_source(rec)

    stops_path = paths.LABELS / args.rid / "stops.csv"
    if args.opens is None and args.closes is None:
        if not stops_path.exists():
            sys.exit(f"No {stops_path}; pass '<opens>' '<closes>' on the command line.")
        stop_list = load.stops(args.rid)
        from_csv = True
    else:
        opens = [float(v) for v in (args.opens or "").split()]
        closes = [float(v) for v in (args.closes or "").split()]
        stop_list = _stops_from_args(opens, closes)
        from_csv = False

    taps = load.manual_wheel_taps(args.rid)
    man_arr, man_dep, unmatched = load.match_manual_wheel_taps(taps, stop_list)

    print(f"## {args.rid}  (gyro={'device_motion' if tg_g_dm[2] else 'raw'}, turn_gate={args.turn_gate:.2f} rad/s, manual_taps={len(taps)})")
    results: list[WheelTimes] = []
    for i, st in enumerate(stop_list):
        if st.doors:
            wt = detect_wheel_times(rec, st.t_open, st.t_close, st.t_close_end,
                                    turn_gate=args.turn_gate, ta_a=ta_a, tg_g_dm=tg_g_dm)
        else:
            # Closed-door stop: preserve existing wheel times
            wt = WheelTimes(st.t_arrive, np.nan, st.t_depart, np.nan, st.t_arrive, st.t_depart)
        results.append(wt)

        a_flag = "" if np.isfinite(wt.t_arrive) or not np.isfinite(wt.raw_arrive) else f" [REJECT turn={wt.arr_turn:.2f}]"
        d_flag = "" if np.isfinite(wt.t_depart) or not np.isfinite(wt.raw_depart) else f" [REJECT turn={wt.dep_turn:.2f}]"
        man_s = ""
        if np.isfinite(man_arr[i]):
            da = f" ({man_arr[i] - wt.t_arrive:+.2f})" if np.isfinite(wt.t_arrive) else ""
            man_s += f"  man_arr {man_arr[i]:7.2f}{da}"
        if np.isfinite(man_dep[i]):
            dd = f" ({man_dep[i] - wt.t_depart:+.2f})" if np.isfinite(wt.t_depart) else ""
            man_s += f"  man_dep {man_dep[i]:7.2f}{dd}"
        print(f"  {st.station:22s} open {st.t_open:7.2f}  arr {wt.t_arrive:7.2f} (turn {wt.arr_turn:4.2f}){a_flag}"
              f"  close_end {st.t_close_end:7.2f}  dep {wt.t_depart:7.2f} (turn {wt.dep_turn:4.2f}){d_flag}{man_s}")

    if unmatched:
        print("  unmatched manual wheel taps:", " ".join(f"{t:.2f}" for t in unmatched))

    if args.write:
        if not from_csv:
            sys.exit("--write requires an existing stops.csv (omit '<opens>' '<closes>').")
        has_manual = any(np.isfinite(x) for x in man_arr + man_dep) or any(
            np.isfinite(st.t_arrive_manual) or np.isfinite(st.t_depart_manual) for st in stop_list
        )
        cols = ["station", "t_arrive", "t_open", "t_open_end", "t_close", "t_close_end", "t_depart"]
        if has_manual:
            cols += ["t_arrive_manual", "t_depart_manual"]
        with stops_path.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(cols)
            for i, (st, wt) in enumerate(zip(stop_list, results)):
                # Preserve existing wheel time on an edge whose reference chime isn't present
                # (e.g. closed-door stop or stop with only one chime labelled)
                t_arr = wt.t_arrive if np.isfinite(st.t_open) else st.t_arrive
                c_end = st.t_close_end if np.isfinite(st.t_close_end) else st.t_close
                t_dep = wt.t_depart if np.isfinite(c_end) else st.t_depart
                row = [
                    st.station,
                    _fmt(t_arr),
                    _fmt(st.t_open),
                    _fmt(st.t_open_end),
                    _fmt(st.t_close),
                    _fmt(st.t_close_end),
                    _fmt(t_dep),
                ]
                if has_manual:
                    ma = man_arr[i] if np.isfinite(man_arr[i]) else st.t_arrive_manual
                    md = man_dep[i] if np.isfinite(man_dep[i]) else st.t_depart_manual
                    row += [_fmt(ma), _fmt(md)]
                w.writerow(row)
        print(f"wrote {stops_path}")


if __name__ == "__main__":
    main()
