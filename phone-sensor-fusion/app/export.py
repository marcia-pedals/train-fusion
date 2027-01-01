"""Export what the phone app's online inference needs (ios/TrainRecorder/Inference/):

  ios/TrainRecorder/model.json                the fitted model (params/all.json) with
      everything that can be precomputed already precomputed (transition matrix, level
      means per state, table lookups per speed, filter coefficients, FFT windows, bin
      lists), plus the track model for the station layer. Checked in: the app bundles it.
  ios/TrainRecorder/gtfs.json                 the newest static GTFS feed in the shared data
      directory, cut down to what the station layer's stop patterns need
      (model/patterns.py) and the app's guess at the trip: each trip's name, service,
      route, and stations (as indices into the track's stations) with their scheduled
      times, and the service calendar. Checked in: the app bundles
      it, and without it (or on a day the feed has no trips) uses only the all-stations
      fallback.
  data/phone-sensor-fusion/app/<id>.ref.json  per-second features of each recording as
      this pipeline computes them, and what its online model believes (the filter, the
      acceleration's tracker, the stops and the causal station layer), to check the app's
      port against (app/compare.py). The beliefs three times:
        "full"    as the pipeline has them;
        "causal"  without the gyro's own yaw rate (features/motion.py yaw_rate), the one
                  thing in them that looks ahead (by 2 s, and to whether a resting stretch
                  gets long enough): the app, run the same way (launch
                  argument -causal), should agree with this throughout;
        "exact"   without the along-track acceleration, yaw and heading (-exact): the
                  filter and the station layer on distances alone.

The app re-implements the feature extraction and the forward filter in Swift; nothing is
shared with this code except this file's output. The app is experimental: its format may
change freely, and nothing has to stay compatible.

    python -m app.export
"""

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np
from scipy import signal

from common import parallel, paths
from common.recording import Recording
from features import comb, frames, frames10hz, motion, phone_state
from labels.frames import CLOSE_CHIME, OPEN, OPEN_CHIME
from maps import track as trackmod
from model import along, emissions, fit, infer, patterns, pf, states, stations, stop_events, stop_timeline

OUT = paths.REPO / "ios" / "TrainRecorder" / "model.json"
GTFS_OUT = paths.REPO / "ios" / "TrainRecorder" / "gtfs.json"
N_ST, N_V = states.N_STOPPED, states.N_V


def r(x, nd=5):
    return np.round(np.asarray(x, dtype=float), nd).tolist()


def sig(x, digits=9):
    return float(f"{float(x):.{digits}g}")


def sig_all(x, digits=5):
    """[T, 3, 3] symmetric -> per second xx, yy, zz, xy, xz, yz, to significant digits."""
    x = np.asarray(x, float)
    return [[sig(row[i, j], digits) for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))] for row in x]


def level(q):
    """Per state, the expected level (each stopped mode its own, where fitted so); and for
    a level with an AR(1) residual (rumble), its coefficient, innovation sd and weight."""
    if not q:
        return None
    out = {"mu": r(emissions.level_mu(q), 3), "sd": q["sd"], "weight": q["weight"]}
    out.update({k: q[k] for k in ("ar_phi", "ar_sd", "ar_weight") if k in q})
    return out


def comb_tables(p, f, pooled):
    """Per partial: for every speed state, the spectrum bin to read (-1 = off the end) and
    the table row; the table; and how much extra max-pooling the lookup needs."""
    if not p:
        return None
    df = f[1] - f[0]
    band = np.digitize(states.V_MOVING, comb.V_EDGES)
    out = []
    for ratio, table in zip(p["ratios"], p["llr"]):
        idx = np.round(ratio * states.V_MOVING / df).astype(int)
        idx[(idx < 1) | (idx >= len(f))] = -1
        extra = int(np.ceil(ratio * states.DV / (2 * df))) - pooled
        out.append({"ratio": ratio, "bin": idx.tolist(), "band": band.tolist(), "table": r(table, 3), "extra": max(extra, 0)})
    return {"partials": out, "z_edges": comb.Z_EDGES.tolist()}


def steady(key):
    window, gap, pct = comb.BACKGROUND[key]
    return {"window": window, "gap": gap, "percentile": float(pct)}


def stop_event_model(p):
    """The 10 Hz stop-event HMM (model/stop_events.py) and the constants of the stop instances
    made from it (model/stop_timeline.py), from params/all.json's "stop_events"."""
    if p is None:
        raise SystemExit('params/all.json has no "stop_events": `python -m model.stop_events --final` fits them')
    se, st = stop_events, stop_timeline
    A = se.transition_matrix(p)

    def gauss(key, groups):
        return {k: [sig(p[key][g][k], 6) for g in groups] for k in ("mu", "sd")}

    return {
        "transitions": [[int(i), int(j), sig(A[i, j])] for i, j in np.argwhere(A > 0)],
        "prior": [sig(x) for x in se.initial_prior()], "mode": se.STATE_MODE.tolist(),
        "open_chime": se.OPEN_CH_STATES.tolist(), "close_chime": [*se.CLOSE_1_STATES.tolist(), *se.CLOSE_2_STATES.tolist()],
        "close_gap": se.CLOSE_GAP_STATES.tolist(),
        "fast_vetoed": np.flatnonzero(se.FAST_VETOED).tolist(), "chime_fast_vetoed": np.flatnonzero(se.CHIME_FAST_VETOED).tolist(),
        "stop_penalized": se.STOP_CTX_PENALIZED.tolist(),
        "open_edges": [se.OPEN_P1_EDGES.tolist(), se.OPEN_P2_EDGES.tolist()], "open_llr": r(p["open_llr"], 4),
        "close_edges": [se.CLOSE_P1_EDGES.tolist(), se.CLOSE_P2_EDGES.tolist(), se.CLOSE_FUND_EDGES.tolist()],
        "close_llr": r(p["close_llr"], 4),
        "accel_group": se.STATE_ACCEL_GROUP.tolist(), "level_group": se.STATE_LEVEL_GROUP.tolist(),
        **{k: gauss(k, se.ACCEL_GROUPS) for k in ("accel", "da", "hmag")},
        **{k: gauss(k, se.LEVEL_GROUPS) for k in ("vib", "sway_rest", "sway_held", "rumble")},
        "constants": {
            **{k: float(getattr(se, k)) for k in (
                "W_OPEN_CHIME", "W_CLOSE_CHIME", "W_ACCEL", "W_DA", "W_HMAG", "W_VIB", "W_SWAY", "W_RUMBLE",
                "W_FAST_VETO", "W_CHIME_FAST", "W_STOP_CTX", "V_FAST", "V_CHIME_FAST", "ACCEL_TURN_GATE",
                "ACCEL_OUTLIER_EPS", "ACCEL_OUTLIER_SD", "LEVEL_OUTLIER_EPS", "LEVEL_OUTLIER_FLOOR")},
            **{k: float(getattr(st, k)) for k in (
                "SETTLE_LAG_TICKS", "LOOKBACK", "HOLD_CONFIRM_S", "STATION_TOL_M", "STATION_P_MIN", "FORCE_CLOSE_V", "FORCE_CLOSE_S",
                "FORCE_CLOSE_SLOW_V", "FORCE_CLOSE_MIN_AGE_S", "STATION_CHIME_MAX_M", "MERGE_DIST_M", "MERGE_MAX_V")},
        },
    }


def top(p, k=4):
    """[n, 2] probabilities -> the k largest as [station, direction, p]."""
    order = np.argsort(-p, axis=None)[:k]
    return [[int(i // 2), int(i % 2), round(float(p.flat[i]), 5)] for i in order]


def ride_patterns(rid):
    """The stop patterns the station layer is given for a recording, as the pipeline has them."""
    return patterns.for_time(float(Recording(rid).unix(0.0)))


def r_nan(x, nd=1):
    return [None if not np.isfinite(v) else round(float(v), nd) for v in np.asarray(x, dtype=float)]


def beliefs(p, f, variant="full", res=None, pats=None):
    """What the pipeline's online model believes about a recording: Layer 1 filter coupled
    with the 1 Hz Rao-Blackwellized particle filter (model/pf.py).
      "full"    all sensors (accel, causal resting gyro yaw, yaw->speed feedback, heading);
      "causal"  without resting gyro yaw (and without yaw->speed feedback);
      "exact"   without acceleration, yaw, or heading (distance + stop patterns only)."""
    exact = variant == "exact"
    if exact:
        if res is None:
            res = infer.infer(p, f, use=tuple(u for u in emissions.ALL if u != "accel"))
        loc = pf.localise_online(res, f, pats, use_yaw=False, use_heading=False)
    else:
        if res is None:
            res = infer.infer(p, f, use=emissions.ALL, localise=True, patterns=pats,
                              pf_use_gyro_yaw=(variant != "causal"))
        loc = res.loc_online
    out = {"v": r(res.v_filt, 3), "mode": r(res.mode_p_filt, 4),
           "v_now": r(res.v_now, 3), "mode_now": r(res.mode_p_now, 4),
           "t_start": loc.t_start,
           "stops": loc.t_stop.tolist(), "legs": r(loc.leg_m, 1),
           "now": [top(loc.now_p[t]) for t in loc.t_stop],
           "now_1hz": [top(x, 2) for x in loc.now_p],
           "now_end": top(loc.now_p[-1], 5) if len(loc.now_p) else [],
           "s_mean": r_nan(loc.s_mean, 1),
           "delta_mean": r_nan(loc.delta_mean, 1),
           "patterns": [q.name for q in loc.patterns],
           "pattern_p": [r(loc.pattern_p[t], 4) for t in loc.t_stop],
           "pattern_p_end": r(loc.pattern_p[-1], 4) if len(loc.pattern_p) else []}
    if res.live is not None:  # the acceleration's tracker (model/along.py Live), after each step
        out["u"] = r(res.live.u, 4)
        out["known"] = res.live.known.astype(int).tolist()
        out["yaw_cross"] = [None if not np.isfinite(x) else round(float(x), 6) for x in res.yaw_cross_filt]
    return out


def stop_instances(p, rid, f, res):
    """The stop instances (model/stop_timeline.py) the live tracker finds, for compare.py."""
    found = stop_timeline.causal_instances(p["stop_events"], frames10hz.load(rid), f, res)
    return [{"start": round(i.lo, 2), "end": None if i.t_end_settled is None else round(i.t_end_settled, 2), "chime": i.has_chime,
             "events": [[e.kind, round(e.t_est, 2)] for e in i.events_settled]} for i in found]


def chime_bins(f, fc, half=25.0, bg=(100.0, 400.0)):
    return {"in": np.flatnonzero(np.abs(f - fc) <= half).tolist(),
            "side": np.flatnonzero((np.abs(f - fc) >= bg[0]) & (np.abs(f - fc) <= bg[1])).tolist()}


def export_gtfs():
    """gtfs.json (see the top of this file) from the newest feed, if there is one."""
    zips = patterns.all_zips()
    if not zips:
        print("no static GTFS feed in", paths.GTFS, "- not writing", GTFS_OUT.name)
        return
    feed = patterns._load_feed(zips[-1][1])
    out = {
        "note": "generated by phone-sensor-fusion/app/export.py from a static GTFS feed; do not edit",
        "feed": zips[-1][1].name,
        # in the feed's order (model/patterns.py names a pattern's routes in the order first seen)
        "trips": [{"name": t.name, "service": t.service_id, "route": t.route_id, "start": t.t_start, "end": t.t_end,
                   "direction": t.direction, "stops": list(t.stops), "times": list(t.times)} for t in feed.trips],
        "calendar": [{"service": sid, "days": list(days), "start": start, "end": end} for sid, days, start, end in feed.calendar],
        "calendar_dates": {day: [{"service": sid, "added": added} for sid, added in rows] for day, rows in feed.calendar_dates.items()},
    }
    GTFS_OUT.write_text(json.dumps(out, separators=(",", ":")))
    print("wrote", GTFS_OUT, f"{GTFS_OUT.stat().st_size / 1e3:.0f} kB from", zips[-1][1].name)


_WORKER_P: dict | None = None


def _init_worker(p: dict) -> None:
    global _WORKER_P
    _WORKER_P = p


def export_recording(rid: str, p: dict | None = None) -> str:
    """Compute and write data/phone-sensor-fusion/app/<rid>.ref.json."""
    if p is None:
        p = _WORKER_P
    f = frames.load(rid, check=False)
    comb.preload_steady(f, rid)
    ref = {"sway_cov": sig_all(f["sway_cov_live"]),
           "open_chime": r(f["open_chime"], 3), "close_chime": r(f["close_chime"], 3), "rumble_db": r(f["rumble_db"], 2),
           "vib_db": r(f["vib_db"], 2), "gyro_rms": r(f["gyro_rms"], 3),
           "acc_mean": r(f["acc_mean"], 4), "acc_live": r(f["acc_live"], 5), "live_q": r(f["live_q"], 5),
           "tone_spec": {str(b): r(f["tone_spec"][:, b], 2) for b in (150, 300, 475, 700)},
           "accel_spec": {str(b): r(f["accel_spec"][:, b], 2) for b in (100, 250, 500)}}
    # the line spectra as the tables see them (features/comb.py)
    tone, acc = comb.steady_removed(f, "tone_spec"), comb.steady_removed(f, "accel_spec")
    ref["tone_steady"] = {str(b): r(tone[:, b], 2) for b in (150, 300, 475, 700)}
    ref["accel_steady"] = {str(b): r(acc[:, b], 2) for b in (100, 250, 500)}
    pats = ride_patterns(rid)
    res = infer.infer(p, f, use=emissions.ALL, localise=True, patterns=pats)
    ref["instances"] = stop_instances(p, rid, f, res)
    f10 = frames10hz.load(rid)
    ref["ticks"] = {k: r(f10[k], 3) for k in ("open_p1", "open_p2", "close_p1", "close_p2", "close_fund", "rumble_db",
                                              "vib_db", "sway_db_live", "gyro_rms")}
    ref["full"], ref["causal"], ref["exact"] = (beliefs(p, f, "full", res=res, pats=pats),
                                                beliefs(p, f, "causal", pats=pats),
                                                beliefs(p, f, "exact", pats=pats))
    out = paths.derived("app", f"{rid}.ref.json")
    out.write_text(json.dumps(ref, separators=(",", ":")))
    return rid


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(description="Export model.json, gtfs.json, and per-recording app reference features.")
    ap.add_argument("rids", nargs="*", help="recording ids to export references for (default: all)")
    ap.add_argument("--jobs", type=int, default=parallel.default_jobs(),
                    help="recordings at once (default: one per core); 1 runs serially")
    ap.add_argument("--model-only", action="store_true", help="only write model.json and gtfs.json")
    ap.add_argument("--params", type=Path, default=paths.PARAMS / "all.json", help="the fitted model (default: params/all.json)")
    args = ap.parse_args(argv)
    if args.jobs < 1:
        raise SystemExit("--jobs: at least 1")

    p = json.loads(args.params.read_text())
    tr = trackmod.load()
    # without the jump into the door-open chime from anywhere, which model/infer.py adds
    # (p_reanchor) for a step into a second where that chime is heard
    A = emissions.transition(p, reanchor=False)
    nz = np.argwhere(A > 0)
    f_chime = np.fft.rfftfreq(frames.CHIME_NWIN, 1 / frames.FS)
    f_tone = np.fft.rfftfreq(frames.TONE_NFFT, 1 / frames.FS)
    n_tone = int(np.sum(f_tone <= frames.TONE_FMAX))
    f_acc = np.fft.rfftfreq(frames.ACC_NFFT, 1 / frames.IMU_FS)
    wheel = comb_tables(p["wheel"], f_acc, frames.ACC_POOL_BINS)
    keys = list(tr.profiles)

    def profile(key):
        on = tr.profiles[key]
        return {"section": on.section, "track": on.track, "station_s": r(tr.stands[key], 1),
                "step": float(on.s[1] - on.s[0]), "curvature": r(on.curvature, 7),
                "heading_south": r(np.degrees(np.unwrap(np.radians(on.heading))), 2)}

    model = {
        "note": "generated by phone-sensor-fusion/app/export.py from params/all.json; do not edit",
        "n_stopped": N_ST, "n_v": N_V, "n_r": states.N_R, "dv": states.DV, "v": r(states.V, 2),
        "mode": states.MODE.tolist(), "prior": r(emissions.prior(), 7),
        # [from, to, P] (to significant digits: many are below 1e-9, and paths through them matter)
        "transitions": [[int(i), int(j), sig(A[i, j])] for i, j in nz],
        "p_reanchor": emissions.P_REANCHOR,
        "open_chime_state": states.idx(OPEN_CHIME), "close_chime_state": states.idx(CLOSE_CHIME),
        "open_state": states.idx(OPEN),
        "chime": {name: {"log_in": r(np.log(p["chime"][name]["in"])), "log_out": r(np.log(p["chime"][name]["out"]))}
                  for name in ("open", "close")},
        "chime_edges": fit.CHIME_EDGES,
        "tone": comb_tables(p["tone"], f_tone[:n_tone], frames.TONE_POOL_BINS),
        "steady": {"tone": steady("tone_spec"), "accel": steady("accel_spec")},
        "wheel": wheel,
        "level": {k.replace("/", "_"): level(v) for k, v in p["level"].items()},
        "level_outlier": emissions.LEVEL_OUTLIER, "level_floor": emissions.LEVEL_FLOOR,
        "power_gates": {
            "wheel_vib_db": [float(x) for x in emissions.WHEEL_VIB_GATE_DB],
            "wheel_sway_db": [float(x) for x in emissions.WHEEL_SWAY_GATE_DB],
            "tone_rumble_db": [float(x) for x in emissions.TONE_RUMBLE_GATE_DB],
        },
        # the rumble's causal gain offset (model/emissions.py RumbleLive)
        "rumble_live": {k: float(getattr(emissions, f"RUMBLE_LIVE_{k}")) for k in ("INIT_N", "MAX_W", "MAX_SD", "CRUISE_V")},
        "accel": {"outlier": emissions.ACCEL_OUTLIER[0], "sd_outlier": emissions.ACCEL_OUTLIER[1]},
        # the acceleration's tracker (model/along.py Live)
        "along": {k: float(getattr(along, k)) for k in (
            "G", "ACCEL_SD", "ACCEL_SD_PER_RAD_S", "ZERO_WALK", "ZERO_WALK_HELD", "ZERO_WALK_PER_RAD", "ZERO_SD_PER_RAD_S",
            "ZERO_START_SD", "MAX_DV", "MAX_BRAKE_DV", "RING_MAX_BRAKE_DV",
            "HOLD_ANCHOR_SD", "HOLD_ANCHOR_MIN_S", "HOLD_ANCHOR_TRIM_S", "HOLD_SWAY_MAX_DB_REST", "HOLD_SWAY_MAX_DB_HELD",
            "CALM_TURNING", "CHIME_STRONG", "FAST_V", "RING_DIRS",
            "CROSS_MIN_V", "CROSS_MAX_TURN")},
        "reproject_min_t": infer._REPROJ_MIN_T,  # no re-projection at a stop before this second
        "motion": {"MIN_YAW_STRETCH_S": motion.MIN_YAW_STRETCH_S, "EDGE_S": motion.EDGE_S,
                   "GYRO_STILL": frames.GYRO_STILL, "GYRO_STILL_MIN": frames.GYRO_STILL_MIN, "LIVE_QUIET_RMS": frames.LIVE_QUIET_RMS,
                   "LIVE_BIAS_INIT": frames.LIVE_BIAS_INIT, "LIVE_BIAS_JUMP": frames.LIVE_BIAS_JUMP, "LIVE_BIAS_SLEW": frames.LIVE_BIAS_SLEW,
                   "LIVE_REANCHOR_AC": frames.LIVE_REANCHOR_AC},
        "phone": {"resting_max": phone_state.RESTING_MAX, "held_max": phone_state.HELD_MAX},
        "dsp": {
            "fs": frames.FS,
            "decimate_taps": r(signal.firwin(95, 7400.0, fs=48000), 8),  # 48 kHz -> 16 kHz, by 3
            "chime": {"nwin": frames.CHIME_NWIN, "hop": frames.CHIME_HOP, "db": frames.CHIME_DB,
                      "min_partials": frames.CHIME_MIN_PARTIALS,
                      "window": r(signal.get_window(("tukey", 0.25), frames.CHIME_NWIN), 7),
                      "open": [chime_bins(f_chime, fc) for fc in frames.CHIME_PARTIALS["open"]],
                      "close": [chime_bins(f_chime, fc) for fc in frames.CHIME_PARTIALS["close"]],
                      "open_veto": [chime_bins(f_chime, fc) for fc in frames.CHIME_VETO["open"]],
                      "close_fundamental": chime_bins(f_chime, frames.CHIME_FUNDAMENTAL["close"]),
                      "fundamental_db": frames.CHIME_FUNDAMENTAL_DB},
            "tone": {"nwin": frames.TONE_NWIN, "nfft": frames.TONE_NFFT, "hop": frames.TONE_HOP, "bins": n_tone,
                     "median": int(frames.TONE_BG_HZ / (f_tone[1] - f_tone[0])) | 1, "pool": 2 * frames.TONE_POOL_BINS + 1,
                     "window": r(signal.get_window(("tukey", 0.25), frames.TONE_NWIN), 7)},
            "accel": {"nwin": frames.ACC_NWIN, "nfft": frames.ACC_NFFT, "bins": len(f_acc),
                      "median": int(frames.ACC_BG_HZ / (f_acc[1] - f_acc[0])) | 1, "pool": 2 * frames.ACC_POOL_BINS + 1,
                      "window": r(signal.get_window(("tukey", 0.25), frames.ACC_NWIN), 7)},
            "rumble_sos": r(signal.butter(4, frames.RUMBLE_BAND, btype="band", fs=frames.FS, output="sos"), 12),
            "vib_sos": r(signal.butter(4, frames.VIB_BAND, btype="band", fs=frames.IMU_FS, output="sos"), 12),
            "gyro_sos": r(signal.butter(4, frames.GYRO_LP_HZ, btype="low", fs=frames.IMU_FS, output="sos"), 12),
            # the carbody's lateral sway in the gyro frame (features/frames.py, sway_cov)
            "sway_sos": r(signal.butter(2, frames.SWAY_BAND, btype="bandpass", fs=frames.IMU_FS, output="sos"), 14),
        },
        "track": {
            "stations": list(tr.stations), "profiles": [profile(k) for k in keys],
            "south": keys.index(trackmod.USUAL_TRACK[trackmod.SOUTH]), "north": keys.index(trackmod.USUAL_TRACK[trackmod.NORTH]),
            "declination": trackmod.DECLINATION_DEG,
        },
        "stations": {k: float(getattr(stations, k)) for k in (
            "P_SKIP", "LEG_CORE", "LEG_SD", "LEG_OUTLIER_B", "LEG_PRUNE", "P_UNEXPLAINED", "P_FALSE",
            "YAW_SD", "YAW_OUTLIER", "YAW_WEIGHT", "YAW_FREE_FALLBACK", "MIN_YAW_SPEED", "YAW_CROSS_SD",
            "YAW_SHIFT_MAX_M", "YAW_SHIFT_STEP_M", "YAW_SHIFT_SD_M",
            "MIN_MAG_ACCURACY", "HEADING_SD", "HEADING_P_BAD", "HEADING_VS_ANY",
            "START_CHIME_S", "START_CHIME_MIN", "STAND_AFTER_MOVING_S", "STAND_MIN_S", "TERMINUS_TOL_M")},
        # turning gtfs.json into the station layer's stop patterns (model/patterns.py)
        "patterns": {k: float(getattr(patterns, k)) for k in (
            "BUFFER_S", "P_UNKNOWN", "P_SKIP_KNOWN", "P_SKIP_UNKNOWN", "SERVICE_DAY_CUTOFF_HOURS")},
        # 1 Hz Rao-Blackwellized particle filter (model/pf.py)
        "pf": {
            **{k: float(getattr(pf, k)) for k in (
                "N_TOTAL", "K_INIT", "K_MAX_CLUSTER", "CLUSTER_PRUNE_NATS", "ONLINE_CHILD_PRUNE_NATS",
                "ESS_RATIO", "PF_P_SKIP_KNOWN",
                "DELTA_MAX_M", "DELTA_RESAMPLE_JITTER_M", "DELTA_HANDLED_WALK_SD_M",
                "POS_STEP_NOISE_M", "SCALE_SD", "SCALE_TAU_S", "VSD_POS_FACTOR",
                "MIN_LEG_M", "PASS_MARGIN_M", "SPOT_SNAP_SD_M",
                "STOP_CORE_WEIGHT", "STOP_CORE_MIN_SD_M", "STOP_CORE_REL_SD",
                "STOP_TAIL_MIN_B_M", "STOP_TAIL_REL_B",
                "P_CHIME_OFF_STATION", "P_UNEXPLAINED_STOP", "P_UNSERVED_STOP",
                "SILENT_STOP_MIN_S", "SILENT_STOP_TOL_M", "P_SILENT_STOP",
                "TERMINUS_OVERSHOOT_M", "REWIND_DELAY_S",
                "YAW_SPREAD_SCALE", "YAW_SD", "YAW_CROSS_SD", "YAW_OUTLIER", "YAW_OUTLIER_SD",
                "YAW_WEIGHT", "YAW_CROSS_WEIGHT", "YAW_FEEDBACK_MIN_CURV", "MIN_YAW_CROSS_V",
                "MIN_MAG_ACCURACY", "HEADING_SD", "HEADING_P_BAD", "HEADING_VS_ANY", "HEADING_EMA_MAX_N",
            )},
            "sigma_levels_m": [float(x) for x in pf.SIGMA_LEVELS_M],
        },
        # the stop events at 10 Hz and the stop instances made of them
        "stop_events": stop_event_model(p.get("stop_events")),
    }
    OUT.write_text(json.dumps(model, separators=(",", ":")))
    print("wrote", OUT, f"{OUT.stat().st_size / 1e6:.2f} MB")
    export_gtfs()
    if args.model_only:
        return

    rids = args.rids or paths.recording_ids()
    if not rids:
        return
    jobs = min(args.jobs, len(rids))
    frames.build_all(rids, jobs=jobs)
    comb.build_steady_all(rids, jobs=jobs)
    if jobs == 1:
        for rid in rids:
            export_recording(rid, p)
            print(rid, flush=True)
    else:
        print(f"exporting references for {len(rids)} recording(s), {jobs} at a time", flush=True)
        with parallel.pool(jobs, initializer=_init_worker, initargs=(p,)) as ex:
            for rid in ex.map(export_recording, rids):
                print(rid, flush=True)
    print("wrote reference features to", paths.derived("app", "x").parent)


if __name__ == "__main__":
    main()
