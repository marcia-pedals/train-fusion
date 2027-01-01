"""Check the app's Swift port against this pipeline, from a replay dump.

In the simulator (bin/ios-sim-replay, docs/recorder.md) the app replays a recording with
    -autoreplay <id> -replayspeed max -dump [-causal | -exact]
and writes Documents/replay_dump/<id>.jsonl; on the Mac, bin/ios-replay-cli runs the same
engine as a command-line program and writes the same. Then:

    python -m app.compare [--causal | --exact] <path to the .jsonl> [...]

Prints, per recording:
  - how closely each per-second feature matches (features/frames.py, and the line spectra
    with their steady lines out, features/comb.py);
  - how closely the app's beliefs match this pipeline's online model (app/export.py): the
    filtered speed and P(moving) each second, what the acceleration's tracker believes
    (model/along.py Live), the stops, and at each stop where the station layer puts the
    last real stop and how likely this one was real; at the end, the most likely
    explanation of all the stops. Against the pipeline run the same way:
      (nothing)  as it is. One thing the app can't have as the pipeline does: the gyro's
                 yaw rate leaves out the ends of a resting stretch, and short ones; the
                 pipeline knows where a stretch ends, the app only how far it has got.
                 Close, not always equal;
      --causal   (the app run with -causal) both without that yaw rate: these should
                 agree but for the features' rounding;
      --exact    (-exact) both without the along-track acceleration, yaw and heading: likewise.
    With --causal and --exact also against the pipeline run on the app's own features
    (which the dump includes), where only the model's rounding is left: this checks the
    port of the model apart from the port of the features;
  - for a labelled recording, the app's speed against the labels, and the station it names
    at each stop against the labelled one, and its leg distances against the map.
"""

import json
import sys
from pathlib import Path

import numpy as np

from app import export
from common import paths
from features import frames
from labels import load
from labels.frames import frame_labels
from maps import track as trackmod


def show(name, d, tol, extra=""):
    d = np.abs(np.asarray(d, float))
    d = d[np.isfinite(d)]
    if not len(d):
        print(f"   {name:22s} nothing to compare")
        return
    print(f"   {name:22s} median |diff| {np.median(d):8.4f}   95 % {np.percentile(d, 95):8.4f}   max {d.max():8.3f}   "
          f"{'ok' if np.percentile(d, 95) <= tol else 'DIFFERENT'}{extra}")


def compare_beliefs(rows, settled, counted, mine, scale):
    """The app's filter (settled), stops and station layer against the pipeline's
    (app/export.py, beliefs). `scale`: how much difference to allow (1: what the features'
    rounding causes; 0.1 for identical features, where only the model's rounding in
    model.json and the app's float32 history are left)."""
    names = trackmod.load().stations
    ks = np.array(sorted(settled))
    show("filtered speed (m/s)", [settled[k]["v"] - mine["v"][k] for k in ks], 0.1 * scale)
    show("filtered P(moving)", [settled[k]["moving"] - mine["mode"][k][0] for k in ks], 0.01 * scale)
    if "v_now" in mine:
        T_now = min(len(rows), len(mine["v_now"]))
        show("current speed (m/s)", [rows[k]["v"] - mine["v_now"][k] for k in range(T_now)], 0.1 * scale)
        show("current P(moving)", [rows[k]["mode"][0] - mine["mode_now"][k][0] for k in range(T_now)], 0.01 * scale)
    if "u" in mine:  # the acceleration's tracker after each step: its direction, whether known, the yaw rate it gave
        tracked = {r["tracked"]["n"]: r["tracked"] for r in rows if "tracked" in r and r["tracked"]["n"] < len(mine["u"])}
        kt = np.array(sorted(tracked))
        if len(kt):
            known = np.array([tracked[k]["known"] for k in kt]) & np.array(mine["known"], bool)[kt]
            ua, up = np.array([tracked[k]["u"] for k in kt[known]]).reshape(-1, 2), np.array(mine["u"])[kt[known]].reshape(-1, 2)
            show("direction (deg), known", np.degrees(np.arctan2(ua[:, 0] * up[:, 1] - ua[:, 1] * up[:, 0], (ua * up).sum(axis=1))), 1.0 * scale)
            differ = int(sum(tracked[k]["known"] != bool(mine["known"][k]) for k in kt))
            print(f"   direction known: app {sum(tracked[k]['known'] for k in kt)} s, pipeline {int(np.sum(np.array(mine['known'])[kt]))} s, "
                  f"differing in {differ} s")
            both = [k for k in kt if tracked[k]["yaw_cross"] is not None and mine["yaw_cross"][k] is not None]
            show("yaw from sideways (mrad/s)", [1e3 * (tracked[k]["yaw_cross"] - mine["yaw_cross"][k]) for k in both], 0.5 * scale)
    log = rows[-1]["stop_log"]
    at = [s["at"] for s in log]
    # the live app does not know when the recording ends, so ignore a trailing end-of-recording stand
    last_n = rows[-1]["n"]
    theirs = [t for t in mine["stops"] if t <= last_n]
    stop_tol = 4 if scale <= 1 else 6
    same = len(at) == len(theirs) and all(abs(a - b) <= stop_tol for a, b in zip(at, theirs))
    print(f"   stops: app {len(at)}, pipeline {len(theirs)}: {'the same' if same else 'DIFFERENT'}"
          + ("" if same else f"\n     app      {at}\n     pipeline {theirs}"))
    tie = 1e-3

    def p_of(listed, key):
        got = dict(listed)
        if key in got:
            return got[key]
        return listed[0][1] if listed and listed[-1][1] >= listed[0][1] - tie else None

    # 1 Hz PF comparison across all active seconds
    if "now_1hz" in mine:
        T_loc = min(len(rows), len(mine["now_1hz"]))
        agree_1hz = 0
        active_1hz = 0
        dp_1hz = []
        ds_m, ddelta_m = [], []
        for t in range(T_loc):
            pipe_t = [((names[i], d == 0), p) for i, d, p in mine["now_1hz"][t]]
            app_t = [((s["name"], s["south"]), s["p"]) for s in rows[t].get("stations", [])]
            if pipe_t and app_t and pipe_t[0][1] > 0.5:
                active_1hz += 1
                p = p_of(pipe_t, app_t[0][0])
                if p is not None and abs(p - pipe_t[0][1]) <= max(tie, 0.05):
                    agree_1hz += 1
                dp_1hz.append((p_of(app_t, pipe_t[0][0]) or 0.0) - pipe_t[0][1])
            sm_p = mine.get("s_mean", [None] * T_loc)[t]
            sm_a = rows[t].get("s_mean")
            if sm_p is not None and sm_a is not None and pipe_t and pipe_t[0][1] > 0.9:
                ds_m.append(sm_a - sm_p)
            dm_p = mine.get("delta_mean", [None] * T_loc)[t]
            dm_a = rows[t].get("delta_mean")
            if dm_p is not None and dm_a is not None and pipe_t and pipe_t[0][1] > 0.9:
                ddelta_m.append(dm_a - dm_p)
        if active_1hz:
            print(f"   1 Hz PF top station (when P > 0.5): {agree_1hz}/{active_1hz} s agree ({agree_1hz / active_1hz:.1%})")
            show("1 Hz P(top station)", dp_1hz, 0.08 * max(scale, 1.0))
        if ds_m:
            show("1 Hz track s_mean (m)", ds_m, 60.0 * max(scale, 1.0))
        if ddelta_m:
            show("1 Hz car delta_mean (m)", ddelta_m, 20.0 * max(scale, 1.0))

    if same:
        line, dp = [], []
        for k in range(len(theirs)):
            if k not in counted:
                break
            # Compare after the 1-leg causal rewind has had a chance to settle (+8 s)
            t_chk = min(counted[k]["n"] + 8, len(rows) - 1)
            t_ref = min(theirs[k] + 8, len(mine["now_1hz"]) - 1) if "now_1hz" in mine else -1
            app = [((s["name"], s["south"]), s["p"]) for s in rows[t_chk].get("stations", [])]
            pipe = ([((names[i], d == 0), p) for i, d, p in mine["now_1hz"][t_ref]]
                    if t_ref >= 0 else [((names[i], d == 0), p) for i, d, p in mine["now"][k]])
            agree = False
            if app and pipe:
                p = p_of(pipe, app[0][0])
                agree = p is not None and abs(p - pipe[0][1]) <= max(tie, 0.05)
                dp.append((p_of(app, pipe[0][0]) or 0.0) - pipe[0][1])
            line.append(f"{k + 1}:{'=' if agree else 'x'}")
        if line:
            print("   PF at each stop (= same top station and direction):", " ".join(line))
            show("P(that station)", dp, 0.05 * max(scale, 1.0))
    if "pattern_p_end" in mine and mine["pattern_p_end"]:
        pattern_names = rows[0].get("patterns")
        if pattern_names != mine["patterns"]:
            print(f"   stop patterns: DIFFERENT\n     app      {pattern_names}\n     pipeline {mine['patterns']}")
        else:
            dpat = [a - b for a, b in zip(rows[-1]["pattern_p"], mine["pattern_p_end"])]
            show("P(stop pattern) at end", dpat, 0.05 * max(scale, 1.0), f"   ({len(pattern_names)} patterns)")
    legs = rows[-1]["legs"]
    if legs and same:
        show("leg distance (m)", np.array(legs) - mine["legs"][:len(legs)], 15 * max(scale, 1.0))


def compare_instances(rows, ref):
    """The app's 10 Hz features and stop instances against the pipeline's
    (model/stop_timeline.py), whatever the variant: the pipeline has them as it is ("full").
    The app shows a stop near a served station before its chimes, which the pipeline's
    replay doesn't, so a chimeless stop may be in one and not the other."""
    T = min(len(rows), len(ref["ticks"]["open_p1"]) // 10)
    # (close_p1, close_p2: the app's decimation filter is already 1.5 to 6 dB down over 7.0-7.4 kHz,
    # where the third partial and the spectrum around it are, so it can stand out a little more)
    for key, tol in (("open_p1", 0.5), ("open_p2", 0.5), ("close_p1", 1.5), ("close_p2", 1.5), ("close_fund", 0.5),
                     ("rumble_db", 0.3), ("vib_db", 0.3), ("sway_db_live", 0.5), ("gyro_rms", 0.01)):
        show(f"10 Hz {key}", np.concatenate([row["ticks"][key] for row in rows[:T]]) - np.array(ref["ticks"][key])[:10 * T], tol)
    mine = {}  # as each was last written
    for row in rows:
        for i in row.get("instances", []):
            mine[i["id"]] = i
    app, left = [i for i in mine.values() if i["visible"]], list(ref["instances"])
    pairs = []
    for a in app:
        near = min(left, key=lambda b: abs(b["start"] - a["start"]), default=None)
        if near is not None and abs(near["start"] - a["start"]) < 5:
            left.remove(near)
            pairs.append((a, near))
    chimed = sum(b["chime"] for b in ref["instances"])
    print(f"   stop instances: app {len(app)} ({sum(i['station'] for i in app)} at stations), pipeline {len(ref['instances'])} ({chimed} with chimes), "
          f"{len(pairs)} the same; only in the pipeline, with chimes: {sum(b['chime'] for b in left)}")
    show("instance start (s)", [a["start"] - b["start"] for a, b in pairs], 0.3)
    show("instance end (s)", [a["end"] - b["end"] for a, b in pairs if a["end"] is not None and b["end"] is not None], 0.3)
    same = [(a, b) for a, b in pairs if [k for k, _ in a["events"]] == [k for k, _ in b["events"]]]
    print(f"   with the same events in the same order: {len(same)} of {len(pairs)}")
    show("event times (s)", [x[1] - y[1] for a, b in same for x, y in zip(a["events"], b["events"])], 0.3)


def app_features(rid, rows, tone_path):
    """The recording's frames (features/frames.py) with the app's measurements in their
    place, cut to the seconds the app made: what the pipeline is run on to check the
    model's port apart from the features'."""
    f = frames.load(rid)
    T_py = len(f["rumble_db"])
    tone = np.fromfile(tone_path, np.float32).reshape(-1, f["tone_spec"].shape[1])
    acc = np.fromfile(tone_path.with_name(tone_path.name.replace(".tone.", ".accel.")), np.float32).reshape(-1, f["accel_spec"].shape[1])
    T = min(len(rows), len(tone), T_py)
    g = {k: (v[:T] if v.ndim and len(v) == T_py and k not in ("tone_f", "accel_f") else v) for k, v in f.items()}
    g["tone_spec"] = tone[:T]
    g["accel_spec"] = g["accel_spec"].astype(np.float32)  # (the cache keeps spectra as float16; the app's are float32)
    g["accel_spec"][:min(len(acc), T)] = acc[:T]  # (the app's last 3 s never get theirs: the pipeline's stand in)
    for key in ("open_chime", "close_chime", "rumble_db", "vib_db", "gyro_rms", "acc_mean", "acc_live", "live_q"):
        g[key] = np.array([r[key] for r in rows[:T]], np.float32)
    for key in ("sway_cov",):  # xx, yy, zz, xy, xz, yz
        g[f"{key}_live"] = np.array([r[key] for r in rows[:T]], np.float32)[:, [0, 3, 4, 3, 1, 5, 4, 5, 2]].reshape(-1, 3, 3)
    return g


def main(args):
    variant = "exact" if "--exact" in args else "causal" if "--causal" in args else "full"
    how = {"full": "as it is", "causal": "without the gyro's yaw rate", "exact": "without acceleration, yaw and heading"}[variant]
    params = json.loads((paths.PARAMS / "all.json").read_text())
    for path in [a for a in args if not a.startswith("--")]:
        rid = Path(path).stem
        rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
        ref = json.loads(paths.derived("app", f"{rid}.ref.json").read_text())
        n = np.array([r["n"] for r in rows])
        assert (np.diff(n) == 1).all() and n[0] == 0, "seconds missing from the dump"
        T = min(len(rows), len(ref["rumble_db"]))
        print(f"## {rid}: {len(rows)} s from the app, {len(ref['rumble_db'])} s in the reference")

        def col(key, sub=None):
            return np.array([(r[key] if sub is None else r[key][sub]) for r in rows[:T]], float)

        print(" features")
        for key, tol in (("open_chime", 0.05), ("close_chime", 0.05), ("rumble_db", 0.3), ("vib_db", 0.3),
                         ("gyro_rms", 0.01)):
            show(key, col(key) - np.asarray(ref[key], float)[:T], tol)
        show("acc_mean (x)", col("acc_mean", 0) - np.array(ref["acc_mean"])[:T, 0], 0.002)
        # the gyro frame: the acceleration in it (g), and the phone's attitude in it (degrees between the two)
        show("acc_live", np.linalg.norm(np.array([r["acc_live"] for r in rows[:T]]) - np.array(ref["acc_live"])[:T], axis=1), 0.002)
        qa, qp = np.array([r["live_q"] for r in rows[:T]]), np.array(ref["live_q"])[:T]
        show("live_q (deg)", np.degrees(2 * np.arcsin(np.minimum(np.linalg.norm(qa - qp, axis=1), np.linalg.norm(qa + qp, axis=1)).clip(0, 2) / 2)), 0.05)
        # the carbody's lateral sway: the largest difference of the covariance's entries, relative to its trace
        for key in ("sway_cov",):
            ca, cp = np.array([r[key] for r in rows[:T]]), np.array(ref[key])[:T]
            show(f"{key} (relative)", np.abs(ca - cp).max(axis=1) / np.maximum(cp[:, :3].sum(axis=1), 1e-9), 0.01)
        for i, b in enumerate(("150", "300", "475", "700")):
            show(f"tone_spec[{b}]", col("tone_spec", i) - np.asarray(ref["tone_spec"][b])[:T], 1.5)
        for i, b in enumerate(("150", "300", "475", "700")):
            show(f"tone_steady[{b}]", col("tone_steady", i) - np.asarray(ref["tone_steady"][b])[:T], 1.5)
        # the accelerometer spectrum arrives ~3 s late: each line carries it for second accel_n
        spec = {r["accel_n"]: r["accel_spec"] for r in rows if "accel_n" in r and r["accel_n"] < T}
        steady = {r["accel_n"]: r["accel_steady"] for r in rows if "accel_n" in r and r["accel_n"] < T}
        ks = np.array(sorted(spec))
        for i, b in enumerate(("100", "250", "500")):
            show(f"accel_spec[{b}]", [spec[k][i] - ref["accel_spec"][b][k] for k in ks], 1.5)
        for i, b in enumerate(("100", "250", "500")):
            show(f"accel_steady[{b}]", [steady[k][i] - ref["accel_steady"][b][k] for k in ks], 1.5)

        settled = {r["settled"]["n"]: r["settled"] for r in rows if "settled" in r and r["settled"]["n"] < T}
        counted = {}  # the line on which each stop was first counted
        for r in rows:
            if r["stops"] > len(counted):
                counted[r["stops"] - 1] = r
        print(f" beliefs, against the pipeline {how}")
        compare_beliefs(rows, settled, counted, ref[variant], 1)
        tone_path = Path(path).with_suffix(".tone.f32")
        if tone_path.exists():
            print(f" beliefs, against the pipeline {how}, run on the app's own features")
            compare_beliefs(rows, settled, counted,
                            export.beliefs(params, app_features(rid, rows, tone_path), variant, pats=export.ride_patterns(rid)), 0.1)
        print(" stop instances, against the pipeline as it is")
        compare_instances(rows, ref)
        legs, at = rows[-1]["legs"], [s["at"] for s in rows[-1]["stop_log"]]

        # against the labels and the map
        if rid not in paths.labelled_ids():
            print(" not labelled: nothing to score against")
            continue
        print(" against the labels")
        lab = frame_labels(rid)
        v = col("v")
        m = lab.confident[:T] & np.isfinite(lab.v[:T])
        print(f"   online speed: RMSE {np.sqrt(np.mean((v[m] - lab.v[:T][m]) ** 2)):.2f} m/s over {m.sum()} s; "
              f"the acceleration's direction known {np.mean(['a_long' in r for r in rows]):.0%} of the time")
        stops = load.stops(rid)

        def labelled(t):
            """The labelled stop whose labelled times, give or take 5 s, take in second t."""
            for i, st in enumerate(stops):
                if len(st.times) and st.times.min() - 5 <= t <= st.times.max() + 5:
                    return i
            return None

        matched = [labelled(t) for t in at]
        out = []
        for k, i in enumerate(matched):
            st = counted.get(k, {}).get("stations") or []
            truth = stops[i].station if i is not None else None
            word = "-" if not st else ("OK" if st[0]["name"] == truth else "no")
            out.append(f"{k + 1}:{word}{f'({st[0][chr(112)]:.2f})' if st else ''}{'' if truth else '[not at a labelled stop]'}")
        print(f"   stops: {len(at)} found, {sum(i is not None for i in matched)} at a labelled stop, of {len(stops)} labelled")
        print("   station named as each stop was counted (OK = right, with its probability):", " ".join(out))
        errs = []
        for k in range(1, len(at)):
            a, b = matched[k - 1], matched[k]
            if a is None or b is None or b != a + 1 or k - 1 >= len(legs):
                continue
            true = load.leg_m(stops[a].station, stops[b].station)
            errs.append(legs[k - 1] / true - 1)
        if errs:
            print(f"   leg distance against the map: mean |{np.mean(np.abs(errs)):.1%}|  max |{np.max(np.abs(errs)):.1%}|  "
                  f"bias {np.mean(errs):+.1%}  ({len(errs)} legs)")


if __name__ == "__main__":
    main(sys.argv[1:])
