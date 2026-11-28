"""What the viewer's offsets page shows (viewer/src/offsets/): how well the gyro (yaw) and
the barometer fit the map along each labelled leg, if the phone were OFFSET metres further
north (positive) or south (negative) than the position the leg puts the train at.

The localiser compares each leg's yaw rate with the track's curvature and its pressure
altitude with the track's elevation, at the position its odometry gives
(model/stations.py, _leg_loglik). Here the position comes from the labels instead: the
labelled speed, integrated from one labelled stop's door opening to the next and stretched
to the map distance between the two stations, and the phone counts as resting where
phone.csv says so. Each leg is scored with the localiser's own terms (_leg_loglik, with both
stations moved by the offset), so a curve's shape is what the localiser would see.

    <run>/offsets.json
      offsets       metres, positive = north (the track's s decreases northward)
      rides         per labelled ride: {ride, ride_name, direction ("SB"/"NB"/"" when
                    mixed), legs: [{from, to, direction, length_m, speed_labelled (share
                    of the leg's seconds with a labelled speed), n_yaw, n_baro (seconds
                    each term used at offset 0), yaw, baro ([offset] log-likelihood, null
                    where the term had too few seconds)}]}

    python -m model.offset_view [RUN]   # into an existing run (default: the newest)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from common import paths
from features import frames, motion
from labels import load as label_load
from labels.frames import FrameLabels, frame_labels
from maps import track as trackmod
from model import stations
from model.states import DT

OFFSETS = np.arange(-400, 401, 10)  # m, positive = north
MIN_LEG_M = 300  # shorter "legs" are door reopenings at one station


def _t_stop(st: label_load.Stop) -> float:
    """When the train is at the stop: its door opening, else (no chime heard) the wheels."""
    for t in (st.t_open, st.t_arrive, st.t_depart):
        if np.isfinite(t):
            return t
    return np.nan


def _n_used(tr, dist, v, meas, t0, t1, s_a, s_b, d):
    """Seconds each term looks at (model/stations.py's conditions)."""
    tt = np.arange(t0, t1)
    n_yaw = int((np.isfinite(meas["yaw"][tt]) & (v[tt] > stations.MIN_YAW_SPEED)).sum())
    n_baro = int((v[tt] > stations.MIN_BARO_SPEED).sum()) if meas["baro"] is not None else 0
    return n_yaw, n_baro


def ride(rid: str, f: dict, lab: FrameLabels, s_of: dict[str, float]) -> list[dict]:
    tr = trackmod.load()
    meas = {"yaw": motion.extract(f, (lab.phone == 0).astype(float))["yaw_rate"], "heading": None,
            "baro": f["baro_alt"].astype(float) if "baro_alt" in f else None}
    v = np.nan_to_num(lab.v)
    dist = np.r_[0.0, np.cumsum(v * DT)]
    stops = label_load.stops(rid)
    legs = []
    for a, b in zip(stops[:-1], stops[1:]):
        ta, tb = _t_stop(a), _t_stop(b)
        if not (np.isfinite(ta) and np.isfinite(tb)) or a.station not in s_of or b.station not in s_of:
            continue
        t0, t1 = int(ta), min(int(tb), len(v))
        s_a, s_b = s_of[a.station], s_of[b.station]
        d = dist[t1] - dist[t0]
        if abs(s_b - s_a) < MIN_LEG_M or d <= 0:
            continue
        n_yaw, n_baro = _n_used(tr, dist, v, meas, t0, t1, s_a, s_b, d)
        terms = {}
        for name, n in (("yaw", n_yaw), ("baro", n_baro)):
            enough = n >= (5 if name == "yaw" else 20)
            terms[name] = [round(stations._leg_loglik(tr, dist, v, meas, (name,), t0, t1, s_a - o, s_b - o, d), 4)
                           for o in OFFSETS] if enough else None
        moving = slice(t0, t1)
        legs.append({"from": a.station, "to": b.station, "direction": "SB" if s_b > s_a else "NB",
                     "length_m": round(abs(s_b - s_a)), "speed_labelled": round(float(np.isfinite(lab.v[moving]).mean()), 3),
                     "n_yaw": n_yaw, "n_baro": n_baro, **terms})
    return legs


def export(ids: list[str], F: dict[str, dict], L: dict[str, FrameLabels], run: Path) -> None:
    s_of, names = label_load.station_s(), label_load.ride_names()
    rides = []
    for rid in ids:
        legs = ride(rid, F[rid], L[rid], s_of)
        dirs = {l["direction"] for l in legs}
        rides.append({"ride": rid, "ride_name": names.get(rid, ""), "direction": dirs.pop() if len(dirs) == 1 else "",
                      "legs": legs})
    out = {"offsets": OFFSETS.tolist(), "rides": rides}
    (run / "offsets.json").write_text(json.dumps(out, separators=(",", ":")))


def main():
    done = sorted((p for p in paths.RUNS.glob("*") if (p / "meta.json").exists()),
                  key=lambda p: json.loads((p / "meta.json").read_text())["written"])
    run = paths.RUNS / sys.argv[1] if len(sys.argv) > 1 else done[-1]
    ids = paths.labelled_ids()
    export(ids, {i: frames.load(i) for i in ids}, {i: frame_labels(i) for i in ids}, run)
    print("wrote", run / "offsets.json")


if __name__ == "__main__":
    main()
