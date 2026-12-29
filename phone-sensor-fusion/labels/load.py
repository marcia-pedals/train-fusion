"""Read the label files (labels/README.md describes them)."""

from __future__ import annotations

import csv
import json
import tomllib
from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from common import paths
from maps import track


def _f(v: str) -> float:
    return float(v) if v else np.nan


@dataclass
class Stop:
    station: str
    t_arrive: float  # wheels stop (nan = not labelled)
    t_open: float  # door-open chime starts
    t_open_end: float
    t_close: float  # door-close chime starts
    t_close_end: float
    t_depart: float  # wheels start
    t_arrive_manual: float = np.nan  # optional manual app wheel-stop tap (kept separate from accel)
    t_depart_manual: float = np.nan  # optional manual app wheel-start tap (has ~0.55 s reaction lag)

    @property
    def times(self) -> np.ndarray:
        """All finite labelled timestamps of this stop."""
        t = np.array([self.t_arrive, self.t_open, self.t_open_end, self.t_close, self.t_close_end, self.t_depart])
        return t[np.isfinite(t)]

    # A stop where the train stood but this car's doors stayed shut (only some cars open
    # at a short platform) has no chimes, only t_arrive and t_depart.
    @property
    def doors(self) -> bool:
        return bool(np.isfinite(self.t_open) or np.isfinite(self.t_close))  # either chime heard

    @property
    def t_still(self) -> float:
        """From when the train is known to stand: wheels stop, else the door-open chime."""
        return self.t_arrive if np.isfinite(self.t_arrive) or not self.doors else self.t_open

    @property
    def t_leave(self) -> float:
        """Until when it is known to stand: wheels start, else the end of the door-close chime."""
        return self.t_depart if np.isfinite(self.t_depart) or not self.doors else self.t_close_end


@dataclass
class Hold:
    """A verified non-station stop (e.g. signal hold) where the train stands with doors closed."""
    t_start: float
    t_end: float
    leg: str = ""
    evidence: str = ""


def journey(rid: str) -> dict:
    return tomllib.loads((paths.LABELS / rid / "journey.toml").read_text())


def stops(rid: str) -> list[Stop]:
    rows = csv.DictReader((paths.LABELS / rid / "stops.csv").open())
    return [Stop(r["station"], *(_f(r.get(k, "")) for k in
                 ("t_arrive", "t_open", "t_open_end", "t_close", "t_close_end", "t_depart",
                  "t_arrive_manual", "t_depart_manual")))
            for r in rows]


def holds(rid: str) -> list[Hold]:
    """Optional holds.csv: verified non-station holds (t_start, t_end, leg, evidence)."""
    path = paths.LABELS / rid / "holds.csv"
    if not path.exists():
        return []
    return [Hold(float(r["t_start"]), float(r["t_end"]), r.get("leg", ""), r.get("evidence", ""))
            for r in csv.DictReader(path.open())]


def manual_wheel_taps(rid: str) -> list[float]:
    """Manual app wheel start/stop tap timestamps (recording time s) from raw meta.json."""
    from common.recording import Recording
    rec = Recording(rid)
    raw = rec.meta.get("wheel_start_stop_uptime_s") or []
    return sorted(float(u) - float(rec.t0_uptime) for u in raw)


def match_manual_wheel_taps(
    taps: list[float],
    stop_list: list[Stop],
    max_arr_before_open_s: float = 25.0,
    max_dep_after_close_s: float = 60.0,
) -> tuple[list[float], list[float], list[float]]:
    """Assign raw manual wheel tap timestamps to stops as (t_arrive_manual, t_depart_manual, unmatched).
    A tap is matched to the nearest stop before t_open (arrival) or after t_close_end (departure)."""
    arr = [np.nan] * len(stop_list)
    dep = [np.nan] * len(stop_list)
    unmatched: list[float] = []
    max_d = max(max_arr_before_open_s, max_dep_after_close_s)
    for tt in taps:
        best_i, best_d = None, 1e9
        for i, st in enumerate(stop_list):
            chimes = [x for x in (st.t_open, st.t_open_end, st.t_close, st.t_close_end) if np.isfinite(x)]
            if not chimes:
                chimes = list(st.times)
            if not chimes:
                continue
            d = min(abs(tt - x) for x in chimes)
            if d < best_d:
                best_d, best_i = d, i
        if best_i is None or best_d > max_d:
            unmatched.append(tt)
            continue
        st = stop_list[best_i]
        if np.isfinite(st.t_open) and tt < st.t_open and st.t_open - tt <= max_arr_before_open_s:
            arr[best_i] = tt
        elif np.isfinite(st.t_close_end) and tt > st.t_close_end and tt - st.t_close_end <= max_dep_after_close_s:
            dep[best_i] = tt
        else:
            unmatched.append(tt)
    return arr, dep, unmatched


def phone(rid: str) -> list[tuple[float, float, str]]:
    rows = csv.DictReader((paths.LABELS / rid / "phone.csv").open())
    return [(float(r["t0"]), float(r["t1"]), r["state"]) for r in rows]


def presence(rid: str) -> list[tuple[float, float, str]]:
    """Intervals of where the phone's owner is: "train", "platform" (or any other place off
    the train), "unknown" (boarding / alighting somewhere in the interval)."""
    rows = csv.DictReader((paths.LABELS / rid / "presence.csv").open())
    return [(float(r["t0"]), float(r["t1"]), r["where"]) for r in rows]


def modes(rid: str) -> list[tuple[float, float, str]]:
    """Optional modes.csv: the train's mode over intervals that stops.csv (one opening and one
    closing per station) can't describe, e.g. doors reopening during a long hold. `mode` is a
    labels.frames.MODE_KEYS name or "unknown"; these override what stops.csv implies."""
    path = paths.LABELS / rid / "modes.csv"
    if not path.exists():
        return []
    return [(float(r["t0"]), float(r["t1"]), r["mode"]) for r in csv.DictReader(path.open())]


def table(rid: str, name: str) -> dict[str, np.ndarray]:
    """A numeric/str CSV in <labels>/<id>/ as columns."""
    df = pl.read_csv(paths.LABELS / rid / name, infer_schema_length=10000)
    out = {}
    for k in df.columns:
        s = df[k]
        if s.dtype.is_numeric():
            out[k] = s.to_numpy().astype(np.float64, copy=False)
        else:
            out[k] = np.array(s.fill_null("").to_list())
    return out


def leg_m(a: str, b: str) -> float:
    """Metres a train runs from station a to station b (maps/track.py: Line.leg_m)."""
    tr = track.load()
    return float(tr.leg_m(tr.stations.index(a), tr.stations.index(b)))


def ends(rid: str) -> str:
    """First and last labelled stations of a labelled ride."""
    s = stops(rid) if (paths.LABELS / rid / "stops.csv").exists() else []
    return f"{s[0].station} -> {s[-1].station}" if s else "no stops labelled"


def describe(rid: str) -> str:
    """How to name a ride on a terminal: its start date (Pacific) and first and last
    labelled stations, e.g. "Mar 3, San Francisco -> Palo Alto" (made up). Printed only, never
    written to a file git sees (AGENTS.md)."""
    meta = json.loads((paths.RECORDINGS / rid / "meta.json").read_text())
    day = datetime.fromtimestamp(meta["started_unix_s"], ZoneInfo("America/Los_Angeles"))
    return f"{day:%b} {day.day}, {ends(rid)}"
