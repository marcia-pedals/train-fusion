"""Candidate Caltrain stop patterns for a recording start time, read from static GTFS zips.

At the start of a recording (`t0_unix`), find all trips active on that GTFS service day
whose scheduled span overlaps `[t0 - BUFFER_S, t0 + BUFFER_S]`, group them by their ordered
list of served corridor stations, and assign each pattern a prior proportional to its trip
count scaled to `1 - P_UNKNOWN`. The remaining `P_UNKNOWN` mass goes to a two-direction
all-stations fallback ("unknown") with a higher skip probability (`P_SKIP_UNKNOWN`), so
unscheduled trains, special stops, or delays beyond the buffer still localise cleanly.

Reads static GTFS zips directly from `common.paths.GTFS` (independent of `train_fusion/`).
"""

from __future__ import annotations

import csv
import io
import math
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

from common import paths
from maps import track as trackmod

TZ = ZoneInfo("America/Los_Angeles")
SERVICE_DAY_CUTOFF_HOURS = 3  # Caltrain service day rolls over at 03:00 local time
DAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")

BUFFER_S = 3600.0  # +- 1 hour buffer around recording start time for delays / early boarding
P_UNKNOWN = 0.10  # prior probability of an unscheduled / unknown stop pattern
P_SKIP_KNOWN = 0.05  # per skipped stop inside a known GTFS stop pattern
P_SKIP_UNKNOWN = 0.30  # per skipped stop inside the all-stations unknown fallback

EXCLUDED_ROUTES = frozenset({"South County"})
STATION_MATCH_M = 300.0  # max distance from GTFS parent station to maps/data/stations.csv


@dataclass(frozen=True)
class StopPattern:
    """One directed stop-pattern component of the station-layer mixture."""
    stops: tuple[int, ...]  # station indices (maps/track.py) in travel order, len >= 2
    direction: int  # 0 = south (index increasing), 1 = north (index decreasing)
    prior: float
    p_skip: float
    name: str = ""
    route: str = ""
    is_unknown: bool = False


def service_date(epoch: float) -> str:
    """Caltrain operating day (YYYY-MM-DD) of a Unix timestamp: local time minus 3 h."""
    local = datetime.fromtimestamp(epoch, TZ) - timedelta(hours=SERVICE_DAY_CUTOFF_HOURS)
    return local.strftime("%Y-%m-%d")


def service_day_origin(day: str) -> float:
    """Unix epoch of GTFS 00:00:00 on `day`: local noon minus 12 h (DST-safe)."""
    d = date.fromisoformat(day)
    noon = datetime.combine(d, time(12), TZ)
    return noon.timestamp() - 12 * 3600


def gtfs_seconds(hms: str) -> int:
    h, m, s = map(int, hms.strip().split(":"))
    return h * 3600 + m * 60 + s


def unknown_only(n_stations: int, p_skip: float = P_SKIP_UNKNOWN) -> tuple[StopPattern, ...]:
    """Two-direction all-stations fallback covering 100% of prior mass (NB then SB)."""
    return (
        StopPattern(tuple(range(n_stations - 1, -1, -1)), 1, 0.5, p_skip, "unknown NB", route="Unknown", is_unknown=True),
        StopPattern(tuple(range(n_stations)), 0, 0.5, p_skip, "unknown SB", route="Unknown", is_unknown=True),
    )


def all_zips(gtfs_dir: Path = paths.GTFS) -> list[tuple[str, Path]]:
    """[(date_dir_name, zip_path)] sorted chronologically."""
    if not gtfs_dir.exists():
        return []
    out = []
    for d in sorted(gtfs_dir.glob("*/")):
        for z in sorted(d.glob("*.zip")):
            out.append((d.name, z))
    return out


def zip_for_date(day: str, gtfs_dir: Path = paths.GTFS) -> Path | None:
    """Newest static GTFS zip fetched on or before `day`, else earliest, else None."""
    zips = all_zips(gtfs_dir)
    if not zips:
        return None
    before = [z for d, z in zips if d <= day]
    return before[-1] if before else zips[0][1]


def _station_coords() -> list[tuple[str, float, float]]:
    """[(station_name, lat, lon)] in trackmod.load().stations order."""
    tr = trackmod.load()
    coords: dict[str, tuple[float, float]] = {}
    with (trackmod.DATA / "stations.csv").open() as fh:
        for r in csv.DictReader(fh):
            coords.setdefault(r["station"], (float(r["lat"]), float(r["lon"])))
    return [(name, *coords[name]) for name in tr.stations]


def _match_station_idx(lat: float, lon: float, stations: list[tuple[str, float, float]]) -> int | None:
    """Index into `stations` of the nearest station within STATION_MATCH_M, else None."""
    cos_lat = math.cos(math.radians(lat))
    best_d = STATION_MATCH_M
    best_i = None
    for i, (_, slat, slon) in enumerate(stations):
        d = math.hypot((lat - slat) * 111_132.0, (lon - slon) * 111_320.0 * cos_lat)
        if d <= best_d:
            best_d = d
            best_i = i
    return best_i


def _read_csv(z: zipfile.ZipFile, name: str) -> list[dict[str, str]]:
    if name not in z.namelist():
        return []
    with z.open(name) as raw:
        return list(csv.DictReader(io.TextIOWrapper(raw, "utf-8-sig")))


@dataclass(frozen=True)
class _TripInfo:
    service_id: str
    route_id: str
    t_start: int
    t_end: int
    stops: tuple[int, ...]
    direction: int
    name: str = ""  # trip_short_name (else trip_id): what riders call the train, e.g. "101"
    times: tuple[int, ...] = ()  # scheduled departure (else arrival) at each of `stops`, GTFS seconds


@dataclass(frozen=True)
class _ParsedFeed:
    trips: tuple[_TripInfo, ...]
    calendar: tuple[tuple[str, tuple[bool, ...], str, str], ...]  # (service_id, weekdays[7], start, end)
    calendar_dates: dict[str, list[tuple[str, bool]]]  # date_iso -> [(service_id, added)]


@lru_cache(maxsize=16)
def _load_feed(zip_path: Path) -> _ParsedFeed:
    """Parse static GTFS zip into compact trip and calendar structures (cached per zip)."""
    stations = _station_coords()
    with zipfile.ZipFile(zip_path) as z:
        raw_stops = {r["stop_id"]: r for r in _read_csv(z, "stops.txt")}
        # Map each GTFS stop_id -> parent station's index in maps/data/stations.csv (or None)
        station_idx_by_id: dict[str, int | None] = {}
        for sid, r in raw_stops.items():
            parent_id = r.get("parent_station") or sid
            if parent_id not in station_idx_by_id:
                pr = raw_stops.get(parent_id, r)
                try:
                    lat, lon = float(pr["stop_lat"]), float(pr["stop_lon"])
                except (KeyError, ValueError):
                    station_idx_by_id[parent_id] = None
                else:
                    station_idx_by_id[parent_id] = _match_station_idx(lat, lon, stations)
            station_idx_by_id[sid] = station_idx_by_id[parent_id]

        trip_meta: dict[str, tuple[str, str, str]] = {}
        for r in _read_csv(z, "trips.txt"):
            if r.get("route_id", "") in EXCLUDED_ROUTES:
                continue
            trip_meta[r["trip_id"]] = (r["service_id"], r.get("route_id", ""), r.get("trip_short_name") or r["trip_id"])

        by_trip: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
        for r in _read_csv(z, "stop_times.txt"):
            tid = r["trip_id"]
            if tid not in trip_meta:
                continue
            idx = station_idx_by_id.get(r["stop_id"])
            if idx is None:
                continue
            t_str = r.get("departure_time") or r.get("arrival_time")
            if not t_str:
                continue
            by_trip[tid].append((int(r["stop_sequence"]), gtfs_seconds(t_str), idx))

        trips: list[_TripInfo] = []
        for tid, rows in by_trip.items():
            rows.sort(key=lambda x: x[0])
            stops_list = [idx for _, _, idx in rows]
            if len(stops_list) < 2:
                continue
            # Infer direction directly from station index order (0 south, 1 north)
            if all(b > a for a, b in zip(stops_list, stops_list[1:])):
                direction = 0
            elif all(b < a for a, b in zip(stops_list, stops_list[1:])):
                direction = 1
            else:
                continue
            service_id, route_id, name = trip_meta[tid]
            times = [t for _, t, _ in rows]
            trips.append(_TripInfo(service_id, route_id, min(times), max(times), tuple(stops_list), direction,
                                   name=name, times=tuple(times)))

        iso = lambda ymd: f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:]}"
        calendar = tuple(
            (r["service_id"], tuple(r.get(d) == "1" for d in DAYS), iso(r["start_date"]), iso(r["end_date"]))
            for r in _read_csv(z, "calendar.txt")
        )
        cal_dates: dict[str, list[tuple[str, bool]]] = defaultdict(list)
        for r in _read_csv(z, "calendar_dates.txt"):
            cal_dates[iso(r["date"])].append((r["service_id"], r["exception_type"] == "1"))

    return _ParsedFeed(tuple(trips), calendar, dict(cal_dates))


def _active_services(feed: _ParsedFeed, day: str) -> set[str]:
    dow = date.fromisoformat(day).weekday()
    active = {sid for sid, days, start, end in feed.calendar if days[dow] and start <= day <= end}
    for sid, added in feed.calendar_dates.get(day, ()):
        (active.add if added else active.discard)(sid)
    return active


def from_zip(
    zip_path: Path,
    t0_unix: float,
    *,
    buffer_s: float = BUFFER_S,
    p_unknown: float = P_UNKNOWN,
    p_skip_known: float = P_SKIP_KNOWN,
    p_skip_unknown: float = P_SKIP_UNKNOWN,
) -> tuple[StopPattern, ...]:
    """Candidate stop patterns for `t0_unix` from a specific static GTFS zip."""
    tr = trackmod.load()
    n = len(tr.stations)
    day = service_date(t0_unix)
    t_gtfs = t0_unix - service_day_origin(day)
    feed = _load_feed(zip_path)
    active = _active_services(feed, day)

    counts: Counter[tuple[tuple[int, ...], int]] = Counter()
    routes: dict[tuple[tuple[int, ...], int], Counter[str]] = defaultdict(Counter)
    for trip in feed.trips:
        if trip.service_id not in active:
            continue
        if trip.t_start - buffer_s <= t_gtfs <= trip.t_end + buffer_s:
            key = (trip.stops, trip.direction)
            counts[key] += 1
            if trip.route_id:
                routes[key][trip.route_id] += 1

    total = sum(counts.values())
    if total == 0:
        return unknown_only(n, p_skip=p_skip_unknown)

    out: list[StopPattern] = []
    # Order NB (direction 1) first, then SB (direction 0); within each direction,
    # known patterns alphabetically by route name (ties broken by trip count, then stops),
    # followed by the unknown fallback for that direction.
    for direction, dir_label, unk_stops in (
        (1, "NB", tuple(range(n - 1, -1, -1))),
        (0, "SB", tuple(range(n))),
    ):
        group = []
        for (stops, d), c in counts.items():
            if d != direction:
                continue
            route_label = "/".join(r for r, _ in routes[(stops, d)].most_common())
            label = f"{route_label} {dir_label} ({len(stops)} stops)" if route_label else f"{dir_label} ({len(stops)} stops)"
            group.append((route_label, -c, stops, StopPattern(
                stops=stops,
                direction=direction,
                prior=(1.0 - p_unknown) * c / total,
                p_skip=p_skip_known,
                name=label,
                route=route_label,
            )))
        group.sort(key=lambda item: (item[0], item[1], item[2]))
        out.extend(item[3] for item in group)
        if p_unknown > 0:
            out.append(StopPattern(
                unk_stops, direction, p_unknown / 2.0, p_skip_unknown,
                f"unknown {dir_label}", route="Unknown", is_unknown=True,
            ))
    return tuple(out)


def for_time(
    t0_unix: float,
    gtfs_dir: Path = paths.GTFS,
    *,
    buffer_s: float = BUFFER_S,
    p_unknown: float = P_UNKNOWN,
    p_skip_known: float = P_SKIP_KNOWN,
    p_skip_unknown: float = P_SKIP_UNKNOWN,
) -> tuple[StopPattern, ...]:
    """Candidate stop patterns for `t0_unix`, using the static GTFS zip for its service day.
    Falls back to 100% unknown if no zip exists or no trips overlap the window."""
    day = service_date(t0_unix)
    zp = zip_for_date(day, gtfs_dir)
    if zp is None:
        return unknown_only(len(trackmod.load().stations), p_skip=p_skip_unknown)
    return from_zip(
        zp, t0_unix,
        buffer_s=buffer_s, p_unknown=p_unknown,
        p_skip_known=p_skip_known, p_skip_unknown=p_skip_unknown,
    )
