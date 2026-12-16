"""Tests for GTFS stop-pattern extraction (model/patterns.py)."""

from __future__ import annotations

import csv
import io
import zipfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from maps import track as trackmod
from model import patterns

TZ = ZoneInfo("America/Los_Angeles")


def _write_csv(z: zipfile.ZipFile, name: str, fieldnames: list[str], rows: list[dict]) -> None:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fieldnames)
    w.writeheader()
    w.writerows(rows)
    z.writestr(name, buf.getvalue())


def _make_gtfs_zip(path: Path) -> Path:
    """Write a small synthetic Caltrain-like static GTFS zip using real station coords."""
    coords = patterns._station_coords()
    stops_rows = []
    for i, (name, lat, lon) in enumerate(coords):
        pid = f"st_{i:02d}"
        stops_rows.append({"stop_id": pid, "stop_name": name, "stop_lat": f"{lat:.6f}", "stop_lon": f"{lon:.6f}",
                           "location_type": "1", "parent_station": ""})
        stops_rows.append({"stop_id": f"{pid}_sb", "stop_name": f"{name} SB", "stop_lat": f"{lat:.6f}", "stop_lon": f"{lon:.6f}",
                           "location_type": "0", "parent_station": pid})
        stops_rows.append({"stop_id": f"{pid}_nb", "stop_name": f"{name} NB", "stop_lat": f"{lat:.6f}", "stop_lon": f"{lon:.6f}",
                           "location_type": "0", "parent_station": pid})

    # Weekday local (stops 0..10), weekday express (0, 1, 5, 10), weekend local (0..10 + 6),
    # late-night post-midnight trip (24:10..24:50), and an excluded South County trip.
    local_sb = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10]
    express_sb = [0, 1, 5, 10]
    local_nb = list(reversed(local_sb))
    weekend_sb = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

    trips = [
        # Two SB locals with identical stops but slightly different travel times -> must collapse to 1 pattern
        {"trip_id": "L1", "route_id": "Local Weekday", "service_id": "WD", "direction_id": "1"},
        {"trip_id": "L2", "route_id": "Local Weekday", "service_id": "WD", "direction_id": "1"},
        {"trip_id": "E1", "route_id": "Express", "service_id": "WD", "direction_id": "1"},
        {"trip_id": "N1", "route_id": "Local Weekday", "service_id": "WD", "direction_id": "0"},
        {"trip_id": "LATE", "route_id": "Local Weekday", "service_id": "WD", "direction_id": "1"},
        {"trip_id": "WK1", "route_id": "Local Weekend", "service_id": "WK", "direction_id": "1"},
        {"trip_id": "SC1", "route_id": "South County", "service_id": "WD", "direction_id": "1"},
    ]

    def _hms(sec: int) -> str:
        h, rem = divmod(sec, 3600)
        m, s = divmod(rem, 60)
        return f"{h:02d}:{m:02d}:{s:02d}"

    stop_times = []

    def add_st(tid: str, idxs: list[int], t0_s: int, step_s: int, suffix: str) -> None:
        for seq, i in enumerate(idxs, start=1):
            t = _hms(t0_s + (seq - 1) * step_s)
            stop_times.append({"trip_id": tid, "stop_sequence": str(seq), "stop_id": f"st_{i:02d}_{suffix}",
                               "arrival_time": t, "departure_time": t})

    add_st("L1", local_sb, 8 * 3600, 180, "sb")        # 08:00 .. 08:27
    add_st("L2", local_sb, 8 * 3600 + 1800, 240, "sb")  # 08:30 .. 09:06 (different run time, same stops!)
    add_st("E1", express_sb, 8 * 3600 + 600, 420, "sb")  # 08:10 .. 08:31
    add_st("N1", local_nb, 11 * 3600, 180, "nb")       # 11:00 .. 11:27 (outside 08:15 +- 1h)
    add_st("LATE", local_sb, 24 * 3600 + 600, 180, "sb")  # 24:10 .. 24:37 (00:10 next calendar day)
    add_st("WK1", weekend_sb, 8 * 3600, 180, "sb")     # 08:00 .. 08:30 (weekend service)
    add_st("SC1", [24, 25], 8 * 3600, 300, "sb")       # excluded South County

    calendar = [
        {"service_id": "WD", "monday": "1", "tuesday": "1", "wednesday": "1", "thursday": "1", "friday": "1",
         "saturday": "0", "sunday": "0", "start_date": "20260101", "end_date": "20261231"},
        {"service_id": "WK", "monday": "0", "tuesday": "0", "wednesday": "0", "thursday": "0", "friday": "0",
         "saturday": "1", "sunday": "1", "start_date": "20260101", "end_date": "20261231"},
    ]
    # Holiday on Monday 2026-05-25: remove WD, add WK
    calendar_dates = [
        {"service_id": "WD", "date": "20260525", "exception_type": "2"},
        {"service_id": "WK", "date": "20260525", "exception_type": "1"},
    ]

    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        _write_csv(z, "stops.txt", ["stop_id", "stop_name", "stop_lat", "stop_lon", "location_type", "parent_station"], stops_rows)
        _write_csv(z, "trips.txt", ["trip_id", "route_id", "service_id", "direction_id"], trips)
        _write_csv(z, "stop_times.txt", ["trip_id", "stop_sequence", "stop_id", "arrival_time", "departure_time"], stop_times)
        _write_csv(z, "calendar.txt", ["service_id", "monday", "tuesday", "wednesday", "thursday", "friday",
                                       "saturday", "sunday", "start_date", "end_date"], calendar)
        _write_csv(z, "calendar_dates.txt", ["service_id", "date", "exception_type"], calendar_dates)
    return path


def test_service_date_and_dst_origin():
    # 00:30 local on Tuesday belongs to Monday's service day
    t_late = datetime(2026, 5, 19, 0, 30, tzinfo=TZ).timestamp()
    assert patterns.service_date(t_late) == "2026-05-18"
    assert pytest.approx(t_late - patterns.service_day_origin("2026-05-18")) == 24 * 3600 + 1800

    # Spring-forward DST day (2026-03-08): noon - 12h is 23:00 PST on Mar 7, so 08:00 PDT is 8*3600 s after origin
    t_dst = datetime(2026, 3, 8, 8, 0, tzinfo=TZ).timestamp()
    assert patterns.service_date(t_dst) == "2026-03-08"
    assert pytest.approx(t_dst - patterns.service_day_origin("2026-03-08")) == 8 * 3600


def test_from_zip_filters_deduplicates_and_weights(tmp_path):
    zp = _make_gtfs_zip(tmp_path / "2026-05-01" / "caltrain.zip")
    # Regular weekday Monday 2026-05-18 at 08:15 -> matches L1, L2, E1 (not N1 at 11:00, not SC1, not WK1)
    t0 = datetime(2026, 5, 18, 8, 15, tzinfo=TZ).timestamp()
    pats = patterns.from_zip(zp, t0)

    known = [p for p in pats if not p.is_unknown]
    unk = [p for p in pats if p.is_unknown]
    assert len(known) == 2
    assert len(unk) == 2
    assert pytest.approx(sum(p.prior for p in pats)) == 1.0
    assert pytest.approx(sum(p.prior for p in unk)) == patterns.P_UNKNOWN

    # L1 + L2 collapse to one pattern with 2/3 of 0.9 = 0.6; E1 gets 1/3 of 0.9 = 0.3
    by_stops = {p.stops: p for p in known}
    local = by_stops[(0, 1, 2, 3, 4, 5, 7, 8, 9, 10)]
    express = by_stops[(0, 1, 5, 10)]
    assert local.direction == 0 and express.direction == 0
    assert pytest.approx(local.prior) == 0.6
    assert pytest.approx(express.prior) == 0.3
    assert local.p_skip == patterns.P_SKIP_KNOWN
    assert all(p.p_skip == patterns.P_SKIP_UNKNOWN for p in unk)


def test_calendar_dates_holiday_exception_and_post_midnight(tmp_path):
    zp = _make_gtfs_zip(tmp_path / "2026-05-01" / "caltrain.zip")

    # Holiday Monday 2026-05-25 at 08:15 -> runs WK service (11 stops incl. idx 6), not WD
    t_hol = datetime(2026, 5, 25, 8, 15, tzinfo=TZ).timestamp()
    known_hol = [p for p in patterns.from_zip(zp, t_hol) if not p.is_unknown]
    assert len(known_hol) == 1
    assert known_hol[0].stops == (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
    assert pytest.approx(known_hol[0].prior) == 1.0 - patterns.P_UNKNOWN

    # Post-midnight 00:20 Tuesday (belongs to Monday WD service) -> matches LATE trip
    t_late = datetime(2026, 5, 19, 0, 20, tzinfo=TZ).timestamp()
    known_late = [p for p in patterns.from_zip(zp, t_late) if not p.is_unknown]
    assert len(known_late) == 1
    assert known_late[0].stops == (0, 1, 2, 3, 4, 5, 7, 8, 9, 10)

    # Empty window at 03:30 AM -> 100% unknown fallback
    t_empty = datetime(2026, 5, 18, 3, 30, tzinfo=TZ).timestamp()
    pats_empty = patterns.from_zip(zp, t_empty)
    assert all(p.is_unknown for p in pats_empty)
    assert pytest.approx(sum(p.prior for p in pats_empty)) == 1.0


def test_zip_for_date_selection_and_missing_dir(tmp_path):
    z1 = _make_gtfs_zip(tmp_path / "2026-04-01" / "a.zip")
    z2 = _make_gtfs_zip(tmp_path / "2026-05-10" / "b.zip")
    assert patterns.zip_for_date("2026-05-18", tmp_path) == z2
    assert patterns.zip_for_date("2026-05-01", tmp_path) == z1
    assert patterns.zip_for_date("2026-03-01", tmp_path) == z1
    assert patterns.zip_for_date("2026-05-18", tmp_path / "missing") is None
    # for_time falls back cleanly to 100% unknown if no GTFS dir exists
    t0 = datetime(2026, 5, 18, 8, 15, tzinfo=TZ).timestamp()
    pats = patterns.for_time(t0, tmp_path / "missing")
    assert len(pats) == 2 and all(p.is_unknown for p in pats)
    assert len(pats[0].stops) == len(trackmod.load().stations)
