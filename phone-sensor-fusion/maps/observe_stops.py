"""Where trains are seen standing at each station, from the GTFS-RT vehicle positions the
main pipeline decoded (`just build <dates>` in the repo root: data/derived/<date>/vp.parquet).
Writes maps/data/seen_stops.csv (checked in): station, direction of the trips (S / N), lat, lon, n.

A train is standing where two fixes of one trip in a row, at most GAP_S apart, are the same
point. The feed rounds positions to 0.0001 degrees (about 10 m), so one fix is good to 5 m;
the mean of the standing fixes of many trains, within TRIM_M of their median, is better.
At a station that is not a terminal a train stands under a minute, so only one fix in a few
dozen stops is such a pair: a month of the feed sees 10 to 100 trains per station and
direction, none at Stanford and too few at some others (maps/build_track.py wants MIN_SEEN,
and falls back on the platform's outline).

The point the feed reports is about the middle of the train (at San Francisco it is
85 m from the buffer stops, and the train is 157 m long).

    python -m maps.observe_stops      # after maps.build_track; then maps.build_track again
"""

import csv

import numpy as np
import polars as pl

from common import paths
from maps.projection import to_ll, to_xy
from maps.stops import TERMINAL_TRACKS, TRACK_OF

DATA = paths.HERE / "maps" / "data"
VP = paths.REPO / "data" / "derived"  # the main pipeline's tables, one folder per service date
GAP_S = 100.0
RADIUS_M = 150.0  # standing fixes this close to where the platform says a train stands are at this station
TRIM_M = 25.0
SOUTHBOUND_ID = 1  # the feed's direction_id of a southbound trip


def standing() -> pl.DataFrame:
    """One row per (date, trip, point) at which the trip was seen twice in a row."""
    files = sorted(VP.glob("*/vp.parquet"))
    if not files:
        raise SystemExit(f"no vehicle positions in {VP}: run `just build <dates>` in the repo root")
    vp = pl.concat([pl.read_parquet(f, columns=["trip_id", "direction_id", "t_epoch", "lat", "lon"])
                    .with_columns(day=pl.lit(f.parent.name)) for f in files])
    again = [pl.col(c) == pl.col(c).shift(1) for c in ("day", "trip_id", "lat", "lon")]
    return (vp.sort("day", "trip_id", "t_epoch")
            .filter(pl.all_horizontal(again) & (pl.col("t_epoch") - pl.col("t_epoch").shift(1) < GAP_S))
            .unique(["day", "trip_id", "lat", "lon"]))


def main():
    fixes = standing()
    x, y = to_xy.transform(fixes["lon"].to_numpy(), fixes["lat"].to_numpy())
    southbound = fixes["direction_id"].to_numpy() == SOUTHBOUND_ID
    places = [r for r in csv.DictReader((DATA / "stops.csv").open()) if r["used"] == "1"]
    out = []
    letter = {track: d for d, track in TRACK_OF.items()}
    for name, d in dict.fromkeys((r["station"], letter[r["track"]]) for r in places):
        mine = [r for r in places if (r["station"], letter[r["track"]]) == (name, d)]
        cx, cy = np.mean([to_xy.transform(float(r["lon"]), float(r["lat"])) for r in mine], axis=0)
        # at a terminal the train stands in the same place whichever way its trip goes
        m = (np.hypot(x - cx, y - cy) < RADIUS_M) & ((name in TERMINAL_TRACKS) | (southbound == (d == "S")))
        if not m.any():
            continue
        px, py = x[m], y[m]
        keep = np.hypot(px - np.median(px), py - np.median(py)) < TRIM_M
        lon, lat = to_ll.transform(px[keep].mean(), py[keep].mean())
        out.append((name, d, f"{lat:.6f}", f"{lon:.6f}", int(keep.sum())))
        print(f"{name:34s} {d}  {int(keep.sum()):4d} standing trains ({int(m.sum())} within {RADIUS_M:.0f} m), "
              f"{np.hypot(px[keep].mean() - cx, py[keep].mean() - cy):5.1f} m from the platform's place")
    with (DATA / "seen_stops.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["station", "direction", "lat", "lon", "n"])
        w.writerows(out)
    print(f"{len(fixes)} standing fixes in {fixes['day'].n_unique()} days -> {DATA / 'seen_stops.csv'}")


if __name__ == "__main__":
    main()
