"""Build the track model of the Caltrain main line from the OSM download
(maps/fetch_osm.py) and write it, checked in, to maps/data/.

The line is sections, north to south, each with one or more tracks; every file is keyed
by (section, track), and `s_m` is metres into the section along that track, increasing
southwards. A position on the line is (section, track, s_m). For now there is one section,
`line`, from the San Francisco buffer stops to Tamien, with two tracks: `sb`, the track a
southbound local train uses, and `nb`, a northbound one's (maps/stops.py). Metres on one
track are not metres on the other: the outside of every curve is longer.

  profile.csv    every 10 m of every track: section, track, s_m, lat, lon, heading_deg
                 (compass, of travel southwards), curvature_per_m (positive = turning left
                 when travelling southwards)
  stations.csv   where a train stands at each station on each track: station, section,
                 track, s_m; from ("seen": the vehicle positions, maps/observe_stops.py;
                 "platform": the platform's outline in OSM); lat, lon (OSM station node);
                 milepost_mi (OSM railway:position, for cross-checking only). Stations
                 north to south. The distance between two stations is the difference of
                 their s_m on the track of the direction of travel.
  stops.csv      every place a train may stand: station, section, track, platform_track
                 (OSM's railway:track_ref), place (spot | buffer | north | middle |
                 south), s_m, the platform face's two ends, lat, lon, used (1: in the mean
                 that stands for the station where no trains were seen)
  points.csv     kind (switch | level_crossing), section, track, s_m, lat, lon: on or
                 beside that track

The tracks are found from a reference line: the shortest path through the "Caltrain
Peninsula Subdivision" main-track ways from the San Francisco station to Tamien. It is
written nowhere.

    python -m maps.build_track
"""

import csv
import heapq
import json
from collections import defaultdict

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point

from common import paths
from maps.projection import to_ll, to_xy
from maps import stops as stops_

OUT = paths.HERE / "maps" / "data"
SECTION = "line"
TRACK_OF = stops_.TRACK_OF
SEEN = OUT / "seen_stops.csv"  # maps/observe_stops.py
STEP_M = 10.0
CURV_SMOOTH_M = 50.0  # OSM vertices are hand-traced: smooth heading before differentiating
MIN_SEEN = 3  # standing trains seen at a station (maps/observe_stops.py, within 25 m of each other) before their mean is believed
POINT_MAX_OFFSET_M = 12.0  # switches / crossings this close to a track are on it or on the one beside it


def load(name):
    return json.loads(paths.derived("maps", f"osm_{name}.json").read_text())["elements"]


def centerline(ways, start_ll, end_ll):
    """Shortest path through the ways' vertices (joined where coordinates coincide)."""
    idx, pts, adj = {}, [], defaultdict(list)
    for w in ways:
        prev = None
        for p in w["geometry"]:
            key = (round(p["lat"], 7), round(p["lon"], 7))
            if key not in idx:
                idx[key] = len(pts)
                pts.append(to_xy.transform(p["lon"], p["lat"]))
            i = idx[key]
            if prev is not None and prev != i:
                d = float(np.hypot(*np.subtract(pts[i], pts[prev])))
                adj[i].append((prev, d)); adj[prev].append((i, d))
            prev = i
    pts = np.array(pts)
    tree = cKDTree(pts)
    a = tree.query(to_xy.transform(start_ll[1], start_ll[0]))[1]
    b = tree.query(to_xy.transform(end_ll[1], end_ll[0]))[1]
    dist, prev, heap = {a: 0.0}, {}, [(0.0, a)]
    while heap:
        d, i = heapq.heappop(heap)
        if i == b:
            break
        if d > dist[i]:
            continue
        for j, w in adj[i]:
            if d + w < dist.get(j, np.inf):
                dist[j], prev[j] = d + w, i
                heapq.heappush(heap, (d + w, j))
    path = [b]
    while path[-1] != a:
        path.append(prev[path[-1]])
    return pts[path[::-1]]


def resample(line):
    """A line (vertices [n, 2], projection metres) every STEP_M: s, x, y, heading (compass
    degrees of travel along it), curvature (1/m, positive = turning left)."""
    line = line[np.r_[True, np.hypot(*np.diff(line, axis=0).T) > 0]]
    s_v = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
    s = np.arange(0, s_v[-1], STEP_M)
    x, y = np.interp(s, s_v, line[:, 0]), np.interp(s, s_v, line[:, 1])
    k = CURV_SMOOTH_M / STEP_M
    xs, ys = gaussian_filter1d(x, k, mode="nearest"), gaussian_filter1d(y, k, mode="nearest")
    dx, dy = np.gradient(xs, s), np.gradient(ys, s)
    theta = np.unwrap(np.arctan2(dy, dx))  # math angle, counter-clockwise positive
    return s, x, y, (90 - np.degrees(theta)) % 360, np.gradient(theta, s)


def main():
    ways = [w for w in load("rail") if "Peninsula Subdivision" in w["tags"].get("name", "")]
    nodes = load("nodes")
    stations = {n["tags"]["name"]: n for n in nodes
                if n["tags"].get("railway") in ("station", "halt")
                and "Caltrain" in n["tags"].get("network", "")}
    sf = stations["San Francisco 4th & King Street"]
    tam = stations["Tamien"]
    line = centerline(ways, (sf["lat"], sf["lon"]), (tam["lat"], tam["lon"]))

    s, x, y, _, _ = resample(line)
    tree = cKDTree(np.c_[x, y])

    def project(n):
        d, i = tree.query(to_xy.transform(n["lon"], n["lat"]))
        return s[i], d

    # Where trains stand (maps/stops.py), per direction along its own track
    geoms = []
    for p in load("platforms"):
        for g in [p["geometry"]] if "geometry" in p else [m["geometry"] for m in p.get("members", []) if "geometry" in m]:
            if len(g) > 1:
                geoms.append(LineString([to_xy.transform(q["lon"], q["lat"]) for q in g]))
    ours = sorted(((project(n)[0], name) for name, n in stations.items() if project(n)[1] < 100))
    near = [(name, (x[0], y[0]) if name == stops_.SF else to_xy.transform(stations[name]["lon"], stations[name]["lat"]))
            for _, name in ours]
    places, routes = stops_.measure(load("rail"), geoms, near, to_xy, tree)
    OUT.mkdir(exist_ok=True)
    with (OUT / "profile.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["section", "track", "s_m", "lat", "lon", "heading_deg", "curvature_per_m"])
        for d, track in TRACK_OF.items():
            ts, tx, ty, heading, curvature = resample(np.array(routes[d].coords))
            lon, lat = to_ll.transform(tx, ty)
            for r in zip(ts, lat, lon, heading, curvature):
                w.writerow([SECTION, track, f"{r[0]:.0f}", f"{r[1]:.6f}", f"{r[2]:.6f}", f"{r[3]:.2f}", f"{r[4]:.3e}"])
    with (OUT / "stops.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["station", "section", "track", "platform_track", "place", "s_m", "face_north_m", "face_south_m", "lat", "lon", "used"])
        for r in places:
            lo, la = to_ll.transform(r["x"], r["y"])
            w.writerow([r["station"], SECTION, TRACK_OF[r["direction"]], r["track"], r["place"], f"{r['s_m']:.1f}",
                        f"{r['face_north_m']:.1f}", f"{r['face_south_m']:.1f}", f"{la:.6f}", f"{lo:.6f}", r["used"]])
    seen = {}
    if SEEN.exists():
        for r in csv.DictReader(SEEN.open()):
            if int(r["n"]) >= MIN_SEEN and r["station"] != stops_.SF:  # there the buffer stops say it better
                seen[r["station"], r["direction"]] = to_xy.transform(float(r["lon"]), float(r["lat"]))
    rows = []
    for _, name in ours:
        n, s_dir, source = stations[name], {}, {}
        for d in TRACK_OF:
            if (name, d) in seen:
                s_dir[d], source[d] = routes[d].project(Point(seen[name, d])), "seen"
            else:
                mine = [r for r in places if r["station"] == name and r["direction"] == d and r["used"]]
                s_dir[d], source[d] = float(np.mean([r["s_m"] for r in mine])), "platform"
            if not 0 < s_dir[d] < routes[d].length:
                raise SystemExit(f"{name}: a train stands off the end of track {TRACK_OF[d]}")
        rows.append((name, s_dir, source, n["lat"], n["lon"], n["tags"].get("railway:position", "").replace("mi:", "")))
    with (OUT / "stations.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["station", "section", "track", "s_m", "from", "lat", "lon", "milepost_mi"])
        for name, s_dir, source, la, lo, mp in rows:
            for d, track in TRACK_OF.items():
                w.writerow([name, SECTION, track, f"{s_dir[d]:.1f}", source[d], la, lo, mp])

    pts = []
    for n in nodes:
        kind = n["tags"].get("railway")
        if kind in ("switch", "level_crossing"):
            at = Point(to_xy.transform(n["lon"], n["lat"]))
            for d, track in TRACK_OF.items():
                if routes[d].distance(at) <= POINT_MAX_OFFSET_M:
                    pts.append((track, routes[d].project(at), kind, n["lat"], n["lon"]))
    pts.sort()
    with (OUT / "points.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kind", "section", "track", "s_m", "lat", "lon"])
        for track, s_n, kind, la, lo in pts:
            w.writerow([kind, SECTION, track, f"{s_n:.0f}", la, lo])

    print(f"tracks {', '.join(f'{TRACK_OF[d]} {routes[d].length / 1000:.2f} km' for d in TRACK_OF)}; "
          f"{len(rows)} stations, {len(places)} places to stand, {len(pts)} points")
    # each leg, per track, against the mileposts OSM records for the stations
    prev = None
    for name, s_dir, source, _, _, mp in rows:
        line_ = f"{name:34s} sb {s_dir['S']:8.1f} ({source['S']:8s}) nb {s_dir['N']:8.1f} ({source['N']:8s})"
        if prev:
            line_ += f"  leg sb {s_dir['S']-prev[0]['S']:7.1f} nb {s_dir['N']-prev[0]['N']:7.1f}"
            if mp and prev[1]:
                line_ += f"  mileposts {(float(mp)-float(prev[1]))*1609.344:6.0f}"
        prev = (s_dir, mp)
        print(line_)


if __name__ == "__main__":
    main()
