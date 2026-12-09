"""Build the 1-D track model of the Caltrain main line from the OSM download
(maps/fetch_osm.py) and write it, checked in, to maps/data/:

  profile.csv   every 10 m along the reference line: s_m, lat, lon, heading_deg, curvature_per_m
  stations.csv  station; s_m, where trains stand on the reference line; s_sb_m and s_nb_m,
                where a southbound and a northbound train stands, each along its own track
                (maps/stops.py): the distance between two stations is the difference of
                the column of the direction of travel; sb_from, nb_from, what that is from
                ("seen": the vehicle positions, maps/observe_stops.py; "platform": the
                platform's outline in OSM); lat, lon (OSM station node); milepost_mi (OSM
                railway:position, for cross-checking only)
  stops.csv     every place a train may stand: station, direction (S / N), track, place
                (spot | buffer | north | middle | south), s_m along the direction's
                track, the platform face's two ends, lat, lon, used (1: in the mean that
                stands for the station where no trains were seen)
  points.csv    kind (switch | level_crossing), s_m, lat, lon

`s_m` is distance along the reference line from San Francisco, increasing southbound. The
reference line is the shortest path through the "Caltrain Peninsula Subdivision" main-track
ways from the San Francisco station to Tamien, i.e. one of the two-to-four parallel tracks:
good for looking up curvature, heading and elevation, not for distances between stations.

Curvature is signed: positive = turning left when travelling southbound (increasing s).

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
SEEN = OUT / "seen_stops.csv"  # maps/observe_stops.py
STEP_M = 10.0
CURV_SMOOTH_M = 50.0  # OSM vertices are hand-traced: smooth heading before differentiating
MIN_SEEN = 3  # standing trains seen at a station (maps/observe_stops.py, within 25 m of each other) before their mean is believed
POINT_MAX_OFFSET_M = 12.0  # switches / crossings on any of the parallel main tracks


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


def main():
    ways = [w for w in load("rail") if "Peninsula Subdivision" in w["tags"].get("name", "")]
    nodes = load("nodes")
    stations = {n["tags"]["name"]: n for n in nodes
                if n["tags"].get("railway") in ("station", "halt")
                and "Caltrain" in n["tags"].get("network", "")}
    sf = stations["San Francisco 4th & King Street"]
    tam = stations["Tamien"]
    line = centerline(ways, (sf["lat"], sf["lon"]), (tam["lat"], tam["lon"]))

    seg = np.hypot(*np.diff(line, axis=0).T)
    keep = np.r_[True, seg > 0]
    line = line[keep]
    s_v = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
    s = np.arange(0, s_v[-1], STEP_M)
    x, y = np.interp(s, s_v, line[:, 0]), np.interp(s, s_v, line[:, 1])
    # heading (compass: 0 = north, 90 = east) and curvature from the smoothed line
    k = CURV_SMOOTH_M / STEP_M
    xs, ys = gaussian_filter1d(x, k, mode="nearest"), gaussian_filter1d(y, k, mode="nearest")
    dx, dy = np.gradient(xs, s), np.gradient(ys, s)
    theta = np.unwrap(np.arctan2(dy, dx))  # math angle, counter-clockwise positive
    curvature = np.gradient(theta, s)  # + = turning left
    heading = (90 - np.degrees(theta)) % 360
    lon, lat = to_ll.transform(x, y)

    OUT.mkdir(exist_ok=True)
    with (OUT / "profile.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["s_m", "lat", "lon", "heading_deg", "curvature_per_m"])
        for r in zip(s, lat, lon, heading, curvature):
            w.writerow([f"{r[0]:.0f}", f"{r[1]:.6f}", f"{r[2]:.6f}", f"{r[3]:.2f}", f"{r[4]:.3e}"])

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
    with (OUT / "stops.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["station", "direction", "track", "place", "s_m", "face_north_m", "face_south_m", "lat", "lon", "used"])
        for r in places:
            lo, la = to_ll.transform(r["x"], r["y"])
            w.writerow([r["station"], r["direction"], r["track"], r["place"], f"{r['s_m']:.1f}",
                        f"{r['face_north_m']:.1f}", f"{r['face_south_m']:.1f}", f"{la:.6f}", f"{lo:.6f}", r["used"]])
    seen = {}
    if SEEN.exists():
        for r in csv.DictReader(SEEN.open()):
            if int(r["n"]) >= MIN_SEEN and r["station"] != stops_.SF:  # there the buffer stops say it better
                seen[r["station"], r["direction"]] = to_xy.transform(float(r["lon"]), float(r["lat"]))
    rows = []
    for _, name in ours:
        n, at, s_dir, source = stations[name], [], {}, {}
        for d in "SN":
            mine = [r for r in places if r["station"] == name and r["direction"] == d and r["used"]]
            if (name, d) in seen:
                pt = Point(seen[name, d])
                s_dir[d], source[d] = routes[d].project(pt), "seen"
                pt = routes[d].interpolate(s_dir[d])
                at.append((pt.x, pt.y))
            else:
                s_dir[d], source[d] = float(np.mean([r["s_m"] for r in mine])), "platform"
                at.append(tuple(np.mean([(r["x"], r["y"]) for r in mine], axis=0)))
        s_ref = float(s[tree.query(np.mean(at, axis=0))[1]])
        mp = n["tags"].get("railway:position", "").replace("mi:", "")
        rows.append((s_ref, name, s_dir, source, n["lat"], n["lon"], mp))
    with (OUT / "stations.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["station", "s_m", "s_sb_m", "s_nb_m", "sb_from", "nb_from", "lat", "lon", "milepost_mi"])
        for s_n, name, s_dir, source, la, lo, mp in rows:
            w.writerow([name, f"{s_n:.0f}", f"{s_dir['S']:.1f}", f"{s_dir['N']:.1f}", source["S"], source["N"], la, lo, mp])

    pts = []
    for n in nodes:
        kind = n["tags"].get("railway")
        if kind in ("switch", "level_crossing"):
            s_n, d = project(n)
            if d <= POINT_MAX_OFFSET_M:
                pts.append((s_n, kind, n["lat"], n["lon"]))
    pts.sort()
    with (OUT / "points.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kind", "s_m", "lat", "lon"])
        for s_n, kind, la, lo in pts:
            w.writerow([kind, f"{s_n:.0f}", la, lo])

    print(f"line {s[-1]/1000:.1f} km, {len(rows)} stations, {len(places)} places to stand, {len(pts)} points")
    # each leg, per direction, against the mileposts OSM records for the stations
    prev = None
    for s_n, name, s_dir, source, _, _, mp in rows:
        line_ = f"{name:34s} s={s_n/1000:7.3f} km  SB {s_dir['S']:8.1f} ({source['S']:8s}) NB {s_dir['N']:8.1f} ({source['N']:8s})"
        if prev:
            line_ += f"  leg SB {s_dir['S']-prev[0]['S']:7.1f} NB {s_dir['N']-prev[0]['N']:7.1f}"
            if mp and prev[1]:
                line_ += f"  mileposts {(float(mp)-float(prev[1]))*1609.344:6.0f}"
        prev = (s_dir, mp)
        print(line_)


if __name__ == "__main__":
    main()
