"""Where a train stands at each station, per direction and per platform track, measured
along the track it runs on (maps/build_track.py writes the result to maps/data/).

Two routes through OSM's track graph, one per direction, each on the track a local train of
that direction uses: main track 2 southbound and 1 northbound (right-hand running), the
outer tracks at the four-track stations (Bayshore, Lawrence), tracks 3 and 2 past Santa
Clara and College Park. Each route is a track of the map (TRACK_OF). Every position on a
route is `s`: metres along *that route* from the San Francisco buffer stops, so the
difference of two stations' `s` on one is the distance a train on it runs between them. The two routes differ in length: the
outside of every curve is longer (a few metres per leg; 30 m around the curve out of San
Francisco).

At a station, the track's platform face is the stretch of the platform's outline within
FACE_M of the track. The train stands with its north end at the north end of the face, in
both directions: that is the rule of Caltrain's standard drawing SD-3001 (the "spot cab"
signs put the mini-high platform at the second car from the north), and it is where the
GTFS-RT vehicle positions of standing trains are (maps/observe_stops.py): STAND_M south of
the face's north end at nearly every station, whatever the platform's length. The signs
themselves are in no data source we found. "Where the train stands" is the point of the
train that the feed reports, about its middle.

San Francisco, San Jose Diridon and Tamien have several platform tracks, and Diridon's and
Tamien's platforms are much longer than a train: every (track, place on the platform) is a
row, and `used` marks the ones whose mean stands for the station (at San Francisco, every
track, against the buffer stops; at the other two, the north end of every track, where
nineteen standing trains in twenty are seen at Diridon).
"""

from __future__ import annotations

import heapq
from collections import defaultdict

import numpy as np
from shapely.geometry import LineString, Point

TRAIN_M = 157.0  # a seven-car Stadler KISS
STAND_M = 79.0  # the train's reported point south of the face's north end: the median over the stations seen
SF_STAND_M = 85.0  # ... and south of the buffer stops at San Francisco (as seen)
FACE_M = 5.0  # a platform edge this close to a track's centre line is that track's face
STATION_M = 300.0  # a station's platforms are within this of its position
MAX_TURN_DEG = 45.0  # a sharper bend at a node is a train reversing through a switch
CORRIDOR_M = 150.0  # ways this close to the reference line make up the graph

SOUTH, NORTH = 1, -1
TRACK_OF = {"S": "sb", "N": "nb"}  # the track (maps/build_track.py) a local train of each direction runs on
SF, SJ, TAMIEN = "San Francisco 4th & King Street", "San Jose Diridon", "Tamien"
# (northbound, southbound) railway:track_ref of the platform tracks where they aren't (1, 2)
PLATFORM_TRACKS = {"Bayshore": ("3", "4"), "Lawrence": ("3", "4"), "Millbrae": ("4", "5"),
                   "Santa Clara": ("2", "3"), "College Park": ("2", "3")}
# the stations where a train of either direction may stand on any of several tracks
TERMINAL_TRACKS = {SF: [str(k) for k in range(1, 13)], SJ: [str(k) for k in range(1, 10)],
                   TAMIEN: ["2", "siding"]}
MAIN_TERMINAL_TRACK = {SF: "7", SJ: "4", TAMIEN: "2"}  # the one each direction's route runs through
# where on a platform much longer than the train it may stand: this share of the spare
# length further south than at the north end
LONG_PLATFORM_PLACES = {"north": 0.0, "middle": 0.5, "south": 1.0}
LONG_PLATFORM_M = 1.5 * TRAIN_M


class Graph:
    """OSM rail ways near the reference line, as a graph over their nodes."""

    def __init__(self, ways, to_xy, ref_tree):
        self.xy, self.adj, self.ways = {}, defaultdict(list), {}
        for w in ways:
            pts = [to_xy.transform(p["lon"], p["lat"]) for p in w["geometry"]]
            d, i = ref_tree.query(pts)
            if d.min() > CORRIDOR_M:
                continue
            pd = w["tags"].get("railway:preferred_direction")
            along = SOUTH if i[-1] > i[0] else NORTH
            w["_dir"] = 0 if pd not in ("forward", "backward") else along if pd == "forward" else -along
            self.ways[w["id"]] = w
            for (a, p), (b, q) in zip(zip(w["nodes"], pts), zip(w["nodes"][1:], pts[1:])):
                self.xy[a], self.xy[b] = p, q
                length = float(np.hypot(p[0] - q[0], p[1] - q[1]))
                self.adj[a].append((b, length, w["id"]))
                self.adj[b].append((a, length, w["id"]))

    def _cost(self, wid, direction):
        w = self.ways[wid]
        service = w["tags"].get("service")
        m = 10.0 if service in ("yard", "spur") else 3.0 if service else 1.0
        return m * (3.0 if w["_dir"] == -direction else 1.0)

    def route(self, a, b, direction):
        """Nodes from a to b: the shortest way a train can run (no turning back at a switch:
        the track never bends by more than MAX_TURN_DEG at a node), with the other
        direction's track, sidings and crossovers counted three times their length, so
        that it stays on its own track."""
        start = (None, a)
        dist, prev, heap, end = {start: 0.0}, {}, [(0.0, 0, start)], None
        n = 0
        while heap:
            d, _, state = heapq.heappop(heap)
            before, i = state
            if i == b:
                end = state
                break
            if d > dist[state]:
                continue
            for j, length, wid in self.adj[i]:
                if j == before or (before is not None and self._turn(before, i, j) > MAX_TURN_DEG):
                    continue
                nd, nxt = d + length * self._cost(wid, direction), (i, j)
                if nd < dist.get(nxt, np.inf):
                    dist[nxt], prev[nxt] = nd, state
                    n += 1
                    heapq.heappush(heap, (nd, n, nxt))
        if end is None:
            raise ValueError(f"no way from node {a} to node {b}")
        path = [end]
        while path[-1] != start:
            path.append(prev[path[-1]])
        return [i for _, i in path[::-1]]

    def _turn(self, a, b, c):
        (ax, ay), (bx, by), (cx, cy) = self.xy[a], self.xy[b], self.xy[c]
        u, v = (bx - ax, by - ay), (cx - bx, cy - by)
        return abs(np.degrees(np.arctan2(u[0] * v[1] - u[1] * v[0], u[0] * v[0] + u[1] * v[1])))

    def track_node(self, xy, ref):
        """The node nearest xy on a way of this railway:track_ref ("siding": a siding)."""
        best = (np.inf, None)
        for w in self.ways.values():
            t = w["tags"]
            if (t.get("service") == "siding") if ref == "siding" else (t.get("railway:track_ref") == ref and not t.get("service")):
                for i in w["nodes"]:
                    d = float(np.hypot(self.xy[i][0] - xy[0], self.xy[i][1] - xy[1]))
                    if d < best[0]:
                        best = (d, i)
        return best[1]

    def line(self, path):
        return LineString([self.xy[i] for i in path])


def _dedupe(path):
    return [p for k, p in enumerate(path) if k == 0 or p != path[k - 1]]


def _face(line: LineString, platforms, near) -> tuple[float, float] | None:
    """(from, to) along the line of the longest platform edge within FACE_M of it, among
    the platforms within STATION_M of the point `near`."""
    best = None
    for geom in platforms:
        if geom.distance(near) > STATION_M or geom.distance(line) > FACE_M:
            continue
        n = max(int(geom.length), 2)
        pts = [geom.interpolate(k / n, normalized=True) for k in range(n + 1)]
        along = [line.project(p) for p in pts if line.distance(p) <= FACE_M]
        if len(along) > 1 and (best is None or max(along) - min(along) > best[1] - best[0]):
            best = (min(along), max(along))
    return best


def measure(ways, platform_geoms, stations, to_xy, ref_tree):
    """Every place a train may stand. stations: [(name, (x, y) near its platforms)], north to
    south, San Francisco's at the buffer stops. Returns rows (dicts): station, direction ("S"/"N"), track, place, s_m (middle
    the direction's route), face_north_m, face_south_m, x, y (of that place), used (1: counts
    in the mean that stands for the station), and each direction's route as a line
    ({"S": LineString, "N": ...}, in the projection's metres)."""
    g = Graph(ways, to_xy, ref_tree)
    names = [n for n, _ in stations]
    at = dict(stations)
    rows, lines = [], {}
    for direction, letter in ((SOUTH, "S"), (NORTH, "N")):
        def node(name, track=None):
            nb, sb = PLATFORM_TRACKS.get(name, ("1", "2"))
            return g.track_node(at[name], track or MAIN_TERMINAL_TRACK.get(name) or (sb if direction == SOUTH else nb))

        def through(nodes):
            path = []
            for a, b in zip(nodes, nodes[1:]):
                path += g.route(a, b, direction)
            return _dedupe(path)

        # the route, always built north to south (s grows southwards in both directions)
        main = through([node(n) for n in names])
        main_line = g.line(main)
        lines[letter] = main_line
        s_of = {i: main_line.project(Point(g.xy[i])) for i in main}

        for k, name in enumerate(names):
            for track in TERMINAL_TRACKS.get(name, [None]):
                if track is None or track == MAIN_TERMINAL_TRACK[name]:
                    line, shift = main_line, 0.0
                else:
                    # a branch through this track from the neighbouring stations' nodes on
                    # the route; its s continues the route's at the node it leaves from
                    t_node = g.track_node(at[name], track)
                    if name == SF:  # t_node is the track's buffer stop
                        b = node(names[1])
                        line = g.line(through([t_node, b]))
                        shift = s_of[b] - line.length
                    else:
                        a = node(names[k - 1])
                        nodes = [a, t_node] + ([node(names[k + 1])] if k + 1 < len(names) else [])
                        try:
                            line, shift = g.line(through(nodes)), s_of[a]
                        except ValueError:  # OSM has no way through this track for this direction
                            print(f"  no {letter}B route through {name} track {track}")
                            continue
                face = _face(line, platform_geoms, Point(at[name]))
                if face is None:
                    continue
                north, south = face[0] + shift, face[1] + shift
                spare = (south - north) - TRAIN_M
                if name == SF:  # against the buffer stops, whatever the platform's outline says
                    places = {"buffer": shift + SF_STAND_M}
                elif south - north > LONG_PLATFORM_M:
                    places = {p: north + f * spare + STAND_M for p, f in LONG_PLATFORM_PLACES.items()}
                else:
                    places = {"spot": north + STAND_M}
                for place, s in places.items():
                    at_xy = line.interpolate(s - shift)
                    rows.append({"station": name, "direction": letter, "track": track or PLATFORM_TRACKS.get(name, ("1", "2"))[direction == SOUTH],
                                 "place": place, "s_m": s, "face_north_m": north, "face_south_m": south,
                                 "x": at_xy.x, "y": at_xy.y, "used": int(place in ("buffer", "spot", "north"))})
    return rows, lines
