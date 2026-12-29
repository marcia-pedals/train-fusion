"""Read the track model that maps/build_track.py wrote to maps/data/."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from functools import cache, cached_property

import numpy as np
from scipy import ndimage

from common import paths

DATA = paths.HERE / "maps" / "data"
DECLINATION_DEG = 12.9  # magnetic north is this far east of true north on the Peninsula (2026)


SOUTH, NORTH = 1, -1  # a direction of travel: s_m increasing, decreasing
USUAL_TRACK = {SOUTH: ("line", "sb"), NORTH: ("line", "nb")}  # (section, track) of a train of each direction


@dataclass(frozen=True)
class Profile:
    """One track of one section. s is metres into the section along this track, increasing
    southwards; not comparable with s on another track."""
    section: str
    track: str
    s: np.ndarray  # every 10 m
    curvature: np.ndarray  # 1/m at s; positive = turning left when travelling southwards
    heading: np.ndarray  # compass degrees of travel southwards
    elev_s: np.ndarray  # every 50 m
    elev: np.ndarray  # m above sea level there

    @cached_property
    def _uniform_s(self) -> tuple[float, float] | None:
        if len(self.s) < 2:
            return None
        d = np.diff(self.s)
        step = float(d[0])
        if step > 0 and np.allclose(d, step, rtol=0.0, atol=1e-9):
            return float(self.s[0]), 1.0 / step
        return None

    def curvature_at(self, s):
        info = self._uniform_s
        if info is None:
            return np.interp(s, self.s, self.curvature)
        s0, inv = info
        y = self.curvature
        n = len(y) - 1
        u = (np.asarray(s, dtype=float) - s0) * inv
        nan = np.isnan(u)
        if nan.any():
            u = np.where(nan, 0.0, u)
        u = np.clip(u, 0.0, float(n))
        i = np.minimum(u.astype(np.intp), n - 1)
        out = y[i] + (u - i) * (y[i + 1] - y[i])
        if nan.any():
            out = np.where(nan, np.nan, out)
        return float(out) if np.ndim(s) == 0 else out

    def heading_at(self, s, direction=SOUTH):
        """Compass heading (degrees) of travel in the direction (may be an array, broadcast
        against s)."""
        east, north = np.interp(s, self.s, self._heading_east), np.interp(s, self.s, self._heading_north)
        return (np.degrees(np.arctan2(east, north)) + np.where(np.asarray(direction) > 0, 0, 180)) % 360

    @cached_property
    def _heading_east(self):
        return np.sin(np.radians(self.heading))

    @cached_property
    def _heading_north(self):
        return np.cos(np.radians(self.heading))

    def elevation_at(self, s):
        """Track elevation (m): maps/data/elevation.csv (maps/fetch_elevation.py) after a
        350 m median filter, because the bare-earth DEM drops into every road underpass
        that the track bridges."""
        return np.interp(s, self.elev_s, self.elev)


@dataclass(frozen=True)
class Line:
    """The line: sections north to south, each with one or more tracks (maps/build_track.py;
    for now one section with a track per direction). There is no position along the line
    as a whole: a place is (section, track, s), and what the model asks for is a leg, from
    one station to another, and metres into it."""
    stations: tuple[str, ...]  # north to south
    profiles: dict[tuple[str, str], Profile]  # by (section, track)
    stands: dict[tuple[str, str], np.ndarray]  # by (section, track): [n_stations] s where a train stands at each station

    def profile(self, direction) -> Profile:
        """The track a train of this direction runs on."""
        return self.profiles[USUAL_TRACK[direction]]

    def stand(self, direction) -> np.ndarray:
        """[n_stations] s on profile(direction) where a train of this direction stands."""
        return self.stands[USUAL_TRACK[direction]]

    def leg_m(self, a, b):
        """Metres a train runs from station a to station b (indices, north to south; arrays
        broadcast): along the track of its direction, between where it stands at each."""
        a, b = np.asarray(a), np.asarray(b)
        south, north = self.stand(SOUTH), self.stand(NORTH)
        return np.where(b > a, south[b] - south[a], north[a] - north[b])

    @property
    def length_m(self) -> float:
        """From where trains stand at the first station to the last."""
        return float(self.leg_m(0, len(self.stations) - 1))

    def _on_leg(self, a, b, m, what):
        """what(profile, s, direction) at m metres into the leg from station a to station b.
        a, b: [P] station indices; m: [T] or [P, T]. -> [P, T]"""
        a, b = np.atleast_1d(a), np.atleast_1d(b)
        m = np.broadcast_to(np.asarray(m, float), (len(a), np.shape(m)[-1]))
        out = np.empty(m.shape)
        for direction in (SOUTH, NORTH):
            rows = (b > a) == (direction == SOUTH)
            if rows.any():
                out[rows] = what(self.profile(direction), self.stand(direction)[a[rows], None] + direction * m[rows], direction)
        return out

    def curvature_on_leg(self, a, b, m):
        """1/m; positive = turning left as the train travels."""
        return self._on_leg(a, b, m, lambda p, s, direction: direction * p.curvature_at(s))

    def heading_on_leg(self, a, b, m):
        """Compass degrees of travel."""
        return self._on_leg(a, b, m, lambda p, s, direction: p.heading_at(s, direction))

    def elevation_on_leg(self, a, b, m):
        return self._on_leg(a, b, m, lambda p, s, direction: p.elevation_at(s))

    def heading_standing(self, direction):
        """[n_stations] compass degrees a train of this direction points when it stands at each."""
        return self.profile(direction).heading_at(self.stand(direction), direction)


def _table(name):
    """{(section, track): rows} of maps/data/<name>.csv, in the file's order."""
    out = {}
    for r in csv.DictReader((DATA / f"{name}.csv").open()):
        out.setdefault((r["section"], r["track"]), []).append(r)
    return out


@cache
def load() -> Line:
    stations, elevation = _table("stations"), _table("elevation")
    names = tuple(dict.fromkeys(r["station"] for rows in stations.values() for r in rows))
    profiles, stands = {}, {}
    for key, rows in _table("profile").items():
        e = np.array([[float(r["s_m"]), float(r["elevation_m"])] for r in elevation[key]])
        profiles[key] = Profile(*key, s=np.array([float(r["s_m"]) for r in rows]),
                                curvature=np.array([float(r["curvature_per_m"]) for r in rows]),
                                heading=np.array([float(r["heading_deg"]) for r in rows]),
                                elev_s=e[:, 0], elev=ndimage.median_filter(e[:, 1], 7, mode="nearest"))
        at = {r["station"]: float(r["s_m"]) for r in stations[key]}
        stands[key] = np.array([at.get(n, np.nan) for n in names])
    return Line(names, profiles, stands)
