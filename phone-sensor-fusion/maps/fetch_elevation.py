"""Ground elevation along every track (maps/data/profile.csv), every 50 m, from the USGS 1/3 arc-second DEM (via the
public opentopodata.org API: 100 points per request, one request per second).
Writes maps/data/elevation.csv (section, track, s_m, elevation_m), which maps/track.py
serves interpolated.

Bare-earth elevation: embankments are in it, bridges and viaducts are not (the DEM shows
the ground or water under them).

    python -m maps.fetch_elevation
"""

import csv
import json
import subprocess
import time

import numpy as np

from common import paths

DATA = paths.HERE / "maps" / "data"

STEP_M = 50.0
URL = "https://api.opentopodata.org/v1/ned10m"


def fetch(lat, lon):
    elev = []
    for i in range(0, len(lat), 100):
        locs = "|".join(f"{a:.6f},{b:.6f}" for a, b in zip(lat[i:i + 100], lon[i:i + 100]))
        for attempt in range(5):
            r = subprocess.run(["curl", "-sS", "-m", "60", "-A", "track-elevation-fetch/0.1", f"{URL}?locations={locs}"],
                               capture_output=True, text=True)
            try:
                res = json.loads(r.stdout)["results"]
                break
            except Exception:
                time.sleep(3 * (attempt + 1))
        else:
            raise SystemExit(f"elevation request failed: {r.stdout[:200]}")
        elev += [x["elevation"] for x in res]
        time.sleep(1.1)
    return elev


def main():
    rows = list(csv.DictReader((DATA / "profile.csv").open()))
    out = []
    for key in dict.fromkeys((r["section"], r["track"]) for r in rows):
        prof = np.array([[float(r[c]) for c in ("s_m", "lat", "lon")] for r in rows if (r["section"], r["track"]) == key])
        s = np.arange(0, prof[-1, 0], STEP_M)
        elev = fetch(np.interp(s, prof[:, 0], prof[:, 1]), np.interp(s, prof[:, 0], prof[:, 2]))
        out += [(*key, f"{a:.0f}", "" if b is None else f"{b:.2f}") for a, b in zip(s, elev)]
        e = np.array([np.nan if x is None else x for x in elev])
        print(f"{key[0]} {key[1]}: {len(s)} points, {np.isnan(e).sum()} missing, range {np.nanmin(e):.1f}..{np.nanmax(e):.1f} m")
    with (DATA / "elevation.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["section", "track", "s_m", "elevation_m"])
        w.writerows(out)


if __name__ == "__main__":
    main()
