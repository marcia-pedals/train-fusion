# Maps

The Caltrain main line (San Francisco – Tamien, 78 km) as a track model,
from OpenStreetMap (© OpenStreetMap contributors, ODbL).

```sh
python -m maps.fetch_osm       # Overpass API -> data/phone-sensor-fusion/maps/osm_*.json
python -m maps.build_track     # -> maps/data/*.csv (checked in); prints every leg on each track against the mileposts
python -m maps.observe_stops   # -> maps/data/seen_stops.csv (checked in), from the main pipeline's vehicle positions; then build_track again
```

The line is **sections**, north to south, each with one or more **tracks**. A position
is (section, track, `s_m`): metres into the section along that track, increasing
southwards. There is no position "along the line": metres on one track are not metres on
the one beside it. For now there is one section, `line` (San Francisco buffer stops to
Tamien), with two tracks: `sb`, the track a southbound local train runs on, and `nb`, a
northbound one's. Cutting out the places where a train has a choice of track (the two
terminals' platform tracks, the passing tracks at Bayshore and Lawrence) as sections of
their own adds rows to these files and changes none of their columns.

| file | |
|---|---|
| `data/profile.csv` | every 10 m of every track: section, track, `s_m`, lat, lon, heading, curvature |
| `data/stations.csv` | where a train stands at each of the 26 stations on each track: station, section, track, `s_m`; what it is from (`seen` or `platform`); the OSM station node, OSM's milepost |
| `data/stops.csv` | every place a train may stand: per station, section, track and platform track (and, on the long platforms, north end, middle, south end), with the platform face's two ends |
| `data/seen_stops.csv` | where standing trains are in the GTFS-RT vehicle positions, per station and direction of the trips, and how many |
| `data/elevation.csv` | ground elevation every 50 m of every track (USGS 1/3″ DEM via opentopodata.org; `python -m maps.fetch_elevation`, after `build_track`). Bare earth: it dips into road underpasses the track bridges, so median-filter it over ~300 m before use |
| `data/points.csv` | switches and level crossings on or beside each track, with `s_m` |

`maps/track.py` loads them as a `Line`. What the model asks it for is a leg, from one
station to another, and metres into it: `leg_m(a, b)` (and `labels.load.leg_m`), the
distance a train runs; `curvature_on_leg`, `heading_on_leg`, `elevation_on_leg`. Which
section and track a leg is on is the `Line`'s business (today: the track of the leg's
direction). `Line.profile(direction)` is that track, for looking at one ride.

How it is built:

- **The tracks** are two routes through OSM's track graph (`maps/stops.py`), each on the
  track a local train of its direction uses: main track 2 southbound and 1 northbound, the
  outer platform tracks at Bayshore and Lawrence, not the passing tracks. They are found
  near a reference line, the shortest path through the ways named "Caltrain Peninsula
  Subdivision" from the San Francisco station to Tamien, which is written nowhere.
- **Metres** are measured on a transverse Mercator plane centred on the line
  (`maps/projection.py`), true to 1 in 100,000 here. Not UTM, whose metres are 0.034 %
  short on the Peninsula.
- **Curvature** is the derivative of heading along a track after smoothing the geometry
  over 50 m (OSM vertices are hand-traced). Positive = turning left when travelling south.
  It is good enough that the gyro of a resting phone follows speed × curvature through
  every curve (exploration finding 6).
- **Distances between stations** are per direction: along that direction's track, between
  the places where trains of that direction stand. The two differ by a few metres per leg
  where the platforms face each other (the outside of a curve is longer), by 30 m out of
  San Francisco (four tracks round a long curve), and by 130 m either side of Santa Clara,
  whose two platforms are staggered.
- **Where a train stands on a platform.** Caltrain marks it with "spot cab" signs, which
  are in no data source we found (not in OSM, GTFS or anything Caltrain publishes). Its
  standard drawing for them (SD-3001, engineering standards) gives the rule: the north end
  of the train at the north end of the platform in both directions, so that the mini-high
  platform meets the second car from the north. The vehicle positions agree: the point
  the feed reports for a standing train (about the middle of the train) is 79 m south of
  the north end of the platform's outline in OSM, within 10 m, at most stations and
  whatever the platform's length (154 to 229 m). It is not at the middle of the platform,
  which is 10 to 55 m further south.
- **So where a train stands at a station, on each track,** is where standing trains were seen
  (`seen_stops.csv`: the mean of the standing fixes of at least 3 trains, within 25 m of
  each other), else 79 m south of the north end of the platform face (`stops.csv`). The
  seen positions matter where the rule fails: 22nd Street (both directions stand some 45 m
  further south), Palo Alto and South San Francisco northbound (30 and 20 m further south),
  Tamien (35 m). The feed rounds to about 10 m, so a seen position is good to a few metres
  with many trains and to 5 m with few. Only Stanford, and Broadway southbound, have too few.
- **Several tracks, long platforms.** `stops.csv` has every possibility. San Francisco:
  twelve tracks, the train against the buffer stops (as seen: its reported point 85 m from
  them); the tracks' ways out to the main tracks differ by up to 12 m, and the station's
  position is their mean. San Jose Diridon: tracks 2 to 9 (OSM has no way through track 1
  from the main tracks), platforms up to 385 m long; nineteen standing trains in twenty are
  seen at the north end, the rest at the south end, 200 m away, and the station's position
  is where the first are. Tamien: two tracks, one 285 m platform face, most trains 115 m
  from its north end. The model takes one position per station and track and knows
  nothing of this spread yet.
- **Checked against the rides:** with these positions instead of one position per station
  (the mean of nearby platform centres, up to 60 m off), the median size of a leg's
  distance error in cross-validation went from 20 m to 9 m (smoothed speeds; 16 m to
  7 m with the phone resting), and the motor-tone constant that each labelled leg implies
  scatters 0.4 % within a ride instead of 1.4 % (`python -m labels.build_speed` prints it).
  The speed labels are scaled to the map's distances, so after rebuilding the map:
  `python -m labels.build_speed`, then the pipeline.

Not here yet: speed limits (the main pipeline has
them in `track/speed_limits.toml`).
