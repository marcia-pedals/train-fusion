"""The plane the map is measured in: a transverse Mercator centred on the line, true to
scale along its own meridian. The line is within 25 km of it, where a metre on the plane is
a metre on the ground to 1 in 100,000. (UTM zone 10, used before, is 0.9996 at its
meridian and 0.99966 here: every distance came out 0.034 % short, 27 m over the line.)"""

from pyproj import Transformer

PLANE = "+proj=tmerc +lat_0=37.55 +lon_0=-122.15 +k=1 +x_0=0 +y_0=0 +datum=WGS84 +units=m"
to_xy = Transformer.from_crs("EPSG:4326", PLANE, always_xy=True)  # (lon, lat) -> (x, y) m
to_ll = Transformer.from_crs(PLANE, "EPSG:4326", always_xy=True)
