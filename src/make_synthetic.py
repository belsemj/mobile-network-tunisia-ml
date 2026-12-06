"""
make_synthetic.py
-----------------
Generates small "Ookla-like" synthetic data over the Tunisia bounding box so the
pipeline can be validated end-to-end WITHOUT the real downloads. It writes the
same file formats you will get for real:

  data/synthetic_mobile_tiles.parquet  <- same schema as Ookla mobile tiles
  data/synthetic_adm1.geojson          <- ADM1 (governorate) polygons
  data/synthetic_worldpop.tif          <- population raster (GeoTIFF)
  data/synthetic_towers.csv            <- OpenCellID-like towers

This file is ONLY for dry-running the code. Delete it for the real submission.
"""
import os, math
import numpy as np
import pandas as pd

np.random.seed(42)
OUT = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(OUT, exist_ok=True)

# Tunisia bounding box (approx)
LON_MIN, LON_MAX = 7.5, 11.6
LAT_MIN, LAT_MAX = 30.2, 37.6
Z = 16  # Ookla uses zoom-16 tiles


# ---- quadkey helpers (Bing/slippy-map tiling) ----
def lonlat_to_tilexy(lon, lat, z):
    n = 2 ** z
    x = int((lon + 180.0) / 360.0 * n)
    lat_rad = math.radians(lat)
    y = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return min(max(x, 0), n - 1), min(max(y, 0), n - 1)


def tilexy_to_quadkey(x, y, z):
    qk = []
    for i in range(z, 0, -1):
        digit = 0
        mask = 1 << (i - 1)
        if x & mask:
            digit += 1
        if y & mask:
            digit += 2
        qk.append(str(digit))
    return "".join(qk)


def tilexy_to_lonlat_corner(x, y, z):
    n = 2 ** z
    lon = x / n * 360.0 - 180.0
    lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))
    return lon, lat


# ---- 1) sample tiles inside the bbox ----
N = 6000
lons = np.random.uniform(LON_MIN, LON_MAX, N)
lats = np.random.uniform(LAT_MIN, LAT_MAX, N)

rows = []
seen = set()
for lon, lat in zip(lons, lats):
    x, y = lonlat_to_tilexy(lon, lat, Z)
    if (x, y) in seen:
        continue
    seen.add((x, y))
    qk = tilexy_to_quadkey(x, y, Z)
    lon0, lat0 = tilexy_to_lonlat_corner(x, y, Z)
    lon1, lat1 = tilexy_to_lonlat_corner(x + 1, y + 1, Z)
    clon, clat = (lon0 + lon1) / 2, (lat0 + lat1) / 2

    # "true" download speed: faster near a few urban centres + latitude gradient
    centres = [(10.18, 36.80), (10.76, 34.74), (10.10, 33.88)]  # Tunis, Sfax, Gabes-ish
    prox = max(math.exp(-((clon - cx) ** 2 + (clat - cy) ** 2) / 0.08) for cx, cy in centres)
    base = 12 + 60 * prox + 2.0 * (clat - 30)        # Mbps-ish signal
    dl_mbps = max(0.5, base + np.random.normal(0, 8))
    dl_kbps = dl_mbps * 1000.0

    # upload & latency correlate with download (so they'd leak if used)
    ul_kbps = dl_kbps * np.random.uniform(0.15, 0.35)
    lat_ms = max(5, 60 - 0.4 * dl_mbps + np.random.normal(0, 8))

    tests = max(1, int(np.random.lognormal(1.3, 1.0)))
    devices = max(1, int(tests * np.random.uniform(0.4, 1.0)))

    tile_wkt = (f"POLYGON(({lon0} {lat0}, {lon1} {lat0}, {lon1} {lat1}, "
                f"{lon0} {lat1}, {lon0} {lat0}))")
    rows.append(dict(quadkey=qk, tile=tile_wkt,
                     avg_d_kbps=round(dl_kbps, 1), avg_u_kbps=round(ul_kbps, 1),
                     avg_lat_ms=round(lat_ms, 1), tests=tests, devices=devices))

df = pd.DataFrame(rows)
df.to_parquet(os.path.join(OUT, "synthetic_mobile_tiles.parquet"), index=False)
print(f"tiles: {len(df)} -> synthetic_mobile_tiles.parquet")

# ---- 2) ADM1 polygons: a grid of fake governorates covering the bbox ----
import geopandas as gpd
from shapely.geometry import box

ncols, nrows = 4, 6
dx = (LON_MAX - LON_MIN) / ncols
dy = (LAT_MAX - LAT_MIN) / nrows
polys, names = [], []
for j in range(nrows):
    for i in range(ncols):
        x0 = LON_MIN + i * dx
        y0 = LAT_MIN + j * dy
        polys.append(box(x0, y0, x0 + dx, y0 + dy))
        names.append(f"Gov_{j*ncols+i:02d}")
adm1 = gpd.GeoDataFrame({"shapeName": names}, geometry=polys, crs="EPSG:4326")
adm1.to_file(os.path.join(OUT, "synthetic_adm1.geojson"), driver="GeoJSON")
print(f"adm1: {len(adm1)} polygons -> synthetic_adm1.geojson")

# ---- 3) WorldPop-like population raster ----
import rasterio
from rasterio.transform import from_bounds

W, H = 200, 300
pop = np.zeros((H, W), dtype="float32")
xs = np.linspace(LON_MIN, LON_MAX, W)
ys = np.linspace(LAT_MAX, LAT_MIN, H)
for cx, cy in [(10.18, 36.80), (10.76, 34.74), (10.10, 33.88)]:
    gx, gy = np.meshgrid(xs, ys)
    pop += 500 * np.exp(-(((gx - cx) ** 2 + (gy - cy) ** 2) / 0.05)).astype("float32")
pop += np.random.uniform(0, 5, size=pop.shape).astype("float32")
transform = from_bounds(LON_MIN, LAT_MIN, LON_MAX, LAT_MAX, W, H)
with rasterio.open(os.path.join(OUT, "synthetic_worldpop.tif"), "w", driver="GTiff",
                   height=H, width=W, count=1, dtype="float32",
                   crs="EPSG:4326", transform=transform, nodata=-99999.0) as dst:
    dst.write(pop, 1)
print("worldpop -> synthetic_worldpop.tif")

# ---- 4) OpenCellID-like towers ----
T = 800
tlon = np.concatenate([np.random.normal(10.18, 0.3, T // 2),
                       np.random.uniform(LON_MIN, LON_MAX, T - T // 2)])
tlat = np.concatenate([np.random.normal(36.8, 0.3, T // 2),
                       np.random.uniform(LAT_MIN, LAT_MAX, T - T // 2)])
radio = np.random.choice(["GSM", "UMTS", "LTE"], T, p=[0.3, 0.3, 0.4])
towers = pd.DataFrame({"radio": radio, "lon": tlon, "lat": tlat})
towers.to_csv(os.path.join(OUT, "synthetic_towers.csv"), index=False)
print(f"towers: {len(towers)} -> synthetic_towers.csv")
print("done.")
