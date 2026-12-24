"""
Stage 2 of the pipeline: label rasterization + chip tiling.

Steps:
  0. Build (or load cached) Sentinel-2 composite  -> composite.tif
  1. Fetch ESA WorldCover 2021 as a *stand-in* for your own label polygons,
     polygonize it -> labels.geojson   (skip this if you already have shapefiles)
  2. Rasterize label polygons onto the EXACT composite grid -> labels.tif
  3. Cut composite + labels into 256x256 chips (64 px overlap) -> data/chips/*.npz
"""
from pathlib import Path
import numpy as np
import xarray as xr
import planetary_computer as pc
import pystac_client
import stackstac
import rioxarray  # noqa: F401  (registers .rio accessor)
import geopandas as gpd
import rasterio
from rasterio import features
from rasterio.enums import Resampling
from shapely.geometry import shape
import matplotlib.pyplot as plt

BBOX = [7.05, 50.70, 7.15, 50.75]     # Bonn, Germany (same as stage 1)
EPSG = 32631
BANDS = ["B02", "B03", "B04", "B08"]  # ML input bands
CHIP = 256
OVERLAP = 64
STRIDE = CHIP - OVERLAP               # 192

CATALOG = pystac_client.Client.open(
    "https://planetarycomputer.microsoft.com/api/stac/v1",
    modifier=pc.sign_inplace,
)

# WorldCover (2021) classes -> our compact class ids
WC_MAP = {80: 1, 10: 2, 30: 3, 40: 4, 50: 5}
CLASS_NAMES = {0: "unlabeled", 1: "water", 2: "trees",
               3: "grassland", 4: "cropland", 5: "built-up"}

# ================================================== 0. Composite (cached)
if Path("composite.tif").exists():
    composite = xr.open_dataarray("composite.tif").load()
    print("Loaded cached composite.tif")
else:
    items = list(CATALOG.search(
        collections=["sentinel-2-l2a"], bbox=BBOX,
        datetime="2024-06-01/2024-08-31",
        query={"eo:cloud_cover": {"lt": 20}}).items())
    print(f"{len(items)} S2 scenes")
    stack = stackstac.stack(items, assets=BANDS + ["SCL"], resolution=10,
                            bounds_latlon=BBOX, epsg=EPSG, rescale=False,
                            fill_value=np.nan)
    scl = stack.sel(band="SCL")
    composite = (stack.where(~scl.isin([3, 8, 9, 10]))
                      .sel(band=BANDS).median("time").compute())
    composite.rio.to_raster("composite.tif", dtype="float32")
    print("Built and cached composite.tif")
print("Composite:", dict(composite.sizes), "CRS:", composite.rio.crs)

# ============================== 1. Get label polygons (WorldCover stand-in)
if Path("labels.geojson").exists():
    gdf = gpd.read_file("labels.geojson")
    print("Loaded cached labels.geojson")
else:
    wc_items = list(CATALOG.search(
        collections=["esa-worldcover"], bbox=BBOX, datetime="2021").items())
    wc_key = "map" if "map" in wc_items[0].assets else "B01"
    wc = stackstac.stack(wc_items, assets=[wc_key], resolution=10,
                         bounds_latlon=BBOX, epsg=EPSG,
                         resampling=Resampling.nearest  # categorical: never bilinear!
                         ).isel(time=0, band=0).compute()
    # Remap native WorldCover codes to compact ids, drop everything else
    wc_ids = np.full(wc.shape, 0, dtype="int16")
    for native, cid in WC_MAP.items():
        wc_ids[wc.values == native] = cid
    # Polygonize raster -> GeoDataFrame of label polygons
    geoms, ids = [], []
    for geom, val in features.shapes(wc_ids, transform=wc.attrs["transform"]):
        if val > 0:
            geoms.append(shape(geom))
            ids.append(int(val))
    gdf = gpd.GeoDataFrame({"class_id": ids}, geometry=geoms, crs=f"EPSG:{EPSG}")
    gdf["class_name"] = gdf["class_id"].map(CLASS_NAMES)
    gdf.to_file("labels.geojson", driver="GeoJSON")
    print(f"Polygonized into {len(gdf)} label polygons -> labels.geojson")

# ==================== 2. Rasterize polygons onto the EXACT composite grid
# THE alignment step: same out_shape + same transform as the composite.
if composite.rio.crs is None:
    composite = composite.rio.write_crs(f"EPSG:{EPSG}")
transform = composite.rio.transform()
labels = features.rasterize(
    ((geom, cid) for geom, cid in zip(gdf.geometry, gdf.class_id)),
    out_shape=(composite.sizes["y"], composite.sizes["x"]),
    transform=transform,
    fill=0, all_touched=False, dtype="uint8",
).astype("int16")

with rasterio.open(
    "labels.tif", "w", driver="GTiff", height=labels.shape[0],
    width=labels.shape[1], count=1, dtype="uint8", crs=f"EPSG:{EPSG}",
    transform=transform,
) as dst:
    dst.write(labels.astype("uint8"), 1)
print("labels.tif written. Class pixel counts:",
      {CLASS_NAMES[k]: int(v) for k, v in
       zip(*np.unique(labels, return_counts=True))})

# Sanity check: composite and label grids must be identical
assert labels.shape == composite.isel(band=0).shape, "grid mismatch!"

# ============================================ 3. Tile into 256x256 chips
out_dir = Path("data/chips"); out_dir.mkdir(parents=True, exist_ok=True)
seen, records, n_saved, n_skipped = set(), [], 0, 0
ny, nx = composite.sizes["y"], composite.sizes["x"]
for y0 in range(0, ny, STRIDE):
    for x0 in range(0, nx, STRIDE):
        # snap windows that would run off the edge back to the border
        y0, x0 = min(y0, ny - CHIP), min(x0, nx - CHIP)
        if (y0, x0) in seen:
            continue
        seen.add((y0, x0))
        y1, x1 = y0 + CHIP, x0 + CHIP
        x = composite.isel(band=[0, 1, 2, 3], y=slice(y0, y1), x=slice(x0, x1))
        y = labels[y0:y1, x0:x1]
        valid = np.isfinite(x.values).all(axis=0)
        if valid.mean() < 0.5 or (y > 0).mean() < 0.2:   # too cloudy / unlabeled
            n_skipped += 1
            continue
        np.savez_compressed(out_dir / f"chip_{n_saved:04d}.npz",
                            x=x.values.astype("float32"), y=y,
                            y0=y0, x0=x0)
        # footprint polygon: FORWARD affine maps (col,row) pixel -> map coords
        from shapely.geometry import box
        fwd = x.rio.transform()
        xa, ya = fwd * (0, 0)
        xb, yb = fwd * (CHIP, CHIP)
        records.append({"chip": n_saved,
                        "geometry": box(min(xa, xb), min(ya, yb),
                                        max(xa, xb), max(ya, yb))})
        n_saved += 1

chips_gdf = gpd.GeoDataFrame(records, crs=f"EPSG:{EPSG}")
chips_gdf.to_file("chips.gpkg", driver="GPKG")
print(f"Saved {n_saved} chips to data/chips/ ({n_skipped} skipped, footprints -> chips.gpkg)")

# ======================================================= 4. Preview figure
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
rgb = composite.isel(band=[BANDS.index("B04"), BANDS.index("B03"),
                         BANDS.index("B02")]).transpose("y", "x", "band")
extent = [float(composite.x[0]), float(composite.x[-1]),
          float(composite.y[-1]), float(composite.y[0])]  # map coords, not pixels
axes[0].imshow((rgb / 3000).clip(0, 1).values, extent=extent)
chips_gdf.boundary.plot(ax=axes[0], color="red", linewidth=0.8)
axes[0].set_title(f"Composite + {len(chips_gdf)} chip footprints (red)")
cmap = plt.get_cmap("tab10", 6)
im = axes[1].imshow(labels, cmap=cmap, vmin=0, vmax=5)
axes[1].set_title("Rasterized labels")
fig.colorbar(im, ax=axes[1], shrink=0.7, ticks=range(6),
             label=",".join(f"{k}:{v}" for k, v in CLASS_NAMES.items()))
for ax in axes:
    ax.set_axis_off()
plt.tight_layout()
plt.savefig("tiling_preview.png", dpi=150)
print("Saved tiling_preview.png")
