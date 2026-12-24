"""
Minimal working example: download + visualize a Sentinel-2 L2A cloud-free
composite with pystac-client + stackstac (Planetary Computer, no account needed).

    pip install stackstac pystac-client planetary-computer matplotlib
"""
import planetary_computer as pc
import pystac_client
import stackstac
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

# ---------------------------------------------------------------- 1. Search
catalog = pystac_client.Client.open(
    "https://planetarycomputer.microsoft.com/api/stac/v1",
    modifier=pc.sign_inplace,  # adds SAS tokens to asset URLs
)

# Small AOI (~10 x 6 km) around Bonn, Germany. Pass a bbox: [W, S, E, N]
bbox = [7.05, 50.70, 7.15, 50.75]

search = catalog.search(
    collections=["sentinel-2-l2a"],
    bbox=bbox,
    datetime="2024-06-01/2024-08-31",   # summer: more cloud-free scenes
    query={"eo:cloud_cover": {"lt": 20}},
)
items = list(search.items())
print(f"Found {len(items)} scenes")
assert items, "No scenes found — widen the date range or cloud filter."

# ------------------------------------------------------- 2. Stack to a cube
# stackstac loads ONLY these assets, lazily, as one xarray DataCube.
# 20 m bands are resampled to 10 m automatically.
stack = stackstac.stack(
    items,
    assets=["B02", "B03", "B04", "B08", "SCL"],
    resolution=10,          # metres
    bounds_latlon=bbox,
    epsg=32631,             # UTM zone for this AOI (pick zone for your AOI)
    rescale=False,          # keep raw reflectance integers (DN)
    fill_value=np.nan,      # missing pixels -> NaN, not 0
)
print("Cube shape:", dict(stack.sizes))   # (time, band, y, x)

# ------------------------------------------- 3. Mask clouds using SCL layer
scl = stack.sel(band="SCL")
cloud_free = stack.where(~scl.isin([3, 8, 9, 10]))  # 3=cloud shadow, 8/9/10=clouds

# ------------------------------------------------ 4. Median temporal composite
composite = cloud_free.median("time").compute()   # <- actual download happens here

# ------------------------------------------------------- 5. Visualize
rgb = composite.sel(band=["B04", "B03", "B02"]).transpose("y", "x", "band")
rgb = rgb / 3000.0                                # simple stretch, DN ~ 0-10000+
rgb = rgb.clip(0, 1)

ndvi = (composite.sel(band="B08") - composite.sel(band="B04")) / (
       composite.sel(band="B08") + composite.sel(band="B04"))

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
axes[0].imshow(rgb.values)
axes[0].set_title("Sentinel-2 L2A true color (median composite)")
im = axes[1].imshow(ndvi.values, cmap="RdYlGn", vmin=-0.2, vmax=0.9)
axes[1].set_title("NDVI")
fig.colorbar(im, ax=axes[1], shrink=0.7, label="NDVI")
for ax in axes:
    ax.set_axis_off()
plt.tight_layout()
plt.savefig("s2_composite.png", dpi=150)
print("Saved s2_composite.png")

# Optional: save as GeoTIFF for QGIS
# composite.sel(band=["B04","B03","B02"]).rio.to_raster("composite.tif")
