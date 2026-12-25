"""
Stage 4: temporal features.

Builds spring/summer/autumn 2024 median composites of B02,B03,B04,B08 (+NDVI each),
giving 15 features instead of 5, then re-trains the RF with the SAME spatial split
and compares per-class F1 against the single-date baseline. Targets the weak
cropland / grassland classes, which are only separable across the growing season.
"""
from pathlib import Path
import numpy as np
import xarray as xr
import planetary_computer as pc
import pystac_client
import stackstac
import rasterio
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
import matplotlib.pyplot as plt

BBOX = [7.05, 50.70, 7.15, 50.75]
EPSG = 32631
BANDS = ["B02", "B03", "B04", "B08"]
SEASONS = {"spring": "2024-03-15/2024-05-31",
           "summer": "2024-06-01/2024-08-31",
           "autumn": "2024-09-01/2024-10-31"}
CLASS_NAMES = {1: "water", 2: "trees", 3: "grassland", 4: "cropland", 5: "built-up"}
RNG = 42

CATALOG = pystac_client.Client.open(
    "https://planetarycomputer.microsoft.com/api/stac/v1",
    modifier=pc.sign_inplace,
)

# ------------------------------------- 1. Seasonal median composites (cached)
if Path("temporal_cube.npz").exists():
    cube = np.load("temporal_cube.npz")["cube"]
    print("Loaded cached temporal_cube.npz:", cube.shape)
else:
    seasonal = {}
    for name, dates in SEASONS.items():
        cc = {"spring": 60, "summer": 20, "autumn": 40}[name]
        # metadata cc is scene-wide and pessimistic; the SCL mask cleans pixels
        items = list(CATALOG.search(
            collections=["sentinel-2-l2a"], bbox=BBOX, datetime=dates,
            query={"eo:cloud_cover": {"lt": cc}}).items())
        print(f"{name}: {len(items)} scenes")
        assert items, f"No scenes for {name} — widen dates or cloud filter."
        stack = stackstac.stack(items, assets=BANDS + ["SCL"], resolution=10,
                                bounds_latlon=BBOX, epsg=EPSG, rescale=False,
                                fill_value=np.nan)
        scl = stack.sel(band="SCL")
        comp = (stack.where(~scl.isin([3, 8, 9, 10]))
                     .sel(band=BANDS).median("time").compute())
        seasonal[name] = comp
    # stack: (season, band, y, x)
    cube = xr.concat(list(seasonal.values()), dim="season",
                     coords="minimal", compat="override").compute()
    cube = cube.assign_coords(season=list(seasonal)).transpose("season", "band", "y", "x")
    cube = cube.values.astype("float32")            # (3, 4, H, W)
    np.savez_compressed("temporal_cube.npz", cube=cube)
    print("Cached temporal_cube.npz:", cube.shape)

n_season, n_band, H, W = cube.shape

# ------------------------------------- 2. Feature cube: bands + NDVI per season
feats_list = []
for s in range(n_season):
    b = cube[s]                                       # (4, H, W)
    ndvi = (b[3] - b[2]) / (b[3] + b[2] + 1e-6)
    feats_list.append(np.concatenate([b, ndvi[None]]))
F = np.concatenate(feats_list)                        # (15, H, W)

# single-date baseline features = summer only (same as stage 3)
F_summer = feats_list[1]

# ------------------------------------- 3. Labels + spatial split (as stage 3)
import rioxarray  # noqa: F401
composite = xr.open_dataarray("composite.tif").load()
if composite.rio.crs is None:
    composite = composite.rio.write_crs(f"EPSG:{EPSG}")
labels = rasterio.open("labels.tif").read(1).astype("int16")
assert labels.shape == (H, W), "label/composite grid mismatch"

chip, stride = 256, 192
rows = np.full((H, W), -1, dtype="int16")
k, seen_y = 0, set()
for y0 in range(0, H, stride):
    y0 = min(y0, H - chip)      # snap to edge; dedup (two iterations can snap
    if y0 in seen_y:            # to the same row -> must NOT get a new id)
        continue
    seen_y.add(y0)
    rows[y0:y0 + chip] = k
    k += 1

valid = np.isfinite(F).all(axis=0) & (labels > 0)
# NOTE: a pixel valid in summer may be cloudy in autumn; require all seasons
valid_temporal = np.isfinite(F).all(axis=0) & (labels > 0)
train_m, test_m = (rows < rows.max()) & valid, (rows == rows.max()) & valid

def fit_eval(Xtr, ytr, Xte, yte, tag):
    rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=10,
                                max_depth=20, class_weight="balanced_subsample",
                                n_jobs=2, random_state=RNG)
    rf.fit(Xtr, ytr)
    pred = rf.predict(Xte)
    names = [CLASS_NAMES[c] for c in sorted(CLASS_NAMES)]
    f1 = f1_score(yte, pred, average=None, labels=sorted(CLASS_NAMES))
    print(f"\n=== {tag}: OA = {accuracy_score(yte, pred):.3f} ===")
    print(classification_report(yte, pred, target_names=names, digits=3))
    return rf, pred, f1

Xtr_s, ytr_s = F_summer[:, train_m].T, labels[train_m]
Xte_s, yte_s = F_summer[:, test_m].T, labels[test_m]
rf_s, pred_s, f1_s = fit_eval(Xtr_s, ytr_s, Xte_s, yte_s, "SINGLE-DATE (summer)")

Xtr_t, ytr_t = F[:, train_m].T, labels[train_m]
Xte_t, yte_t = F[:, test_m].T, labels[test_m]
rf_t, pred_t, f1_t = fit_eval(Xtr_t, ytr_t, Xte_t, yte_t, "TEMPORAL (3 seasons)")
print("\nPer-class F1 gain (temporal - single):")
for c, fa, fb in zip(sorted(CLASS_NAMES), f1_s, f1_t):
    print(f"  {CLASS_NAMES[c]:<10} {fa:.3f} -> {fb:.3f}  ({fb-fa:+.3f})")

# ------------------------------------- 4. Full-scene prediction (temporal RF)
valid_scene = np.isfinite(F).all(axis=0)
scene_pred = np.zeros((H, W), dtype="uint8")
scene_pred[valid_scene] = rf_t.predict(F[:, valid_scene].T).astype("uint8")
with rasterio.open("prediction_temporal.tif", "w", driver="GTiff", height=H,
                   width=W, count=1, dtype="uint8", crs=composite.rio.crs,
                   transform=composite.rio.transform(), nodata=0) as dst:
    dst.write(scene_pred, 1)

# ------------------------------------- 5. Comparison figure
valid_s = np.isfinite(F_summer).all(axis=0)          # summer-only valid pixels
scene_pred_s = np.zeros((H, W), dtype="uint8")
scene_pred_s[valid_s] = rf_s.predict(F_summer[:, valid_s].T).astype("uint8")

fig, axes = plt.subplots(1, 4, figsize=(21, 5))
extent = [float(composite.x[0]), float(composite.x[-1]),
          float(composite.y[-1]), float(composite.y[0])]
rgb = composite.isel(band=[2, 1, 0]).transpose("y", "x", "band")
axes[0].imshow((rgb / 3000).clip(0, 1).values, extent=extent)
axes[0].set_title("Sentinel-2 RGB (summer)")
cmap = plt.get_cmap("viridis", 6)
axes[1].imshow(scene_pred_s, cmap=cmap, vmin=0, vmax=5,
               extent=extent, interpolation="nearest")
axes[1].set_title(f"RF single-date (OA={accuracy_score(yte_s, pred_s):.2f})")
axes[2].imshow(scene_pred, cmap=cmap, vmin=0, vmax=5, extent=extent,
               interpolation="nearest")
axes[2].set_title(f"RF temporal (OA={accuracy_score(yte_t, pred_t):.2f})")
names = [CLASS_NAMES[c] for c in sorted(CLASS_NAMES)]
xpos = np.arange(len(names))
axes[3].bar(xpos - 0.2, f1_s, 0.4, label="single-date")
axes[3].bar(xpos + 0.2, f1_t, 0.4, label="temporal")
axes[3].set_xticks(xpos, names, rotation=30, ha="right")
axes[3].set_ylabel("F1 (spatial test)"); axes[3].legend(); axes[3].set_ylim(0, 1)
axes[3].set_title("Per-class F1: single-date vs temporal")
plt.tight_layout(); plt.savefig("temporal_results.png", dpi=150)
print("\nSaved prediction_temporal.tif + temporal_results.png")
