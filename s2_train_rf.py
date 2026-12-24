"""
Stage 3: Random-Forest baseline trained on the 256x256 chips.

Key points:
  * SPATIAL train/test split (by chip row), not random pixels -> honest accuracy
  * compares against a leaky random split so you can see the difference
  * per-class F1 + confusion matrix
  * full-scene prediction -> prediction.tif (GeoTIFF, opens in QGIS)
"""
from pathlib import Path
import numpy as np
import xarray as xr
import geopandas as gpd
import rasterio
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt

CLASS_NAMES = {1: "water", 2: "trees", 3: "grassland", 4: "cropland", 5: "built-up"}
CLASS_COLORS = ["#4472c4", "#2e7d32", "#9ccc65", "#ffd54f", "#a1887f"]
BANDS = ["B02", "B03", "B04", "B08"]
RNG = 42

# ------------------------------------------------- 1. Load chips -> pixel rows
Xs, ys, chip_rows = [], [], []
for f in sorted(Path("data/chips").glob("chip_*.npz")):
    d = np.load(f)
    x, y = d["x"], d["y"]                       # x:(4,256,256) y:(256,256)
    ndvi = (x[3] - x[2]) / (x[3] + x[2] + 1e-6)  # feature engineering per chip
    feats = np.concatenate([x, ndvi[None]], axis=0)
    m = np.isfinite(feats).all(axis=0) & (y > 0)  # valid & labeled pixels only
    Xs.append(feats[:, m].T)                      # (n_px, 5)
    ys.append(y[m])
    chip_rows.append(np.full(m.sum(), int(d["y0"])))  # spatial block id = chip row

X = np.concatenate(Xs); y = np.concatenate(ys); rows = np.concatenate(chip_rows)

# --------------------------- 2. Spatial split (test = bottom row of chips)
test_row = rows.max()                             # chips in the last row
spatial_train, spatial_test = rows < test_row, rows == test_row
print(f"Spatial split: {spatial_train.sum():,} train / {spatial_test.sum():,} test pixels")

# leaky random split, for comparison only
idx = np.arange(len(X))
_, leaky_test = train_test_split(idx, test_size=0.25, random_state=RNG, stratify=y)

print(f"{len(X):,} labeled pixels, {X.shape[1]} features")

def train_rf(Xtr, ytr):
    rf = RandomForestClassifier(
        n_estimators=200, min_samples_leaf=10, max_depth=20,
        class_weight="balanced_subsample",  # handles class imbalance
        n_jobs=2, random_state=RNG)         # cap jobs: fit memory scales with n_jobs
    rf.fit(Xtr, ytr)
    return rf

rf_leaky = train_rf(X[~leaky_test], y[~leaky_test])
print("=== RANDOM pixel split (leaky, inflated) ===")
pred_l = rf_leaky.predict(X[leaky_test])
print(f"Overall accuracy: {accuracy_score(y[leaky_test], pred_l):.3f}")
del rf_leaky, pred_l   # free memory before fitting the real model

rf_spatial = train_rf(X[spatial_train], y[spatial_train])

# ------------------------------------------------------- 3. Evaluate both
print("\n=== SPATIAL split (honest estimate) ===")
pred = rf_spatial.predict(X[spatial_test])
print(f"Overall accuracy: {accuracy_score(y[spatial_test], pred):.3f}")
print(classification_report(y[spatial_test], pred, target_names=[CLASS_NAMES[c] for c in sorted(CLASS_NAMES)], digits=3))
cm = confusion_matrix(y[spatial_test], pred, labels=sorted(CLASS_NAMES))

# ------------------------------------- 4. Full-scene prediction -> GeoTIFF
composite = xr.open_dataarray("composite.tif").load()
if composite.rio.crs is None:
    composite = composite.rio.write_crs(32631)
ndvi = (composite.isel(band=3) - composite.isel(band=2)) / (
       composite.isel(band=3) + composite.isel(band=2) + 1e-6)
cube = xr.concat([composite, ndvi.expand_dims(band=["NDVI"])], dim="band").values  # (5,H,W)
H, W = cube.shape[1:]
valid = np.isfinite(cube).all(axis=0)
X_scene = np.moveaxis(cube, 0, -1)[valid]         # (n_valid_px, 5)
scene_pred = np.full((H, W), 0, dtype="uint8")
scene_pred[valid] = rf_spatial.predict(X_scene).astype("uint8")

with rasterio.open("prediction.tif", "w", driver="GTiff", height=H, width=W,
                   count=1, dtype="uint8", crs=composite.rio.crs,
                   transform=composite.rio.transform(), nodata=0) as dst:
    dst.write(scene_pred, 1)
    dst.set_band_description(1, "land cover class")
print("\nprediction.tif written")

# ------------------------------------------------------------ 5. Figure
fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))
rgb = composite.isel(band=[2, 1, 0]).transpose("y", "x", "band")
extent = [float(composite.x[0]), float(composite.x[-1]),
          float(composite.y[-1]), float(composite.y[0])]
axes[0].imshow((rgb / 3000).clip(0, 1).values, extent=extent)
axes[0].set_title("Sentinel-2 RGB")
cmap = plt.get_cmap("viridis", 6)
axes[1].imshow(scene_pred, cmap=cmap, vmin=0, vmax=5, extent=extent, interpolation="nearest")
axes[1].set_title(f"RF prediction (spatial OA={accuracy_score(y[spatial_test], pred):.2f})")
im = axes[2].imshow(cm, cmap="Blues")
axes[2].set_xticks(range(5), [CLASS_NAMES[c] for c in sorted(CLASS_NAMES)], rotation=45, ha="right")
axes[2].set_yticks(range(5), [CLASS_NAMES[c] for c in sorted(CLASS_NAMES)])
for (i, j), v in np.ndenumerate(cm):
    axes[2].text(j, i, f"{v/1e3:.0f}k", ha="center", va="center",
                 color="white" if v > cm.max()/2 else "black", fontsize=8)
axes[2].set_xlabel("Predicted"); axes[2].set_ylabel("True")
axes[2].set_title("Confusion matrix (spatial test, x1000 px)")
plt.tight_layout(); plt.savefig("rf_results.png", dpi=150)
print("Saved rf_results.png")
