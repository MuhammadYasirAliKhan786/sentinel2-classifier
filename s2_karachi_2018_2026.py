"""
Karachi AOI (66.51-66.56E, 25.46-25.53N): land-cover classification for 2018
and 2026 + change analysis.

- Training region = target bbox expanded ~0.05 deg each side (more training data)
- Features: spring/summer/autumn composites (4 bands + NDVI each -> 15 features)
- Labels: Microsoft io-lulc annual (10 m). 2018 -> 2018 map, 2026 -> 2024 map
  (latest available; treated as a proxy for present-day labels)
- One RF per year, trained on same-year features + labels
- Outputs: prediction GeoTIFFs, per-class areas (ha) for the target bbox,
  2018->2026 change matrix, comparison figure
"""
from pathlib import Path
import numpy as np
import xarray as xr
import planetary_computer as pc
import pystac_client
import stackstac
import rioxarray  # noqa: F401
import rasterio
from pyproj import Transformer
from s2_postprocess import majority_filter, mmu_filter   # stage 7 filters
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
import matplotlib.pyplot as plt

import argparse
import yaml

TARGET_BBOX = [66.513554, 25.456054, 66.555946, 25.528844]   # user's bbox
MARGIN = 0.05
EPSG = 32642                                    # UTM 42N (Karachi)
BANDS = ["B02", "B03", "B04", "B08"]
SEASONS = {"spring": ("-03-15", "-05-31"),
           "summer": ("-06-01", "-08-31"),
           "autumn": ("-09-01", "-10-31")}
CC = {"spring": 40, "summer": 20, "autumn": 40}  # Karachi is arid; conservative
CLASS_NAMES = {1: "water", 2: "trees", 3: "rangeland", 4: "crops",
               5: "built-up", 6: "bare"}
# io-lulc -> our ids (1 water, 2 trees, 4 flooded-veg->trees, 5 crops,
#                     7 built, 8 bare, 11 rangeland)
IO_MAP = {1: 1, 2: 2, 4: 2, 5: 4, 7: 5, 8: 6, 11: 3}
YEARS = {2018: 2018, 2026: 2018}   # SAME label vintage both years -> change
                                   # matrix reflects the ground, not label-product
                                   # redefinitions (io-lulc 2024 dropped 'trees'
                                   # here entirely, which broke cross-year comparability)
RNG, MAXTRAIN = 42, 600_000

# ------------------------------------------------------------- phase 7: config
# any constant above can be overridden by a YAML file: --config configs/karachi.yaml
_CONFIG_KEYS = {"target_bbox": "TARGET_BBOX", "margin": "MARGIN", "epsg": "EPSG",
                "years": "YEARS", "seasons": "SEASONS", "cloud_cover": "CC",
                "io_map": "IO_MAP", "max_train_pixels": "MAXTRAIN", "seed": "RNG"}
_ap = argparse.ArgumentParser()
_ap.add_argument("--config", default=None,
                 help="YAML file overriding the constants above")
_ap.add_argument("--labels", default=None,
                 help="Path to YOUR label polygons (GeoPackage/Shapefile/GeoJSON "
                      "with an integer `class_id` column). Overrides io-lulc "
                      "labels for BOTH years. Create in QGIS: see README.")
_args, _ = _ap.parse_known_args()
if _args.config:
    with open(_args.config) as _f:
        for _k, _v in yaml.safe_load(_f).items():
            if _k in _CONFIG_KEYS:
                globals()[_CONFIG_KEYS[_k]] = _v
    print(f"Loaded config {_args.config}")

TRAIN_BBOX = [TARGET_BBOX[0]-MARGIN, TARGET_BBOX[1]-MARGIN,
              TARGET_BBOX[2]+MARGIN, TARGET_BBOX[3]+MARGIN]
SEASONS = {k: tuple(v) for k, v in SEASONS.items()}   # YAML gives lists
YEARS = {int(k): int(v) for k, v in YEARS.items()}

CATALOG = pystac_client.Client.open(
    "https://planetarycomputer.microsoft.com/api/stac/v1",
    modifier=pc.sign_inplace)

def seasonal_cube(year):
    """(15, H, W) features: 4 bands + NDVI per season, median composites."""
    feats = []
    for name, (m0, m1) in SEASONS.items():
        dates = f"{year}{m0}/{year}{m1}"
        items = list(CATALOG.search(collections=["sentinel-2-l2a"], bbox=TRAIN_BBOX,
                                    datetime=dates,
                                    query={"eo:cloud_cover": {"lt": CC[name]}}).items())
        # cap memory: keep the 12 least cloudy scenes (SCL mask cleans pixels)
        items.sort(key=lambda it: it.properties["eo:cloud_cover"])
        items = items[:12]
        print(f"  {name} {year}: using {len(items)} scenes", flush=True)
        assert items, f"no scenes for {name} {year}"
        stack = stackstac.stack(items, assets=BANDS + ["SCL"], resolution=10,
                                bounds_latlon=TRAIN_BBOX, epsg=EPSG,
                                rescale=False, fill_value=np.float32("nan"),
                                dtype="float32")
        scl = stack.sel(band="SCL")
        comp = (stack.where(~scl.isin([3, 8, 9, 10]))
                     .sel(band=BANDS).median("time").compute())
        b = comp.values.astype("float32")       # (4, H, W)
        if year >= 2022:
            # S2 processing baseline >= 04.00 stores DN = reflect*10000 + 1000
            # (BOA_ADD_OFFSET = -1000). Subtract to harmonize with 2018 DNs.
            b = np.clip(b - 1000.0, 0, None)
        feats.append(np.concatenate([b, ((b[3]-b[2])/(b[3]+b[2]+1e-6))[None]]))
    return np.concatenate(feats)                # (15, H, W)

def lulc_labels(label_year):
    """Microsoft io-lulc annual, remapped to our class ids on the same grid."""
    items = list(CATALOG.search(collections=["io-lulc-annual-v02"],
                                bbox=TRAIN_BBOX, datetime=str(label_year)).items())
    assert items, f"no io-lulc item for {label_year}"
    key = "data" if "data" in items[0].assets else (
          "B01" if "B01" in items[0].assets else list(items[0].assets)[0])
    lulc = stackstac.stack(items, assets=[key], resolution=10,
                           bounds_latlon=TRAIN_BBOX, epsg=EPSG,
                           resampling=rasterio.enums.Resampling.nearest
                           ).isel(time=0, band=0).compute()
    out = np.zeros(lulc.shape, dtype="uint8")
    for native, cid in IO_MAP.items():
        out[lulc.values == native] = cid
    return out

def user_labels(path, H, W, transform):
    """Rasterize YOUR QGIS-digitized polygons onto the exact cube grid.
    The file needs an integer `class_id` column (1=water, 2=trees, ...).
    Polygons may be in any CRS - they are reprojected to EPSG:{EPSG}."""
    import geopandas as gpd
    from rasterio.features import rasterize as _rasterize
    gdf = gpd.read_file(path)
    assert "class_id" in gdf.columns, (
        f"{path} needs an integer 'class_id' column; found {list(gdf.columns)}")
    if gdf.crs is None or gdf.crs.to_epsg() != EPSG:
        gdf = gdf.to_crs(f"EPSG:{EPSG}")
    labels = _rasterize(
        ((geom, int(c)) for geom, c in zip(gdf.geometry, gdf.class_id)),
        out_shape=(H, W), transform=transform,
        fill=0, all_touched=False, dtype="uint8")
    u, c = np.unique(labels, return_counts=True)
    print(f"  user labels {path}: "
          + ", ".join(f"{CLASS_NAMES.get(k, k)}={v/100:.0f}ha" for k, v in zip(u, c)))  # px/100 = ha
    return labels

def build_year(year, label_year):
    tag = "user" if _args.labels else "io-lulc"
    f_cube = Path(f"karachi_cube_{year}.npz")
    f_lab = Path(f"karachi_labels_{year}_{tag}.tif")
    if f_cube.exists() and f_lab.exists():
        F = np.load(f_cube)["F"]
        labels = rasterio.open(f_lab).read(1)
        print(f"{year}: loaded cached cube {F.shape}, labels ({tag})")
        return F, labels
    print(f"{year}: building seasonal cube...")
    F = seasonal_cube(year)
    np.savez_compressed(f_cube, F=F)
    transform0 = get_transform()
    if _args.labels:
        labels = user_labels(_args.labels, F.shape[1], F.shape[2], transform0)
    else:
        labels = lulc_labels(label_year)
    with rasterio.open(f_lab, "w", driver="GTiff", height=labels.shape[0],
                       width=labels.shape[1], count=1, dtype="uint8",
                       crs=f"EPSG:{EPSG}", transform=transform0) as dst:
        dst.write(labels, 1)
    if not _args.labels and label_year != year:
        print(f"  NOTE: {year} labels proxied by io-lulc {label_year} (latest available)")
    return F, labels

# grid reference: build once from the 2018 cube metadata via stackstac coords
# (we need an affine; rebuild a tiny stack to grab transform)
def get_transform():
    # io-lulc is annual and gap-free -> always yields an item for the affine
    items = list(CATALOG.search(collections=["io-lulc-annual-v02"],
                                bbox=TRAIN_BBOX, datetime="2024").items())
    key = "data" if "data" in items[0].assets else list(items[0].assets)[0]
    st = stackstac.stack(items[:1], assets=[key], resolution=10,
                         bounds_latlon=TRAIN_BBOX, epsg=EPSG,
                         resampling=rasterio.enums.Resampling.nearest)
    return st.isel(time=0, band=0).rio.transform()

# ---------------------------------------------------------------- main
F18, lab18 = build_year(2018, YEARS[2018])
F26, lab26 = build_year(2026, YEARS[2026])   # same label vintage as 2018 ->
                                             # change matrix isolates real change
assert F18.shape == F26.shape and lab18.shape == F18.shape[1:]
H, W = F18.shape[1:]
n_classes = 7

# spatial split: bottom chip band (256 px) held out
chip_rows = np.full((H, W), -1, dtype="int16")
k, seen_y = 0, set()
for y0 in range(0, H, 192):
    y0 = min(y0, H - 256)
    if y0 in seen_y: continue
    seen_y.add(y0); chip_rows[y0:y0+256] = k; k += 1
test_band = chip_rows == chip_rows.max()

def train_year(F, labels, tag):
    valid = np.isfinite(F).all(axis=0) & (labels > 0)
    tr, te = valid & ~test_band, valid & test_band
    idx = np.where(tr.ravel())[0]
    rng = np.random.default_rng(RNG)
    if len(idx) > MAXTRAIN:
        idx = rng.choice(idx, MAXTRAIN, replace=False)
    Xtr = F.reshape(F.shape[0], -1)[:, idx].T
    ytr = labels.ravel()[idx]
    rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=10, max_depth=20,
                                class_weight="balanced_subsample", n_jobs=2,
                                random_state=RNG)
    rf.fit(Xtr, ytr)
    pred_te = rf.predict(F.reshape(F.shape[0], -1)[:, te.ravel()].T)
    print(f"{tag}: OA={accuracy_score(labels.ravel()[te.ravel()], pred_te):.3f} "
          f"(spatial holdout, n={te.sum():,})")
    # chunked full-scene prediction
    scene = np.zeros((H, W), dtype="uint8")
    v = np.isfinite(F).all(axis=0)
    flat = F.reshape(F.shape[0], -1)
    valid_flat = v.ravel()
    cols = np.where(valid_flat)[0]
    for c0 in range(0, len(cols), 500_000):
        cc_ = cols[c0:c0+500_000]
        scene.ravel()[cc_] = rf.predict(flat[:, cc_].T).astype("uint8")
    # ---- stage 7 chained post-processing: majority filter + MMU ----
    n_maj = (majority_filter(scene) != scene).mean() * 100
    scene = majority_filter(scene)
    n_mmu = (mmu_filter(scene) != scene).mean() * 100
    scene = mmu_filter(scene)
    print(f"  post-processing: majority changed {n_maj:.1f}%, "
          f"MMU dissolved {n_mmu:.1f}%")
    return rf, scene, valid & (labels > 0)

rf18, pred18, eval18 = train_year(F18, lab18, "2018 model")
rf26, pred26, eval26 = train_year(F26, lab26, "2026 model")

transform = get_transform()
for year, scene in [(2018, pred18), (2026, pred26)]:
    with rasterio.open(f"karachi_prediction_{year}.tif", "w", driver="GTiff",
                       height=H, width=W, count=1, dtype="uint8",
                       crs=f"EPSG:{EPSG}", transform=transform, nodata=0) as dst:
        dst.write(scene, 1)

# ---------------- target-bbox stats: convert lon/lat corners to pixel idx
tf = Transformer.from_crs(4326, EPSG, always_xy=True)
inv = ~transform
cols, rows_ = [], []
for lon, lat in [(TARGET_BBOX[0], TARGET_BBOX[1]), (TARGET_BBOX[2], TARGET_BBOX[3])]:
    x, y = tf.transform(lon, lat)
    c, r = inv * (x, y)
    cols.append(c); rows_.append(r)
c0, c1 = sorted(int(round(v)) for v in cols)
r0, r1 = sorted(int(round(v)) for v in rows_)
print(f"\nTarget bbox -> pixels rows {r0}:{r1}, cols {c0}:{c1} "
      f"({(r1-r0)*(c1-c0)*0.01:.0f} ha)")

PXHA = 0.01   # 100 m^2 = 0.01 ha per 10 m pixel
p18 = pred18[r0:r1, c0:c1]; p26 = pred26[r0:r1, c0:c1]
v18 = (p18 > 0); v26 = (p26 > 0)
area18 = {CLASS_NAMES[c]: (p18 == c).sum() * PXHA for c in range(1, 7)}
area26 = {CLASS_NAMES[c]: (p26 == c).sum() * PXHA for c in range(1, 7)}
print("\nClass areas in TARGET bbox (hectares)")
print(f"{'class':<10} {'2018':>8} {'2026':>8} {'delta':>8}")
for c in range(1, 7):
    n = CLASS_NAMES[c]
    print(f"{n:<10} {area18[n]:>8.0f} {area26[n]:>8.0f} {area26[n]-area18[n]:>+8.0f}")

# change matrix (ha), 2018 -> 2026, both valid
both = v18 & v26
trans = np.zeros((7, 7), dtype="int64")
for a in range(1, 7):
    for b in range(1, 7):
        trans[a, b] = ((p18 == a) & (p26 == b) & both).sum()
trans_ha = trans * PXHA
pairs = [(CLASS_NAMES[a], CLASS_NAMES[b], trans_ha[a, b])
         for a in range(1, 7) for b in range(1, 7) if a != b and trans_ha[a, b] > 0]
pairs.sort(key=lambda t: -t[2])
print("\nTop land-cover changes 2018 -> 2026 (ha):")
for a, b, h in pairs[:10]:
    print(f"  {a:<10} -> {b:<10} {h:>8.0f}")

# ---------------------------------------------------------------- figure
fig, axes = plt.subplots(1, 4, figsize=(22, 5.2))
cmap = plt.get_cmap("tab10", 7)
for ax, (yr, p) in zip(axes[:2], [(2018, p18), (2026, p26)]):
    ax.imshow(p, cmap=cmap, vmin=0, vmax=6, interpolation="nearest")
    ax.set_title(f"Karachi bbox {yr}")
    ax.set_axis_off()
x = np.arange(6)
axes[2].bar(x - 0.2, [area18[CLASS_NAMES[c]] for c in range(1, 7)], 0.4, label="2018")
axes[2].bar(x + 0.2, [area26[CLASS_NAMES[c]] for c in range(1, 7)], 0.4, label="2026")
axes[2].set_xticks(x, [CLASS_NAMES[c] for c in range(1, 6 + 1)], rotation=30, ha="right")
axes[2].set_ylabel("hectares"); axes[2].legend()
axes[2].set_title("Class area in target bbox")
names = list(CLASS_NAMES.values())
im = axes[3].imshow(trans_ha[1:, 1:], cmap="YlOrRd")
axes[3].set_xticks(range(6), names, rotation=45, ha="right")
axes[3].set_yticks(range(6), names)
for i in range(6):
    for j in range(6):
        if trans_ha[i+1, j+1] > 0:
            axes[3].text(j, i, f"{trans_ha[i+1, j+1]:.0f}", ha="center",
                         va="center", fontsize=7)
axes[3].set_xlabel("2026"); axes[3].set_ylabel("2018")
axes[3].set_title("Change matrix (ha)")
plt.tight_layout(); plt.savefig("karachi_change.png", dpi=150)
print("\nSaved karachi_prediction_2018.tif, karachi_prediction_2026.tif, karachi_change.png")
