# Sentinel-2 Land-Cover Classification Pipeline

End-to-end remote-sensing pipeline with the open geospatial Python stack:
**acquisition → preprocessing → labeling → tiling → ML models → post-processing → change detection**.

Verified end-to-end on a Bonn (Germany) demo AOI and a Karachi (Pakistan) 2018-vs-2026 change analysis.

| Model (Bonn demo, honest spatial split) | OA | cropland | grassland |
|---|---|---|---|
| RF single-date (5 features) | 0.713 | F1 0.292 | F1 0.486 |
| RF temporal (15 features) | 0.757 | F1 0.471 | 0.558 |
| U-Net temporal (same inputs) | 0.826 | IoU 0.231 | 0.438 |

## Repository structure

```
├── configs/
│   └── karachi.yaml            # run parameters for the Karachi change analysis
├── s2_stackstac_example.py     # Stage 1: STAC search -> cloud mask -> median composite
├── s2_tiling_labels.py         # Stage 2: label rasterization + 256x256 chip extraction
├── s2_train_rf.py              # Stage 3: RF baseline (spatial split, prediction.tif)
├── s2_temporal_features.py     # Stage 4: seasonal composites -> RF retrain (comparison)
├── s2_train_unet.py            # Stage 5: PyTorch U-Net segmentation (needs torch)
├── s2_karachi_2018_2026.py     # Stage 6: 2018 vs 2026 change analysis (config-driven)
├── s2_postprocess.py           # Stage 7: majority filter + MMU cleanup
└── requirements.txt
```

> **Note:** all rasters, chips and figures are *generated outputs* and are
> git-ignored. They appear in the folder where you run the scripts.

## Requirements

- Python **3.10–3.12** (Linux / macOS / Windows)
- ~6 GB RAM for the demo AOI (the Karachi analysis is happiest with ≥8 GB)
- Internet access (Planetary Computer STAC API — no account needed)
- ~2 GB disk for cached outputs

---

## Setup

### Option A — with [uv](https://docs.astral.sh/uv/) (recommended, fast)

```bash
# 1. Clone
git clone https://github.com/MuhammadYasirAliKhan786/sentinel2-classifier.git
cd sentinel2-classifier

# 2. Install uv (skip if already installed)
#    Linux / macOS:
curl -LsSf https://astral.sh/uv/install.sh | sh
#    Windows (PowerShell):
#    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
#    or on any OS:  pip install uv

# 3. Create a virtual environment and install dependencies
uv venv                                   # creates .venv
# Linux/macOS:
source .venv/bin/activate
# Windows:
# .venv\Scripts\activate

uv pip install -r requirements.txt        # fast resolver, cached wheels

# 4. Run anything with either:
python s2_tiling_labels.py                # activated venv
uv run python s2_tiling_labels.py         # or without activating: uv run
```

### Option B — with pip

```bash
git clone https://github.com/MuhammadYasirAliKhan786/sentinel2-classifier.git
cd sentinel2-classifier

python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows:
# .venv\Scripts\activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Optional: U-Net dependencies (stage 5 only)

CPU-only PyTorch is enough for the demo (~200 MB):

```bash
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
# or: pip install torch --index-url https://download.pytorch.org/whl/cpu
```

---

## Run the pipeline

### Quickstart (Bonn demo, ~5 min total)

```bash
python s2_stackstac_example.py   # Stage 1: downloads S2, builds composite (~2 min)
python s2_tiling_labels.py       # Stage 2: labels + 256x256 chips (~1 min)
python s2_train_rf.py            # Stage 3: RF baseline + prediction.tif (~2 min)
python s2_temporal_features.py   # Stage 4: 3-season features, RF comparison
python s2_train_unet.py          # Stage 5: U-Net (needs torch, ~2 min on CPU)
python s2_postprocess.py         # Stage 7: cleans all prediction maps in-place(*_post.tif)
```

Every stage **caches its outputs**, so re-runs skip the download/training work.

### Karachi 2018 vs 2026 change analysis (config-driven)

```bash
python s2_karachi_2018_2026.py --config configs/karachi.yaml
# add your own labels (see below):
python s2_karachi_2018_2026.py --config configs/karachi.yaml --labels my_labels.gpkg
```

First run downloads ~30 Sentinel-2 scenes per year (10–20 min depending on
bandwidth); later runs load `karachi_cube_*.npz` from cache.

### What each run produces

| File | Produced by | What it is |
|---|---|---|
| `composite.tif` | Stage 1/2 | cloud-free median composite, 4 bands (GeoTIFF, opens in QGIS) |
| `labels.tif`, `labels.geojson` | Stage 2 | rasterized + polygon labels on the image grid |
| `data/chips/chip_*.npz` | Stage 2 | 256×256 training chips |
| `prediction.tif` / `prediction_temporal.tif` | Stage 3/4 | full-scene class maps |
| `prediction_unet.tif` | Stage 5 | U-Net class map |
| `*_post.tif` | Stage 7 | post-processed (majority + MMU) maps |
| `karachi_prediction_2018.tif`, `karachi_prediction_2026.tif` | Stage 6 | Karachi maps, pre-cleaned (filters chained) |
| `karachi_change.png`, `*_results.png` | various | figures: maps, confusion matrix, change matrix |
| `unet_weights.pt` | Stage 5 | trained U-Net weights |

---

## Using your own AOI

1. Get a bbox from [bboxfinder.com](http://bboxfinder.com) (format `[W, S, E, N]`).
2. Look up your UTM zone and set `epsg` (e.g. 32631 = zone 31N, 32642 = zone 42N).
3. Copy `configs/karachi.yaml`, edit `target_bbox`, `margin`, `epsg`, `years` — run:

```bash
python s2_karachi_2018_2026.py --config configs/my_area.yaml
```

No source-code changes needed. Seasonal windows and cloud filters are in the
same YAML.

---

## Creating your own label polygons (QGIS) and retraining

The demo stages use public label products (ESA WorldCover / Microsoft io-lulc)
as stand-ins. For real work, digitize your own polygons:

### 1. Open the imagery in QGIS

- Install [QGIS](https://qgis.org), then drag `composite.tif` (or a
  `karachi_prediction_*.tif`) onto the map canvas — the GeoTIFFs are
  georeferenced and land in the right place automatically.
- Add context: `Browser` panel → **XYZ Tiles** → Google Satellite /
  OpenStreetMap.

### 2. Create the label layer

1. `Layer → Create Layer → New GeoPackage Layer…`
2. Name: `my_labels.gpkg` — geometry type **Polygon** — CRS: your working UTM
   zone (bottom-right of the QGIS window, e.g. EPSG:32642)
3. Add fields: `class_id` (integer) and `class_name` (text) → OK

### 3. Digitize

1. Select the layer → toggle **editing** (pencil icon)
2. `Add Polygon Feature`, click around a homogeneous patch, right-click to
   close, fill in `class_id` using the pipeline's ids:
   `1=water, 2=trees, 3=rangeland, 4=crops, 5=built-up, 6=bare`
3. Repeat, then save edits and toggle editing off

**Quality rules that make or break training:**

- **Never straddle class boundaries** — keep polygons strictly inside
  homogeneous zones; mixed boundary pixels poison training
- **20–50 polygons per class**, spread spatially across the AOI (clusters bias the model)
- Inspect multiple renderings (NDVI / false color) — some boundaries are
  invisible in true color
- Cross-check against the high-res basemap (mangroves vs shadows, tidal flats
  vs water are the classic confusions)
- For change detection, digitize **one label file per year** — coastlines move

### 4. Retrain with your polygons

```bash
python s2_karachi_2018_2026.py --config configs/karachi.yaml --labels my_labels.gpkg
```

The flag:

- accepts GeoPackage, Shapefile or GeoJSON (anything `geopandas` reads)
- requires an integer `class_id` column (it will list your columns if missing)
- reprojects from any CRS automatically
- rasterizes onto the **exact** feature-cube grid and trains **both** year
  models on your labels
- prints a per-class area summary — sanity-check it (e.g. `trees=0 ha` means
  your polygons didn't register)
- caches labels separately per source (`*_user.tif` vs `*_io-lulc.tif`), so
  user-label and baseline runs never mix

### 5. Evaluate before trusting it

Compare the printed spatial-holdout OA against the public-label baseline
(0.930 / 0.933 for Karachi). Hand-digitized labels may score slightly *lower*
OA while being *more* accurate on the ground — you're no longer graded against
the label product's own quirks. What matters is the confusion pattern on the
classes you care about, visible in the printed report and `karachi_change.png`.

---

## Post-processing

Per-pixel classifiers leave salt-and-pepper noise. Stage 7 provides:

- **Majority filter** — dominant class in a 3×3 window (vectorized per-class
  box-sum + argmax: fast on millions of pixels)
- **Minimum Mapping Unit (MMU)** — connected regions smaller than 10 px
  (0.1 ha at 10 m) dissolved into the nearest larger region via distance
  transform

```bash
python s2_postprocess.py                       # cleans all known prediction maps -> *_post.tif
python s2_postprocess.py prediction.tif        # specific file(s)
```

The Karachi script (stage 6) already chains both filters internally, so its
GeoTIFFs ship pre-cleaned.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `Killed` during training | RAM limit: RF fits are regularized already; reduce `MAXTRAIN` in the YAML, or close other apps. The Karachi script caps scenes per season at 12. |
| `no scenes for spring ...` | Scene-level cloud metadata is pessimistic; raise the season's `cloud_cover` value in the YAML — the per-pixel SCL mask does the real cleaning. |
| 2022+ imagery looks "brighter" | Sentinel-2 processing baseline ≥ 04.00 stores DN with a +1000 offset. Stage 6 subtracts it automatically; harmonize if you write new code comparing years. |
| U-Net loss = `nan` | NaN pixels (clouds in one season) poison convolutions; the script imputes them with the band mean (`nan_to_num`). |
| Geometry errors when rasterizing labels | Your GPKG/shapefile CRS likely differs from the imagery; the `--labels` path reprojects automatically, but for custom scripts call `gdf.to_crs(epsg)`. |
| Files "missing" after cloning | Outputs are git-ignored by design — run the pipeline to generate them. |

## Run on Google Colab (Earth Engine, zero setup)

Prefer not to install anything? `notebooks/sentinel2_gee_colab.ipynb` runs the
entire pipeline on **Google Earth Engine** from a browser:

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MuhammadYasirAliKhan786/sentinel2-classifier/blob/main/notebooks/sentinel2_gee_colab.ipynb)

- Sentinel-2 + ESA WorldCover straight from the GEE catalog; RF trained
  **server-side** (`smileRandomForest`) - no data ever downloads
- Same 15 seasonal features, spatial holdout, majority + MMU post-processing,
  and a 2018-vs-2026 change matrix as the local pipeline
- **Your polygons** work too: upload to Google Drive (read with geopandas) or
  upload as an Earth Engine table asset, set `LABELS_MODE` - the notebook does
  the rest

Requires only a free [Earth Engine registration](https://code.earthengine.google.com/register)
and a CPU runtime. Exports land in your Drive as GeoTIFFs for QGIS.

## Roadmap

- [x] Temporal features (spring/autumn composites) — cropland F1 +0.18
- [x] U-Net vs RF baseline comparison
- [x] Majority filter + MMU post-processing, chained
- [x] Config-driven runs (YAML)
- [x] Own label polygons via `--labels`
- [ ] torchgeo pretrained encoders
- [ ] Full S2 tile training (≈2,500 chips)
- [ ] Majority-vote ensemble (RF + U-Net)
