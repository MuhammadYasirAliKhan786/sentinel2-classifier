# Sentinel-2 Land-Cover Classification Pipeline

End-to-end minimal pipeline: **acquisition → preprocessing → labeling → tiling → ML baseline → full-scene classification map**, built with the open geospatial Python stack.

Tested end-to-end on a ~10×6 km AOI over Bonn, Germany (spatial-split OA = 0.749, Random Forest baseline).

## Pipeline stages

| Script | Stage | Output |
|---|---|---|
| `s2_stackstac_example.py` | STAC search (Planetary Computer), cloud masking via SCL, median composite | `s2_composite.png`, `composite.tif` |
| `s2_tiling_labels.py` | Label polygons (ESA WorldCover stand-in) rasterized onto the composite grid; 256×256 chip extraction with 64 px overlap | `labels.tif`, `labels.geojson`, `data/chips/*.npz`, `chips.gpkg`, `tiling_preview.png` |
| `s2_train_rf.py` | Random-Forest baseline, honest **spatial** train/test split vs leaky random split, full-scene inference | `prediction.tif` (GeoTIFF for QGIS), `rf_results.png` |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # or conda
pip install -r requirements.txt
```

> Geospatial wheels (rasterio, shapely, etc.) are available on PyPI for Linux/macOS/Windows.
> On conda, `mamba install -c conda-forge <packages>` also works.

## Run

```bash
python s2_stackstac_example.py   # ~2 min  (downloads Sentinel-2 L2A, builds composite)
python s2_tiling_labels.py       # ~1 min  (labels + chips; caches composite.tif)
python s2_train_rf.py            # ~2 min  (trains RF, writes prediction.tif)
```

Each stage caches its outputs, so re-runs are fast. Results for the demo AOI:

```
RANDOM pixel split (leaky):   OA = 0.761
SPATIAL split (honest):       OA = 0.749
water F1=0.944 | trees 0.798 | built-up 0.735 | grassland 0.576 | cropland 0.312
```

## Adapting to your AOI

1. Pick a bounding box at [bboxfinder.com](http://bboxfinder.com) and set `BBOX = [W, S, E, N]` in each script.
2. Set `EPSG` to the matching UTM zone (e.g. 32631 = zone 31N).
3. Replace the WorldCover stand-in in `s2_tiling_labels.py` with your own label polygons
   (any GeoPackage/Shapefile readable by `geopandas.read_file`, with a `class_id` column).
4. For a full Sentinel-2 tile expect ~2,500 chips — enough to train a U-Net next.

## Roadmap

- [ ] Temporal features (spring/autumn composites) to separate cropland vs grassland
- [ ] U-Net semantic segmentation (PyTorch + `torchgeo`) vs the RF baseline
- [ ] Config-driven repo structure (YAML configs per AOI/date/classes)
- [ ] Majority-filter post-processing of prediction maps
