"""
Stage 7: post-processing — majority filter + minimum mapping unit (MMU).

Per-pixel classifiers leave salt-and-pepper noise; this stage cleans maps:

1. Majority filter: replaces each pixel with the dominant class in a
   (2r+1)x(2r+1) window. Implemented as per-class box-sum + argmax (vectorized,
   fast even for millions of pixels).
2. MMU cleanup: connected components smaller than `min_px` are dissolved into
   the nearest remaining class region (via EDT nearest-neighbor indices).

Usage:  python s2_postprocess.py                # processes all known outputs
        python s2_postprocess.py prediction.tif # specific file(s)
"""
import sys
from pathlib import Path
import numpy as np
import rasterio
from scipy import ndimage
import matplotlib.pyplot as plt

MAJORITY_R = 1        # 3x3 window
MIN_PX = 10           # MMU: 10 px = 0.1 ha at 10 m
CLASS_NAMES = {1: "water", 2: "trees", 3: "rangeland", 4: "crops",
               5: "built-up", 6: "bare"}

def majority_filter(pred, r=MAJORITY_R):
    """Dominant class in a (2r+1)^2 window, via per-class box sums + argmax."""
    classes = np.arange(0, pred.max() + 1)
    votes = np.stack([
        ndimage.uniform_filter((pred == c).astype(np.float32), size=2*r+1,
                               mode="nearest")
        for c in classes])
    return classes[np.argmax(votes, axis=0)].astype(pred.dtype)

def mmu_filter(pred, min_px=MIN_PX):
    """Dissolve connected regions smaller than min_px into the nearest
    larger region's class."""
    out = pred.copy()
    # accumulate pixels that belong to a too-small component of their own class
    removed = np.zeros(pred.shape, dtype=bool)
    for c in np.unique(pred):
        if c == 0:
            continue
        comp, n = ndimage.label(pred == c)
        if n == 0:
            continue
        sizes = np.bincount(comp.ravel())
        small_ids = np.where(sizes < min_px)[0]
        small_ids = small_ids[small_ids > 0]
        # NOTE: only pixels IN a small component count; comp==0 (background
        # of this class mask) must NOT be treated as kept-or-removed here
        removed |= np.isin(comp, small_ids)
    keep = ~removed
    if keep.all():
        return out
    # nearest kept pixel for every removed pixel (EDT with indices)
    _, (iy, ix) = ndimage.distance_transform_edt(~keep, return_indices=True)
    out[~keep] = pred[iy[~keep], ix[~keep]]
    return out

def postprocess(path_in, path_out=None):
    path_out = path_out or Path(path_in).with_name(
        Path(path_in).stem + "_post.tif")
    with rasterio.open(path_in) as src:
        pred = src.read(1)
        profile = src.profile
    n0 = pred.max()
    raw_changed = pred.copy()
    pred_maj = majority_filter(pred)
    pred_out = mmu_filter(pred_maj)
    changed_maj = (pred_maj != pred).mean() * 100
    changed_mmu = (pred_out != pred_maj).mean() * 100
    with rasterio.open(path_out, "w", **profile) as dst:
        dst.write(pred_out, 1)
    print(f"{path_in}: majority changed {changed_maj:.1f}% of pixels, "
          f"MMU dissolved {changed_mmu:.1f}% -> {path_out}")
    return pred, pred_maj, pred_out

if __name__ == "__main__":
    files = sys.argv[1:] or ["karachi_prediction_2018.tif",
                             "karachi_prediction_2026.tif",
                             "prediction_temporal.tif", "prediction_unet.tif"]
    files = [f for f in files if Path(f).exists()]
    for f in files:
        postprocess(f)

    # zoomed before/after detail on the last processed file (visual check)
    pred, maj, out = postprocess.__wrapped__ if False else (None, None, None)
    with rasterio.open(files[-1]) as src:
        pred = src.read(1)
    post = Path(files[-1]).with_name(Path(files[-1]).stem + "_post.tif")
    with rasterio.open(post) as src:
        out = src.read(1)
    maj = majority_filter(pred)
    H, W = pred.shape
    r0, c0 = H // 2, W // 2
    s = 300
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    cmap = plt.get_cmap("tab10", 7)
    for ax, (img, title) in zip(axes, [
            (pred[r0:r0+s, c0:c0+s], "before (raw RF)"),
            (maj[r0:r0+s, c0:c0+s], f"majority {2*MAJORITY_R+1}x{2*MAJORITY_R+1}"),
            (out[r0:r0+s, c0:c0+s], f"+ MMU {MIN_PX} px")]):
        ax.imshow(img, cmap=cmap, vmin=0, vmax=6, interpolation="nearest")
        ax.set_title(title); ax.set_axis_off()
    plt.tight_layout()
    plt.savefig("postprocess_detail.png", dpi=150)
    print("Saved postprocess_detail.png")
