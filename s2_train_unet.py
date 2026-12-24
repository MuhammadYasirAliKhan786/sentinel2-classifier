"""
Stage 5: U-Net semantic segmentation (PyTorch, CPU) vs the RF baseline.

* plain-PyTorch U-Net (~60 lines) so every part is visible; for production use
  torchgeo (pretrained encoders, better samplers/augmentations)
* inputs: 15-channel temporal cube from stage 4; labels + spatial split as before
* train chips = top 2 chip rows, test chips = bottom row (same as RF -> fair)
* loss: weighted cross-entropy (ignore_index=0 for unlabeled)
* metric: per-class IoU + overall accuracy on the held-out spatial test chips
* full-scene inference with overlapping sliding window + softmax averaging
"""
import numpy as np
import xarray as xr
import rioxarray  # noqa: F401
import rasterio
import torch
import torch.nn as nn
import torch.nn.functional as Fn
import matplotlib.pyplot as plt

RNG = 42
torch.manual_seed(RNG); np.random.seed(RNG)
CLASS_NAMES = {1: "water", 2: "trees", 3: "grassland", 4: "cropland", 5: "built-up"}
CHIP, STRIDE, EPOCHS = 256, 192, 25

# ------------------------------------------------------------- 1. Data
F = None
cube = np.load("temporal_cube.npz")["cube"]           # (3, 4, H, W)
H, W = cube.shape[2:]
feats = []
for s in range(cube.shape[0]):
    b = cube[s]
    feats.append(np.concatenate([b, ((b[3]-b[2])/(b[3]+b[2]+1e-6))[None]]))
F = np.concatenate(feats).astype("float32")           # (15, H, W)

# per-band standardization (fit on train rows only -> no test leakage)
labels = rasterio.open("labels.tif").read(1).astype("int64")
chip_rows = np.full((H, W), -1, dtype="int16")
k, seen_y = 0, set()
for y0 in range(0, H, STRIDE):
    y0 = min(y0, H - CHIP)      # snap to edge; dedup snapped duplicates
    if y0 in seen_y:
        continue
    seen_y.add(y0)
    chip_rows[y0:y0+CHIP] = k
    k += 1
train_px = (chip_rows < chip_rows.max()) & (labels > 0)
mean = F[:, train_px].mean(axis=1)[:, None, None]   # (15, 1, 1)
std = F[:, train_px].std(axis=1)[:, None, None] + 1e-6
F = (F - mean) / std
F = np.nan_to_num(F, nan=0.0)   # pixels cloudy in some season -> band mean (0)
                                # RF could just drop NaN pixels; a dense CNN can't

def chips(min_row, max_row):
    """return (x, y) chip tensors for unique chip rows min_row..max_row"""
    out = []
    k, seen_y = 0, set()
    for y0 in range(0, H, STRIDE):
        y0 = min(y0, H - CHIP)
        if y0 in seen_y:
            continue
        seen_y.add(y0)
        if min_row <= k <= max_row:
            for x0 in range(0, W, STRIDE):
                x0 = min(x0, W - CHIP)
                out.append((F[:, y0:y0+CHIP, x0:x0+CHIP], labels[y0:y0+CHIP, x0:x0+CHIP]))
        k += 1
    return out

max_row = chip_rows.max()
train_chips, test_chips = chips(0, max_row - 1), chips(max_row, max_row)
print(f"{len(train_chips)} train / {len(test_chips)} test chips")

# class weights from train pixels (inverse frequency); entry 0 unused (ignore_index)
counts = np.bincount(labels[train_px], minlength=6)
weights = torch.tensor(counts.sum() / (6 * np.maximum(counts, 1)),
                       dtype=torch.float32)

# ------------------------------------------------------------- 2. U-Net
def double_conv(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

class UNet(nn.Module):
    def __init__(self, cin=15, n_cls=6, base=32):
        super().__init__()
        self.d1 = double_conv(cin, base)
        self.d2 = double_conv(base, base * 2)
        self.d3 = double_conv(base * 2, base * 4)
        self.pool = nn.MaxPool2d(2)
        self.u2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.c2 = double_conv(base * 4, base * 2)
        self.u1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.c1 = double_conv(base * 2, base)
        self.out = nn.Conv2d(base, n_cls, 1)

    def forward(self, x):
        x1 = self.d1(x)                     # 256
        x2 = self.d3(self.pool(self.d2(self.pool(x1))))   # 64
        y2 = self.c2(torch.cat([self.u2(x2), self.d2(self.pool(x1))], dim=1))
        y1 = self.c1(torch.cat([self.u1(y2), x1], dim=1))
        return self.out(y1)

model = UNet()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss(weight=weights, ignore_index=0)
print(f"U-Net parameters: {sum(p.numel() for p in model.parameters()):,}")

# ------------------------------------------------------------- 3. Train
Xtr = torch.tensor(np.stack([c[0] for c in train_chips]))
Ytr = torch.tensor(np.stack([c[1] for c in train_chips]))
for epoch in range(EPOCHS):
    model.train()
    perm = torch.randperm(len(Xtr))
    tot = 0.0
    for i in perm:
        opt.zero_grad()
        loss = loss_fn(model(Xtr[i:i+1]), Ytr[i:i+1])
        loss.backward(); opt.step()
        tot += loss.item()
    if (epoch + 1) % 5 == 0 or epoch == 0:
        print(f"epoch {epoch+1:2d}/{EPOCHS}  loss {tot/len(Xtr):.4f}")

# ------------------------------------------------------------- 4. Evaluate
model.eval()
inter = np.zeros(6); union = np.zeros(6); correct = tot_px = 0
with torch.no_grad():
    for x, y in test_chips:
        p = model(torch.tensor(x[None])).argmax(1)[0].numpy()
        m = y > 0
        correct += (p[m] == y[m]).sum(); tot_px += m.sum()
        for c in range(1, 6):
            inter[c] += ((p == c) & (y == c)).sum()
            union[c] += ((p == c) | (y == c)).sum()
iou = inter / np.maximum(union, 1)
oa = correct / tot_px
print("\n=== U-NET (spatial test chips) ===")
print(f"Overall accuracy: {oa:.3f}")
for c in range(1, 6):
    print(f"  {CLASS_NAMES[c]:<10} IoU {iou[c]:.3f}")

# ------------------------------------------------- 5. Full-scene inference
valid = np.isfinite(F).all(axis=0)
scene_pred = np.zeros((H, W), dtype="uint8")
prob_sum = np.zeros((6, H, W), dtype="float32")
with torch.no_grad():
    for y0 in range(0, H, STRIDE):
        for x0 in range(0, W, STRIDE):
            y0, x0 = min(y0, H-CHIP), min(x0, W-CHIP)
            logits = model(torch.tensor(F[None, :, y0:y0+CHIP, x0:x0+CHIP]))
            prob_sum[:, y0:y0+CHIP, x0:x0+CHIP] += Fn.softmax(logits, dim=1)[0].numpy()
scene_pred[valid] = prob_sum[:, valid].argmax(0).astype("uint8")
with rasterio.open("prediction_unet.tif", "w", driver="GTiff", height=H, width=W,
                   count=1, dtype="uint8", crs=32631,
                   transform=xr.open_dataarray("composite.tif").rio.transform(),
                   nodata=0) as dst:
    dst.write(scene_pred, 1)

# ------------------------------------------------------------- 6. Figure
composite = xr.open_dataarray("composite.tif").load()
if composite.rio.crs is None:
    composite = composite.rio.write_crs(32631)
fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
extent = [float(composite.x[0]), float(composite.x[-1]),
          float(composite.y[-1]), float(composite.y[0])]
rgb = composite.isel(band=[2, 1, 0]).transpose("y", "x", "band")
axes[0].imshow((rgb / 3000).clip(0, 1).values, extent=extent)
axes[0].set_title("Sentinel-2 RGB (summer)")
cmap = plt.get_cmap("viridis", 6)
axes[1].imshow(scene_pred, cmap=cmap, vmin=0, vmax=5, extent=extent,
               interpolation="nearest")
axes[1].set_title(f"U-Net prediction (spatial OA={oa:.2f})")
axes[2].bar(range(1, 6), iou[1:], color="#4c72b0")
axes[2].set_xticks(range(1, 6), [CLASS_NAMES[c] for c in range(1, 6)],
                   rotation=30, ha="right")
axes[2].set_ylabel("IoU"); axes[2].set_ylim(0, 1)
axes[2].set_title("U-Net per-class IoU (spatial test)")
plt.tight_layout(); plt.savefig("unet_results.png", dpi=150)
torch.save({"state_dict": model.state_dict(),
            "mean": mean, "std": std}, "unet_weights.pt")
print("\nSaved prediction_unet.tif, unet_results.png, unet_weights.pt")
