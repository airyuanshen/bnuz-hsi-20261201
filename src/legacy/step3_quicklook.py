"""step3_quicklook.py — visual QC of the mosaic + first spectral indices."""
import os
import numpy as np
import rslib as R
import mosaic_io as M

f = 3   # downsample factor for display (~1.1 m)
band = [660, 550, 470, 800, 860, 670, 720, 750, 900]
arr = M.read(band, rows=None)            # (9, H, W) float32
print("read", arr.shape, np.nanpercentile(arr, [1, 50, 99], axis=(1, 2)).round(4))

mask = M.mask()[None].astype(np.float32)
arr = np.where(mask > 0, arr, np.nan)

R_, G_, B_, N_, N8, R6, R7, R75, N9 = arr
ndvi = (N8 - R6) / (N8 + R6 + 1e-6)
ndre = (N8 - R7) / (N8 + R7 + 1e-6)
ndwi = (G_ - N8) / (G_ + N8 + 1e-6)


def stretch_nan(x, lo=2, hi=98):
    a, b = np.nanpercentile(x, [lo, hi])
    return np.clip((x - a) / (b - a + 1e-9), 0, 1)


fc = np.stack([stretch_nan(N_), stretch_nan(R_), stretch_nan(G_)])
tc = np.stack([stretch_nan(R_), stretch_nan(G_), stretch_nan(B_)])
fc_d = M.downscale(fc, f); tc_d = M.downscale(tc, f)
M.save_png(os.path.join(R.QA, "mosaic_falsecolor.png"), fc_d, "mosaic false colour NIR-R-G (1.1 m)")
M.save_png(os.path.join(R.QA, "mosaic_truecolor.png"), tc_d, "mosaic true colour (1.1 m)")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 3, figsize=(16, 6), dpi=100)
for a, im, t, vmin, vmax in [(ax[0], ndvi, "NDVI (860/670)", -0.2, 1.0),
                             (ax[1], ndre, "NDRE (860/720)", -0.2, 1.0),
                             (ax[2], ndwi, "NDWI (550/860)", -1, 1)]:
    a.imshow(M.downscale(np.nan_to_num(im, nan=0), f), cmap="RdYlGn" if vmin < 0.5 else "RdBu",
             vmin=vmin, vmax=vmax, interpolation="nearest")
    a.set_title(t, fontsize=9); a.axis("off")
fig.tight_layout(); fig.savefig(os.path.join(R.QA, "mosaic_indices.png"), dpi=100); plt.close(fig)

srcv = M.src()
fig, ax = plt.subplots(figsize=(7, 6), dpi=100)
im = ax.imshow(M.downscale(srcv.astype(np.float32), 4), cmap="tab10", vmin=-1.5, vmax=5.5)
ax.set_title("source strip per pixel (blue=nodata)")
plt.colorbar(im, ax=ax, shrink=.7)
ax.axis("off"); fig.tight_layout(); fig.savefig(os.path.join(R.QA, "mosaic_src.png"), dpi=100); plt.close(fig)

v = M.mask() > 0
print("coverage", v.mean().round(4), "NDVI pct", np.nanpercentile(ndvi[v], [1, 5, 25, 50, 75, 95, 99]).round(3))
print("ndvi>0.5 frac", float((ndvi[v] > 0.5).mean()).__round__(3),
      "ndwi>0.3 frac", float((ndwi[v] > 0.3).mean()).__round__(3))
