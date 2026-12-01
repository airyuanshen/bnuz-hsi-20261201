"""step9_grid_overview.py — true-colour overview with mosaic-pixel axes, so ROI
locations can be read directly off the figure."""
import os
import numpy as np
import rslib as R
import mosaic_io as M

f = 3
a = M.read([660, 550, 470, 800])
img = np.stack([a[0], a[1], a[2]]).transpose(1, 2, 0)
lo, hi = np.percentile(img[M.mask() > 0], [2, 99])
img = np.clip((img - lo) / (hi - lo), 0, 1)
img[M.mask() == 0] = 0.15
img = img[::f, ::f]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(16, 13.2), dpi=100)
ax.imshow(img)
ax.set_xticks(np.arange(0, M.W // f, 200 / f))
ax.set_xticklabels([int(x * f) for x in np.arange(0, M.W // f, 200 / f)], fontsize=6, rotation=90)
ax.set_yticks(np.arange(0, M.H // f, 200 / f))
ax.set_yticklabels([int(y * f) for y in np.arange(0, M.H // f, 200 / f)], fontsize=6)
ax.grid(color="yellow", lw=0.3, alpha=0.5)
ax.set_xlabel("mosaic col (0.364 m/px)"); ax.set_ylabel("mosaic row")
fig.savefig(os.path.join(R.QA, "overview_grid.png"), dpi=100, bbox_inches="tight")
print("ok", img.shape, "1 display px =", f, "mosaic px")
