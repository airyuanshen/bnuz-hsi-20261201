"""step11_cluster_chips.py — one chip per k-means cluster, from the largest blob of
that cluster, with the cluster's own pixels outlined.  This is the visual survey
used to name clusters -> land-cover classes.
"""
import json
import os
import numpy as np
from scipy import ndimage as ndi

import rslib as R
import mosaic_io as M

st = json.load(open(os.path.join(R.CACHE, "cluster_stats.json")))
K = st["K"]
lab = np.load(os.path.join(R.CACHE, "clusters.npy"))
mask = M.mask() > 0
cubes = M.cube()
wl = [660, 550, 470]

size = 150
picks = {}
for k in range(K):
    m = lab == k
    cc, n = ndi.label(ndi.binary_opening(m, np.ones((3, 3))))
    if n == 0:
        picks[k] = None
        continue
    sizes = ndi.sum(m, cc, range(1, n + 1))
    o = int(np.argmax(sizes)) + 1
    rr, ccount = np.nonzero(cc == o)
    cy, cx = int(np.median(rr)), int(np.median(ccount))
    r0 = int(np.clip(cy - size // 2, 0, M.H - size)); c0 = int(np.clip(cx - size // 2, 0, M.W - size))
    picks[k] = (r0, c0, cy, cx, int(sizes[o - 1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ncol = 5
nrow = int(np.ceil(K / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 2.3, nrow * 2.45), dpi=110)
for ax in np.atleast_2d(axes).ravel():
    ax.axis("off")
for k in range(K):
    ax = np.atleast_2d(axes)[k // ncol, k % ncol]
    if picks[k] is None:
        continue
    r0, c0, cy, cx, npix = picks[k]
    a = np.asarray(cubes[:, r0:r0 + size, c0:c0 + size], dtype=np.float32)[[M.bidx(w) for w in wl]]
    img = np.stack(a).transpose(1, 2, 0)
    lo, hi = np.percentile(img, 2), np.percentile(img, 98)
    img = np.clip((img - lo) / (hi - lo + 1e-6), 0, 1)
    ov = lab[r0:r0 + size, c0:c0 + size] == k
    edge = ov & ~ndi.binary_erosion(ov, np.ones((3, 3)))
    img = img * 0.55 + 0.45 * img
    img[edge] = [1, 1, 0]
    ax.imshow(img)
    f = st["clusters"][str(k)]["feats"]
    ax.set_title(f"k{k} {st['clusters'][str(k)]['frac']*100:.1f}% ndvi{f['ndvi']:+.2f} "
                 f"brt{f['bright']:.2f} r{f['redness']:.2f} b{f['blueness']:.2f}\n"
                 f"({cy},{cx}) n={npix}", fontsize=5.2)
    ax.axis("off")
fig.tight_layout(pad=0.15)
fig.savefig(os.path.join(R.QA, "cluster_chips.png"), dpi=110)
plt.close(fig)
print("ok")
