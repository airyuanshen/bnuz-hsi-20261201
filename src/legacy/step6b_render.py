"""step6b_render.py — (re)render cluster map figures from cache."""
import json
import os
import numpy as np
import rslib as R
import mosaic_io as M

lab = np.load(os.path.join(R.CACHE, "clusters.npy"))
st = json.load(open(os.path.join(R.CACHE, "cluster_stats.json")))
K = st["K"]
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
cmap = plt.get_cmap("tab20")
cols = np.array([cmap(i % 20)[:3] for i in range(K)] + [[0, 0, 0]], dtype=np.float32)
img = cols[np.clip(lab, -1, K - 1) + 1]
img[lab < 0] = 0
img = M.downscale(np.transpose(img, (2, 0, 1)), 3).transpose(1, 2, 0)
M.save_png(os.path.join(R.QA, "cluster_map.png"), img, f"k-means clusters k={K}")
spec = np.array([st["clusters"][str(k)]["spec"] for k in range(K)])
wl = np.array(st["spec_wl"])
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), dpi=110)
for k in range(K):
    ax[0].plot(wl, spec[k], lw=0.9, color=cmap(k % 20), label=str(k))
    ax[1].plot(wl, spec[k], lw=0.9, color=cmap(k % 20))
ax[0].legend(fontsize=5, ncol=2); ax[0].set_xlabel("nm"); ax[0].set_ylabel("mean refl")
ax[1].set_ylim(0, 0.4); ax[1].set_xlabel("nm")
fig.tight_layout(); fig.savefig(os.path.join(R.QA, "cluster_spectra.png"), dpi=110); plt.close(fig)
print("rendered", os.path.join(R.QA, "cluster_map.png"))
for k in range(K):
    v = st["clusters"][str(k)]
    f = v["feats"]
    print(f"k{k:02d} {v['frac']*100:5.1f}% ndvi={f['ndvi']:+.3f} ndre={f['ndre']:+.3f} "
          f"reip={f['reip']:.1f} brt={f['bright']:.3f} red={f['redness']:.2f} blu={f['blueness']:.2f} "
          f"wbi={f['wbi']:.2f} tex={f['nir_std5']:.3f}")
