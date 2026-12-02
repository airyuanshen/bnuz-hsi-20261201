"""step6_cluster.py — unsupervised segmentation (ISODATA / k-means family) and
cluster interpretation material.

Outputs
  cache/clusters.npy        (H, W) int16 cluster id, -1 = nodata
  cache/cluster_stats.json  per-cluster size + feature statistics + mean spectrum
  qa/cluster_map.png        coloured cluster map
  qa/cluster_spectra.png    mean spectrum per cluster
"""
import json
import os
import numpy as np
from sklearn.cluster import MiniBatchKMeans

import rslib as R
import mosaic_io as M

K = 25
FEAT_USE = ["pc01", "pc02", "pc03", "pc04", "pc05", "pc06", "pc08", "pc10",
            "ndvi", "ndre", "ndre730", "cire", "reip", "psri", "wbi", "ndwi",
            "bright", "redness", "blueness", "slope", "curve",
            "nir_std5", "ndvi_std5", "ndvi_mean15"]


def get_feats():
    meta = json.load(open(os.path.join(R.CACHE, "feats_meta.json")))
    names = meta["names"]
    pos = [names.index(n) for n in FEAT_USE]
    return np.memmap(os.path.join(R.CACHE, "feats.f32"), dtype=np.float32, mode="r",
                     shape=(len(names), M.H, M.W)), pos


def sample_pixels(n=400000, seed=0):
    mask = M.mask() > 0
    rr, cc = np.nonzero(mask)
    idx = np.random.default_rng(seed).choice(len(rr), n, replace=False)
    return rr[idx], cc[idx]


def main():
    F, pos = get_feats()
    rr, cc = sample_pixels()
    X = np.stack([F[p, rr, cc] for p in pos], 1)
    ok = np.isfinite(X).all(1)
    X = X[ok]; rr = rr[ok]; cc = cc[ok]
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xs = (X - mu) / sd
    km = MiniBatchKMeans(n_clusters=K, random_state=0, n_init=10, batch_size=8192,
                         max_iter=300, reassignment_ratio=0.02)
    km.fit(Xs)
    print("kmeans inertia", km.inertia_, flush=True)
    # ---- full-map assignment in row blocks -------------------------------
    lab = np.full((M.H, M.W), -1, dtype=np.int16)
    mask = M.mask() > 0
    for r0 in range(0, M.H, 64):
        r1 = min(M.H, r0 + 64)
        Xb = np.stack([np.asarray(F[p, r0:r1]) for p in pos], -1).reshape(-1, len(pos))
        lb = km.predict((Xb - mu) / sd).astype(np.int16).reshape(r1 - r0, M.W)
        lb[~mask[r0:r1]] = -1
        lab[r0:r1] = lb
    np.save(os.path.join(R.CACHE, "clusters.npy"), lab)

    # ---- statistics + mean spectra --------------------------------------
    cnt = np.bincount(lab[mask], minlength=K).astype(float)
    stats = {}
    for k in range(K):
        sel = (rr, cc)[0][km.labels_ == k]
        pass
    # feature means per cluster from the sample
    lab_s = lab[rr, cc]
    for k in range(K):
        m = lab_s == k
        if m.sum() == 0:
            continue
        stats[int(k)] = dict(n=int(cnt[k]), frac=round(cnt[k] / cnt.sum(), 4),
                             feats={n: round(float(X[m, i].mean()), 4) for i, n in enumerate(FEAT_USE)})
    # mean spectrum per cluster (chunked gather)
    pts = sample_pixels(250000, seed=7)
    labp = lab[pts]
    ok = labp >= 0
    pts = (pts[0][ok], pts[1][ok]); labp = labp[ok]
    order = np.lexsort((pts[1], pts[0]))
    rr_p, cc_p, lp = pts[0][order], pts[1][order], labp[order]
    spec_sum = np.zeros((K, M.B)); spec_n = np.zeros(K)
    cube = M.cube()
    starts = np.searchsorted(rr_p, np.arange(0, M.H + 1, 64))
    for i in range(len(starts) - 1):
        a, b = starts[i], starts[i + 1]
        if b <= a:
            continue
        r0, r1 = i * 64, i * 64 + 64
        sub = np.asarray(cube[:, r0:r1, :], dtype=np.float32)
        vals = sub[:, rr_p[a:b] - r0, cc_p[a:b]].T           # (n, B)
        np.add.at(spec_sum, lp[a:b], vals)
        np.add.at(spec_n, lp[a:b], 1)
    spec = spec_sum / np.maximum(spec_n, 1)[:, None]
    for k in range(K):
        if k in stats:
            stats[k]["spec"] = spec[k].round(4).tolist()
    json.dump(dict(K=K, feats=FEAT_USE, clusters=stats, spec_wl=M.WL.tolist()),
              open(os.path.join(R.CACHE, "cluster_stats.json"), "w"), indent=1)

    # ---- figures ---------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cmap = plt.get_cmap("tab20")
    cols = np.array([cmap(i % 20)[:3] for i in range(K)] + [[0, 0, 0]]) * 255
    cols[-1] = [0, 0, 0]
    img = cols[(lab + 1).astype(np.int16)]
    img[lab < 0] = 0
    M.save_png(os.path.join(R.QA, "cluster_map.png"),
               np.transpose(M.downscale(np.transpose(img, (2, 0, 1)).astype(np.float32), 3), (1, 2, 0)) / 255.0,
               f"k-means clusters k={K}")
    fig, ax = plt.subplots(1, 2, figsize=(13, 5), dpi=110)
    for k in range(K):
        if k not in stats:
            continue
        ax[0].plot(M.WL, spec[k], lw=0.9, color=cmap(k % 20), label=str(k))
        ax[1].plot(M.WL, spec[k], lw=0.9, color=cmap(k % 20))
    ax[0].legend(fontsize=5, ncol=2); ax[0].set_xlabel("nm"); ax[0].set_ylabel("mean refl")
    ax[1].set_ylim(0, 0.35); ax[1].set_xlabel("nm")
    fig.tight_layout(); fig.savefig(os.path.join(R.QA, "cluster_spectra.png"), dpi=110); plt.close(fig)
    print("clusters done", flush=True)
    for k, v in stats.items():
        f = v["feats"]
        print(f"k{k:02d} n={v['frac']*100:5.1f}% ndvi={f['ndvi']:+.3f} ndre={f['ndre']:+.3f} "
              f"reip={f['reip']:.1f} bright={f['bright']:.3f} redness={f['redness']:.2f} "
              f"blue={f['blueness']:.2f} wbi={f['wbi']:.2f} tex={f['nir_std5']:.3f} pc1={f['pc01']:+.2f}")


if __name__ == "__main__":
    main()
