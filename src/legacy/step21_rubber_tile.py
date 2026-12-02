"""step21_rubber_tile.py 鈥?the "textbook" demonstration: separate red rubber running
tracks from red tile roofs, which are the two most confusable red materials.

Method
  * candidate rectangles for both materials (verified with a montage)
  * per-pixel features: 245-band reflectance -> brightness, redness, red-edge depth,
    NIR plateau, spectral angle to each class prototype
  * classifier: nearest centroid / LDA / RF with leave-one-rectangle-out CV
  * separability: Jeffries-Matusita distance, per-band mean difference
"""
import json
import os
import numpy as np

import rslib as R
import mosaic_io as M

TRACK = [("tk_bot", 1880, 985, 8), ("tk_left", 1740, 880, 6),
         ("tk_right", 1740, 1100, 6), ("tk_300_a", 1322, 2598, 12), ("tk_300_b", 1300, 2600, 8)]
ROOF = [("rf_a", 1350, 420, 8), ("rf_b", 1385, 340, 8), ("rf_c", 1362, 378, 6), ("rf_d", 1373, 382, 8)]


def main():
    cube = M.cube()
    wl = M.WL
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    CH = 110
    cand = [("T",) + t for t in TRACK] + [("R",) + r for r in ROOF]
    ncol = 6
    nrow = int(np.ceil(len(cand) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 1.9, nrow * 2.1), dpi=105)
    for ax in np.atleast_2d(axes).ravel():
        ax.axis("off")
    wl3 = [660, 550, 470]
    for i, (kind, name, cy, cx, h) in enumerate(cand):
        ax = np.atleast_2d(axes)[i // ncol, i % ncol]
        r0 = int(np.clip(cy - CH // 2, 0, M.H - CH)); c0 = int(np.clip(cx - CH // 2, 0, M.W - CH))
        a = np.asarray(cube[:, r0:r0 + CH, c0:c0 + CH], dtype=np.float32)[[M.bidx(w) for w in wl3]]
        img = np.stack(a).transpose(1, 2, 0)
        lo, hi = np.percentile(img, 2), np.percentile(img, 98)
        img = np.clip((img - lo) / (hi - lo + 1e-6), 0, 1)
        ax.imshow(img)
        ax.add_patch(plt.Rectangle((CH / 2 - h, CH / 2 - h), 2 * h, 2 * h, fill=False, ec="lime", lw=1))
        ax.set_title(f"{kind}:{name} ({cy},{cx})", fontsize=6.5)
        ax.axis("off")
    fig.tight_layout(pad=0.15)
    fig.savefig(os.path.join(R.QA, "rubber_vs_tile.png"), dpi=105); plt.close(fig)

    # ---------- build per-pixel samples ---------------------------------
    def get(cy, cx, h, cls):
        sub = np.asarray(cube[:, cy - h:cy + h, cx - h:cx + h], dtype=np.float32)
        s = sub.reshape(M.B, -1).T
        ok = (s.mean(1) > 0.03) & (s.mean(1) < 0.8)
        return s[ok], np.full(ok.sum(), cls, np.int8)

    S, Y, G = [], [], []
    for gi, (kind, name, cy, cx, h) in enumerate(cand):
        s, y = get(cy, cx, h, 0 if kind == "T" else 1)
        S.append(s); Y.append(y); G.append(np.full(len(y), gi))
    S = np.concatenate(S); Y = np.concatenate(Y); G = np.concatenate(G)
    print("samples", S.shape, "track", int((Y == 0).sum()), "roof", int((Y == 1).sum()))

    def feat(S):
        def at(w):
            return S[:, np.argmin(np.abs(wl - w))]
        brt = S.mean(1)
        f = np.stack([
            brt, at(660) / (at(550) + 1e-6), at(860) / (at(660) + 1e-6),
            at(780) - at(680), at(535) / (at(550) + 1e-6), at(860),
            (at(860) - at(670)) / (at(860) + at(670) + 1e-6),
            at(470) / (at(660) + 1e-6), at(700) / (at(660) + 1e-6),
            at(900) / (at(750) + 1e-6), (at(660) - at(470)) / 190,
            S[:, (wl > 650) & (wl < 700)].mean(1) / (S[:, (wl > 720) & (wl < 780)].mean(1) + 1e-6),
        ], 1)
        return f
    Fx = feat(S)
    # ---------- separability -------------------------------------------
    from scipy.spatial.distance import cdist
    # project on the leading PCs of the pooled spectra so the covariances are
    # well conditioned (245 correlated bands give a singular 2-class covariance)
    Sall = S - S.mean(0)
    U, sv, Vt = np.linalg.svd(Sall[::5], full_matrices=False)
    V = Vt[:10].T
    P = S @ V
    mu0, mu1 = P[Y == 0].mean(0), P[Y == 1].mean(0)
    c0, c1 = np.cov(P[Y == 0].T) + np.eye(10) * 1e-6, np.cov(P[Y == 1].T) + np.eye(10) * 1e-6
    d = mu0 - mu1
    C = (c0 + c1) / 2
    B = float(0.125 * d @ np.linalg.inv(C) @ d) + \
        0.5 * float(np.log(np.linalg.det(C) / np.sqrt(np.linalg.det(c0) * np.linalg.det(c1))))
    jm = float(np.sqrt(max(0.0, 2 * (1 - np.exp(-B)))))
    print(f"Bhattacharyya distance = {B:.2f};  Jeffries-Matusita = {jm:.4f} (max sqrt2=1.414)")
    print(f"{'rect':10s} {'kind':5s} {'brt':>5s} {'redns':>5s} {'NIR/red':>7s} {'R535/R550':>9s} {'dep680':>6s}")
    for gi, (kind, name, cy, cx, h) in enumerate(cand):
        m = G == gi
        if m.sum() == 0:
            continue
        f = Fx[m].mean(0)
        print(f"{name:10s} {kind:5s} {f[0]:5.3f} {f[1]:5.2f} {f[2]:7.2f} {f[4]:9.2f} {f[3]:+6.3f}")

    # ---------- leave-one-rectangle-out classification -------------------
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.ensemble import RandomForestClassifier
    res = []
    for gi, (kind, name, cy, cx, h) in enumerate(cand):
        te = G == gi
        if te.sum() == 0 or (Y[~te] == Y[te][0]).all():
            continue
        for tag, mdl in [("lda", LinearDiscriminantAnalysis()),
                         ("rf", RandomForestClassifier(200, n_jobs=8, random_state=0))]:
            mdl.fit(Fx[~te], Y[~te])
            acc = float((mdl.predict(Fx[te]) == Y[te]).mean())
            res.append((name, kind, tag, round(acc, 3)))
    print("\nleave-one-rectangle-out accuracy")
    for r in res:
        print("  ", r)
    json.dump(dict(jm=jm, loo=res, n=int(len(Y))),
              open(os.path.join(R.CACHE, "rubber_tile.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

