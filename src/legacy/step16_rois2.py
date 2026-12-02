"""step16_rois2.py — second mining round for the under-sampled classes
(grass, shadow, bare_soil, concrete, asphalt, tree) with relaxed criteria."""
import json
import os
import numpy as np
from scipy import ndimage as ndi

import rslib as R
import mosaic_io as M

NAMES = {3: "shrub", 4: "grass", 6: "asphalt", 7: "concrete", 8: "building",
         9: "red_track", 10: "bare_soil", 11: "shadow"}
WANT = {4: 8, 11: 6, 10: 6, 7: 4, 6: 4}


def main():
    meta = json.load(open(os.path.join(R.CACHE, "feats_meta.json")))
    F = np.memmap(os.path.join(R.CACHE, "feats.f32"), dtype=np.float32, mode="r",
                  shape=(len(meta["names"]), M.H, M.W))
    g = lambda n: np.asarray(F[meta["names"].index(n)])
    ndvi, brt, tex = g("ndvi"), g("bright"), g("bright_std15")
    ntex = g("ndvi_std5")
    mask = M.mask() > 0
    conds = {
        4: mask & (ndvi > 0.55) & (brt > 0.20) & (ntex < 0.02) & (tex < 0.045),
        11: mask & (brt < 0.045),
        10: mask & (ndvi > 0.16) & (ndvi < 0.34) & (brt > 0.20) & (ntex < 0.025),
        7: mask & (brt > 0.24) & (brt < 0.33) & (ndvi < 0.06) & (tex < 0.05),
        6: mask & (brt > 0.075) & (brt < 0.13) & (ndvi < 0.20) & (tex < 0.04),
    }
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cube = M.cube()
    wl = [660, 550, 470]
    CH = 128
    rows = []
    for c, cond in conds.items():
        cc, n = ndi.label(ndi.binary_closing(cond, np.ones((5, 5))))
        if n == 0:
            continue
        sizes = ndi.sum(cond, cc, range(1, n + 1))
        got = 0
        for j in np.argsort(sizes)[::-1]:
            if got >= WANT[c] or sizes[j] < 2000:
                break
            rr, cxx = np.nonzero(cc == (j + 1))
            cy, cx = int(np.median(rr)), int(np.median(cxx))
            if any(a["cls"] == c and abs(a["cy"] - cy) < 350 and abs(a["cx"] - cx) < 350 for a in rows):
                continue
            rows.append(dict(cls=c, cy=cy, cx=cx, n=int(sizes[j])))
            got += 1
    ncol = 7
    nrow = int(np.ceil(len(rows) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 1.75, nrow * 1.95), dpi=105)
    for ax in np.atleast_2d(axes).ravel():
        ax.axis("off")
    for i, p in enumerate(rows):
        ax = np.atleast_2d(axes)[i // ncol, i % ncol]
        r0 = int(np.clip(p["cy"] - CH // 2, 0, M.H - CH)); c0 = int(np.clip(p["cx"] - CH // 2, 0, M.W - CH))
        a = np.asarray(cube[:, r0:r0 + CH, c0:c0 + CH], dtype=np.float32)[[M.bidx(w) for w in wl]]
        img = np.stack(a).transpose(1, 2, 0)
        lo, hi = np.percentile(img, 2), np.percentile(img, 98)
        img = np.clip((img - lo) / (hi - lo + 1e-6), 0, 1)
        ax.imshow(img)
        ax.add_patch(plt.Rectangle((CH / 2 - 16, CH / 2 - 16), 32, 32, fill=False, ec="lime", lw=1.0))
        ax.set_title(f"M{i} c{p['cls']}{NAMES[p['cls']][:4]} ({p['cy']},{p['cx']})", fontsize=6)
        ax.axis("off")
    fig.tight_layout(pad=0.12)
    fig.savefig(os.path.join(R.QA, "rois_verify2.png"), dpi=105); plt.close(fig)
    json.dump(rows, open(os.path.join(R.CACHE, "rois2_cand.json"), "w"), indent=1)
    for i, p in enumerate(rows):
        print(f"M{i:2d} cls{p['cls']:2d} ({p['cy']:4d},{p['cx']:4d}) n={p['n']}")


if __name__ == "__main__":
    main()
