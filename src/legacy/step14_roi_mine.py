"""step14_roi_mine.py — mine candidate ROIs from the consensus pseudo-label map,
render an index-annotated montage for visual acceptance, save the table.

Response format for the analyst (me):  for each class list the accepted indices,
e.g. {"1": [0,1,3], "9": [0,2]} -> cache/roi_accept.json
"""
import json
import os
import numpy as np
from scipy import ndimage as ndi

import rslib as R
import mosaic_io as M

NAMES = {1: "water", 2: "tree", 3: "shrub", 4: "grass", 5: "art_turf", 6: "asphalt",
         7: "concrete", 8: "building", 9: "red_track", 10: "bare_soil", 11: "shadow"}
COL = {1: (30, 90, 200), 2: (20, 110, 40), 3: (110, 190, 80), 4: (170, 235, 120),
       5: (0, 190, 190), 6: (55, 55, 55), 7: (175, 175, 175), 8: (225, 60, 60),
       9: (250, 40, 160), 10: (170, 130, 70), 11: (25, 25, 25)}
CHIP = 128
PER = 6
MINPX = 2500


def mine():
    pl = np.load(os.path.join(R.CACHE, "plabel.npy"))
    conf = np.load(os.path.join(R.CACHE, "plabel_conf.npy"))
    out = {}
    for c in range(1, 12):
        m = (pl == c) & (conf > 100)
        cc, n = ndi.label(m)
        if n == 0:
            out[c] = []
            continue
        sizes = ndi.sum(m, cc, range(1, n + 1))
        idx = np.argsort(sizes)[::-1]
        picked = []
        for j in idx:
            if sizes[j] < MINPX or len(picked) >= PER:
                break
            comp = cc == (j + 1)
            er = ndi.binary_erosion(comp, np.ones((7, 7)))
            if er.sum() < 800:
                continue
            rr, cxx = np.nonzero(er)
            cy, cx = int(np.median(rr)), int(np.median(cxx))
            if any(abs(cy - p["cy"]) < 250 and abs(cx - p["cx"]) < 250 for p in picked):
                continue
            picked.append(dict(cy=cy, cx=cx, n=int(sizes[j]), er_n=int(er.sum())))
        out[c] = picked
    json.dump({str(k): v for k, v in out.items()},
              open(os.path.join(R.CACHE, "roi_cands.json"), "w"), indent=1)
    return out, pl


def montage(out, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cube = M.cube()
    wl = [660, 550, 470]
    ncol = max(PER, 1)
    fig, axes = plt.subplots(11, ncol, figsize=(ncol * 2.05, 11 * 2.25), dpi=105)
    for ax in np.atleast_2d(axes).ravel():
        ax.axis("off")
    for c in range(1, 12):
        for i in range(ncol):
            ax = np.atleast_2d(axes)[c - 1, i]
            if i >= len(out.get(c, [])):
                continue
            it = out[c][i]
            cy, cx = it["cy"], it["cx"]
            r0 = int(np.clip(cy - CHIP // 2, 0, M.H - CHIP)); c0 = int(np.clip(cx - CHIP // 2, 0, M.W - CHIP))
            a = np.asarray(cube[:, r0:r0 + CHIP, c0:c0 + CHIP], dtype=np.float32)[[M.bidx(w) for w in wl]]
            img = np.stack(a).transpose(1, 2, 0)
            lo, hi = np.percentile(img, 2), np.percentile(img, 98)
            img = np.clip((img - lo) / (hi - lo + 1e-6), 0, 1)
            ax.imshow(img)
            ax.set_title(f"{c}{NAMES[c][:4]}#{i} ({cy},{cx}) n={it['n']//1000}k", fontsize=6)
            ax.axis("off")
    fig.tight_layout(pad=0.12)
    fig.savefig(path, dpi=105)
    plt.close(fig)


if __name__ == "__main__":
    out, pl = mine()
    montage(out, os.path.join(R.QA, "roi_cands.png"))
    for c in range(1, 12):
        s = ", ".join(f"#{i}:({p['cy']},{p['cx']})n{p['n']//1000}k" for i, p in enumerate(out[c]))
        print(f"{c:2d} {NAMES[c]:10s} {s}")
