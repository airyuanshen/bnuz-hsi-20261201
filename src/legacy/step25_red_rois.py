"""step25_red_rois.py — mine more red-rubber-track and red-tile-roof ROIs inside
known neighbourhoods, verify them on one montage, and emit rois_red.json.

Track ring pixels: redness > 1.22, brightness 0.10-0.22, NIR 0.13-0.25 (rubber)
Roof tile pixels : redness > 1.10, brightness 0.26-0.45, NIR 0.30-0.55 (ceramic tile)
"""
import json
import os
import numpy as np
from scipy import ndimage as ndi

import rslib as R
import mosaic_io as M

BOX_TRACK = [(1560, 1920, 840, 1140), (1240, 1400, 2530, 2700)]
BOX_ROOF = [(1300, 1440, 300, 460), (1500, 1600, 2020, 2140), (600, 760, 660, 820)]


def main():
    meta = json.load(open(os.path.join(R.CACHE, "feats_meta.json")))
    F = np.memmap(os.path.join(R.CACHE, "feats.f32"), dtype=np.float32, mode="r",
                  shape=(len(meta["names"]), M.H, M.W))
    g = lambda n: np.asarray(F[meta["names"].index(n)])
    red, brt, nir = g("redness"), g("bright"), g("b860")
    mask = M.mask() > 0
    tr = mask & (red > 1.22) & (brt > 0.10) & (brt < 0.22) & (nir > 0.13) & (nir < 0.26)
    rf = mask & (red > 1.10) & (brt > 0.26) & (brt < 0.46) & (nir > 0.30) & (nir < 0.56)

    picks = []
    for kind, cond, boxes, want in (("track", tr, BOX_TRACK, 6), ("roof", rf, BOX_ROOF, 6)):
        for (r0, r1, c0, c1) in boxes:
            sub = np.zeros_like(cond)
            sub[r0:r1, c0:c1] = cond[r0:r1, c0:c1]
            cc, n = ndi.label(ndi.binary_opening(sub, np.ones((3, 3))))
            if n == 0:
                continue
            sizes = ndi.sum(sub, cc, range(1, n + 1))
            got = 0
            for j in np.argsort(sizes)[::-1]:
                if got >= want // len(boxes) + 1 or sizes[j] < 300:
                    break
                rr, cxx = np.nonzero(cc == (j + 1))
                cy, cx = int(np.median(rr)), int(np.median(cxx))
                if any(p["kind"] == kind and abs(p["cy"] - cy) < 40 and abs(p["cx"] - cx) < 40 for p in picks):
                    continue
                picks.append(dict(kind=kind, cy=cy, cx=cx, half=6, n=int(sizes[j])))
                got += 1
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cube = M.cube(); CH = 96
    fig, axes = plt.subplots(int(np.ceil(len(picks) / 6)), 6,
                             figsize=(6 * 1.7, 1.95 * int(np.ceil(len(picks) / 6))), dpi=105)
    for ax in np.atleast_2d(axes).ravel():
        ax.axis("off")
    for i, p in enumerate(picks):
        ax = np.atleast_2d(axes)[i // 6, i % 6]
        r0 = int(np.clip(p["cy"] - CH // 2, 0, M.H - CH)); c0 = int(np.clip(p["cx"] - CH // 2, 0, M.W - CH))
        a = np.asarray(cube[:, r0:r0 + CH, c0:c0 + CH], dtype=np.float32)[[M.bidx(w) for w in (660, 550, 470)]]
        img = np.stack(a).transpose(1, 2, 0)
        lo, hi = np.percentile(img, 2), np.percentile(img, 98)
        ax.imshow(np.clip((img - lo) / (hi - lo + 1e-6), 0, 1))
        ax.add_patch(plt.Rectangle((CH / 2 - p["half"], CH / 2 - p["half"]), 2 * p["half"], 2 * p["half"],
                                   fill=False, ec="lime", lw=1))
        ax.set_title(f"{i}:{p['kind']} ({p['cy']},{p['cx']})", fontsize=6); ax.axis("off")
    fig.tight_layout(pad=0.12)
    fig.savefig(os.path.join(R.QA, "red_rois.png"), dpi=105); plt.close(fig)
    json.dump(picks, open(os.path.join(R.CACHE, "rois_red.json"), "w"), indent=1)
    for i, p in enumerate(picks):
        print(i, p)


if __name__ == "__main__":
    main()
