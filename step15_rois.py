"""step15_rois.py — assemble the human-verified ROI table (part A: accepted from
the index-annotated montage) + mine extra candidates for the missing classes, then
render one verification montage and save the table.

ROI spec: dict(name, cls, cy, cx, half, source)  -> square window, class assigned
to every valid pixel inside (unless `mask_class` is given, then only pixels whose
consensus label matches).
"""
import json
import os
import numpy as np
from scipy import ndimage as ndi

import rslib as R
import mosaic_io as M

NAMES = {1: "water", 2: "tree", 3: "shrub", 4: "grass", 5: "art_turf", 6: "asphalt",
         7: "concrete", 8: "building", 9: "red_track", 10: "bare_soil", 11: "shadow"}

ACCEPTED = [
    # --- water: six lake interiors confirmed on the montage
    (1, 1611, 270, 28), (1, 783, 2122, 24), (1, 1917, 2082, 24),
    (1, 1758, 2376, 18), (1, 1038, 1946, 18), (1, 934, 476, 18),
    # --- tree: dense closed canopy
    (2, 857, 723, 24), (2, 1538, 2115, 18), (2, 619, 1134, 24),
    (2, 517, 1486, 18), (2, 2118, 2168, 24),
    # --- shrub / parkland with scattered woody plants
    (3, 2009, 1124, 20),
    # --- grass / lawn
    (4, 893, 2410, 14),
    # --- artificial turf: stadium infield (confirmed: mown/striped, no red edge)
    (5, 1700, 975, 30), (5, 1760, 975, 18),
    # --- asphalt: dark paved roads (mislabelled by the rules, confirmed visually)
    (6, 889, 2592, 10), (6, 637, 2721, 10), (6, 1306, 1571, 10),
    (6, 1071, 1233, 9), (6, 1020, 1204, 9),
    # --- concrete / paving / plaza / parking
    (7, 614, 2479, 22), (7, 467, 1912, 14), (7, 1204, 1600, 12),
    # --- building roofs: metal dome, white, dark, red tile
    (8, 1510, 1437, 18), (8, 770, 1412, 11), (8, 936, 1036, 11),
    (8, 1373, 382, 11), (8, 521, 2730, 14),
    # --- red rubber track (300 m track straight, confirmed)
    (9, 1322, 2598, 22),
    # --- bare soil / dry field
    (10, 710, 2637, 22),
]

EXTRA_MINE = {4: 6, 10: 5, 11: 5, 9: 3, 6: 3}


def mine_extra(lab):
    """largest blobs of the *rule* map for classes that had too few ROIs"""
    out = []
    for c, want in EXTRA_MINE.items():
        m = lab == c
        cc, n = ndi.label(ndi.binary_closing(m, np.ones((5, 5))))
        if n == 0:
            continue
        sizes = ndi.sum(m, cc, range(1, n + 1))
        got = 0
        for j in np.argsort(sizes)[::-1]:
            if got >= want or sizes[j] < 4000:
                break
            rr, cxx = np.nonzero(cc == (j + 1))
            cy, cx = int(np.median(rr)), int(np.median(cxx))
            if any(a[0] == c and abs(a[1] - cy) < 300 and abs(a[2] - cx) < 300 for a in out):
                continue
            out.append((c, cy, cx, 16, "mined"))
            got += 1
    return out


def main():
    lab = np.load(os.path.join(R.CACHE, "lab_rules.npy"))
    rois = [(c, cy, cx, h, "survey") for c, cy, cx, h in ACCEPTED] + mine_extra(lab)
    json.dump([dict(cls=c, cy=cy, cx=cx, half=h, src=s) for c, cy, cx, h, *s in
               [(r[0], r[1], r[2], r[3], r[4] if len(r) > 4 else "survey") for r in rois]],
              open(os.path.join(R.CACHE, "rois.json"), "w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    CH = 128
    ncol = 7
    nrow = int(np.ceil(len(rois) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 1.75, nrow * 1.95), dpi=105)
    for ax in np.atleast_2d(axes).ravel():
        ax.axis("off")
    wl = [660, 550, 470]
    for i, r in enumerate(rois):
        c, cy, cx, h = r[0], r[1], r[2], r[3]
        ax = np.atleast_2d(axes)[i // ncol, i % ncol]
        r0 = int(np.clip(cy - CH // 2, 0, M.H - CH)); c0 = int(np.clip(cx - CH // 2, 0, M.W - CH))
        a = M.read(wl, rows=(r0, r0 + CH))[:, :, c0:c0 + CH]
        img = np.stack(a).transpose(1, 2, 0)
        lo, hi = np.percentile(img, 2), np.percentile(img, 98)
        img = np.clip((img - lo) / (hi - lo + 1e-6), 0, 1)
        ax.imshow(img)
        ax.add_patch(plt.Rectangle((CH / 2 - h, CH / 2 - h), 2 * h, 2 * h, fill=False, ec="lime", lw=1.1))
        ax.set_title(f"#{i} c{c} {NAMES[c]} ({cy},{cx})", fontsize=6)
        ax.axis("off")
    fig.tight_layout(pad=0.12)
    fig.savefig(os.path.join(R.QA, "rois_verify.png"), dpi=105); plt.close(fig)
    for i, r in enumerate(rois):
        print(f"#{i:2d} cls{r[0]:2d} {NAMES[r[0]]:10s} ({r[1]:4d},{r[2]:4d}) h={r[3]:2d} {r[4] if len(r)>4 else 'survey'}")


if __name__ == "__main__":
    main()
