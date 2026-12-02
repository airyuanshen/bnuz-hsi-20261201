"""step17_rois_final.py — FINAL ROI table (visually verified), plus a last
verification montage.  Class legend (10 classes):
 1 water 2 tree 3 grass(low veg, incl. shrub) 4 art_turf 5 asphalt 6 concrete
 7 building/roof 8 red_rubber_track 9 bare_soil 10 shadow
"""
import json
import os
import numpy as np

import rslib as R
import mosaic_io as M

NAMES = {1: "water", 2: "tree", 3: "grass", 4: "art_turf", 5: "asphalt",
         6: "concrete", 7: "building", 8: "red_track", 9: "bare_soil", 10: "shadow"}

ROIS = [
    # class, cy, cx, half, note
    (1, 1611, 270, 28, "west lake centre"),
    (1, 783, 2122, 24, "north lake"),
    (1, 1917, 2082, 24, "south-east lake"),
    (1, 1758, 2376, 18, "lake"),
    (1, 1038, 1946, 18, "lake"),
    (1, 934, 476, 18, "pond"),
    (1, 779, 2120, 14, "algae-rich shallow water"),
    (1, 1310, 1009, 14, "algae-rich shallow water"),
    (2, 857, 723, 24, "closed canopy forest"),
    (2, 1538, 2115, 18, "closed canopy"),
    (2, 619, 1134, 24, "forest"),
    (2, 2118, 2168, 24, "dense canopy"),
    (2, 1900, 1600, 18, "hillside grove"),
    (3, 893, 2410, 14, "lawn beside track"),
    (3, 981, 1645, 12, "lawn"),
    (3, 2009, 1124, 16, "parkland short vegetation"),
    (4, 1700, 975, 30, "pitch infield"),
    (4, 1760, 975, 18, "pitch infield b"),
    (5, 889, 2592, 10, "road surface"),
    (5, 1306, 1571, 10, "road junction"),
    (5, 964, 1027, 8, "dark carriageway"),
    (6, 614, 2479, 16, "pale plaza"),
    (6, 467, 1912, 10, "pavement"),
    (6, 613, 2486, 12, "plaza b"),
    (6, 442, 1882, 12, "pavement between sheds"),
    (7, 1510, 1437, 14, "metal dome"),
    (7, 770, 1412, 11, "white roofs"),
    (7, 936, 1036, 11, "dark roof w/ skylights"),
    (7, 521, 2730, 14, "white/grey roofs"),
    (8, 1322, 2598, 14, "300 m track straight"),
    (8, 1327, 2599, 12, "300 m track straight b"),
    (8, 1592, 990, 6, "400 m track top straight"),
    (8, 1875, 990, 6, "400 m track bottom straight"),
    (9, 710, 2637, 16, "sparse dry field"),
    (9, 330, 2000, 16, "construction site"),
    (9, 400, 2100, 16, "construction site b"),
]
# red-tile-roof candidates for the rubber-vs-tile experiment
TILE = [("tile_a", 1350, 420, 8), ("tile_b", 1385, 340, 8), ("tile_c", 602, 748, 8),
        ("tile_d", 1624, 701, 8), ("tile_e", 1530, 2295, 8)]


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cube = M.cube()
    wl = [660, 550, 470]
    items = [(f"#{i} c{r[0]}{NAMES[r[0]][:4]}", r[1], r[2], r[3]) for i, r in enumerate(ROIS)]
    items += [(f"T{n}", cy, cx, h) for n, cy, cx, h in TILE]
    CH = 120
    ncol = 8
    nrow = int(np.ceil(len(items) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 1.6, nrow * 1.8), dpi=105)
    for ax in np.atleast_2d(axes).ravel():
        ax.axis("off")
    for i, (t, cy, cx, h) in enumerate(items):
        ax = np.atleast_2d(axes)[i // ncol, i % ncol]
        r0 = int(np.clip(cy - CH // 2, 0, M.H - CH)); c0 = int(np.clip(cx - CH // 2, 0, M.W - CH))
        a = np.asarray(cube[:, r0:r0 + CH, c0:c0 + CH], dtype=np.float32)[[M.bidx(w) for w in wl]]
        img = np.stack(a).transpose(1, 2, 0)
        lo, hi = np.percentile(img, 2), np.percentile(img, 98)
        img = np.clip((img - lo) / (hi - lo + 1e-6), 0, 1)
        ax.imshow(img)
        ax.add_patch(plt.Rectangle((CH / 2 - h, CH / 2 - h), 2 * h, 2 * h, fill=False, ec="lime", lw=1.0))
        ax.set_title(t, fontsize=6.5)
        ax.axis("off")
    fig.tight_layout(pad=0.12)
    fig.savefig(os.path.join(R.QA, "rois_final.png"), dpi=105); plt.close(fig)

    json.dump([dict(cls=c, cy=cy, cx=cx, half=h, note=n) for c, cy, cx, h, n in ROIS],
              open(os.path.join(R.CACHE, "rois_final.json"), "w"), indent=1)
    json.dump([dict(name=n, cy=cy, cx=cx, half=h) for n, cy, cx, h in TILE],
              open(os.path.join(R.CACHE, "rois_tile.json"), "w"), indent=1)
    # quick spectral report per ROI so labels can be double-checked numerically
    def at(s, w):
        return float(s[np.argmin(np.abs(M.WL - w))])
    print(f"{'#':>3s} {'cls':<9s} {'note':28s} {'brt':>5s} {'ndvi':>6s} {'R550':>5s} {'R670':>5s} {'R860':>5s} {'dep680':>6s}")
    for i, (c, cy, cx, h, n) in enumerate(ROIS):
        s = np.nanmedian(np.asarray(cube[:, cy - h:cy + h, cx - h:cx + h], dtype=np.float32), axis=(1, 2))
        nir, red = at(s, 860), at(s, 670)
        print(f"{i:3d} {NAMES[c]:<9s} {n:28s} {s.mean():5.3f} {(nir-red)/(nir+red+1e-6):+6.3f} "
              f"{at(s,550):5.3f} {red:5.3f} {nir:5.3f} {at(s,780)-at(s,680):+6.3f}")
    for n, cy, cx, h in TILE:
        s = np.nanmedian(np.asarray(cube[:, cy - h:cy + h, cx - h:cx + h], dtype=np.float32), axis=(1, 2))
        nir, red = at(s, 860), at(s, 670)
        print(f"  {n:6s} tile_roof?           brt={s.mean():5.3f} ndvi={(nir-red)/(nir+red+1e-6):+6.3f} "
              f"R550={at(s,550):5.3f} R670={red:5.3f} R860={nir:5.3f} dep680={at(s,780)-at(s,680):+6.3f}")


if __name__ == "__main__":
    main()
