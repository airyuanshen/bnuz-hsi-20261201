"""step13_probe2.py — discriminate red rubber track vs red tile roof, and check
other candidate ROIs.  Prints spectral ratios and renders verification chips.
"""
import json
import os
import numpy as np
import rslib as R
import mosaic_io as M

PROBES = [
    ("roof_tile_a", 438, 2334, 8),
    ("roof_tile_b", 602, 748, 8),
    ("roof_tile_c", 674, 1811, 8),
    ("roof_tile_d", 1532, 2293, 8),
    ("roof_tile_e", 1624, 701, 8),
    ("track_a", 1676, 982, 5),
    ("track_b", 1862, 982, 5),
    ("track_c", 1601, 982, 5),
    ("art_turf_a", 1700, 975, 10),
    ("art_turf_b", 1760, 975, 10),
    ("blue_roof_a", 450, 855, 6),
    ("water_lake", 1660, 200, 20),
    ("forest_l", 1250, 1950, 15),
    ("lawn_guess", 1560, 1300, 10),
    ("asphalt_park", 961, 2104, 12),
    ("plaza_white", 299, 2432, 12),
]


def main():
    cube = M.cube()
    rows = []
    for name, r, c, half in PROBES:
        r0, r1 = max(0, r - half), min(M.H, r + half)
        c0, c1 = max(0, c - half), min(M.W, c + half)
        sub = np.asarray(cube[:, r0:r1, c0:c1], dtype=np.float32)
        spec = sub.mean((1, 2))
        rows.append(dict(name=name, r=r, c=c, half=half, spec=spec.tolist(),
                         std=float(np.asarray(sub).std()),
                         zero=float((np.asarray(sub) == 0).mean())))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ncol, s = 4, 110
    nrow = int(np.ceil(len(PROBES) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 2.1, nrow * 2.3), dpi=110)
    for ax in np.atleast_2d(axes).ravel():
        ax.axis("off")
    wl3 = [660, 550, 470]
    for i, p in enumerate(rows):
        ax = np.atleast_2d(axes)[i // ncol, i % ncol]
        r0 = int(np.clip(p["r"] - s // 2, 0, M.H - s)); c0 = int(np.clip(p["c"] - s // 2, 0, M.W - s))
        a = M.read(wl3, rows=(r0, r0 + s))[:, :, c0:c0 + s]
        img = np.stack(a).transpose(1, 2, 0)
        lo, hi = np.percentile(img, 2), np.percentile(img, 98)
        img = np.clip((img - lo) / (hi - lo + 1e-6), 0, 1)
        ax.imshow(img)
        h = p["half"]
        ax.add_patch(plt.Rectangle((s / 2 - h, s / 2 - h), 2 * h, 2 * h, fill=False, ec="lime", lw=1.0))
        ax.set_title(f"{p['name']}", fontsize=6.5); ax.axis("off")
    fig.tight_layout(pad=0.2)
    fig.savefig(os.path.join(R.QA, "probe2_chips.png"), dpi=110); plt.close(fig)

    def at(sp, w):
        return float(sp[np.argmin(np.abs(M.WL - w))])
    print(f"{'name':13s} {'brt':>5s} {'ndvi':>6s} {'redns':>5s} {'nir':>5s} {'dep680':>6s} "
          f"{'R535':>5s} {'R620':>5s} {'R660':>5s} {'R700':>5s} {'R750':>5s} {'slp47_66':>7s}")
    for p in rows:
        sp = np.array(p["spec"])
        nir, red = at(sp, 860), at(sp, 670)
        print(f"{p['name']:13s} {sp.mean():5.3f} {(nir-red)/(nir+red+1e-6):+6.3f} "
              f"{red/at(sp,550):5.2f} {nir:5.3f} {at(sp,780)-at(sp,680):+6.3f} "
              f"{at(sp,535):5.3f} {at(sp,620):5.3f} {at(sp,660):5.3f} {at(sp,700):5.3f} "
              f"{at(sp,750):5.3f} {(at(sp,660)-at(sp,470))/190*1000:7.2f}")
    json.dump(dict(probes=rows, wl=M.WL.tolist()), open(os.path.join(R.CACHE, "probes2.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
