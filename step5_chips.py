"""step5_chips.py — render interpretation chips (true colour + false colour) of
named campus objects, so classes can be assigned by visual survey.

Usage:  python step5_chips.py [outdir]
Regions are given in mosaic pixel coordinates (row, col) - see the printout of
the mosaic metadata; normalised inventory positions are converted here.
"""
import json
import os
import sys
import numpy as np
import rslib as R
import mosaic_io as M

# inventory frame (from the site briefing) -> mosaic row/col
INV = dict(lon0=113.527, lat0=22.348, dlon=0.013, dlat=0.014)


def inv2rc(fx, fy):
    lon = INV["lon0"] + fx * INV["dlon"]
    lat = INV["lat0"] + fy * INV["dlat"]
    return M.rowcol(lon, lat)


REGIONS = {
    "track400":      (0.32, 0.25, 260),   # 400 m track + artificial turf
    "dome":          (0.43, 0.30, 220),   # 风雨操场 dome
    "track300":      (0.78, 0.34, 220),   # small track
    "library":       (0.68, 0.54, 240),   # library / teaching
    "dorms":         (0.85, 0.30, 240),   # dormitories
    "lake_lize":     (0.30, 0.32, 300),   # Lize lake
    "lychee":        (0.53, 0.27, 280),   # lychee island orchard
    "roads_E":       (0.86, 0.20, 260),   # Jinfeng Rd
    "courts":        (0.80, 0.25, 200),   # basketball / tennis
    "forest_hill":   (0.72, 0.14, 260),   # wooded hill
}


def chip(r0, c0, size, stack_wl):
    r0 = int(round(r0 - size / 2)); c0 = int(round(c0 - size / 2))
    r0 = max(0, min(M.H - size, r0)); c0 = max(0, min(M.W - size, c0))
    a = M.read(stack_wl, rows=(r0, r0 + size))
    a = a[:, :, c0:c0 + size]
    return r0, c0, a


def stretch(x, lo=2, hi=98):
    v = x[np.isfinite(x)]
    if v.size == 0:
        return np.zeros_like(x)
    a, b = np.percentile(v, [lo, hi])
    return np.clip((x - a) / (b - a + 1e-9), 0, 1)


def main(outdir=None):
    outdir = outdir or os.path.join(R.QA, "chips")
    os.makedirs(outdir, exist_ok=True)
    wl = [660, 550, 470, 800]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    index = {}
    for name, (fx, fy, size) in REGIONS.items():
        r, c = inv2rc(fx, fy)
        if not (0 <= r < M.H and 0 <= c < M.W):
            print(f"{name}: outside mosaic ({r:.0f},{c:.0f})")
            continue
        r0, c0, a = chip(r, c, size, wl)
        tc = np.stack([stretch(a[0]), stretch(a[1]), stretch(a[2])])
        fc = np.stack([stretch(a[3]), stretch(a[0]), stretch(a[1])])
        fig, ax = plt.subplots(1, 2, figsize=(11, 5.6), dpi=110)
        ax[0].imshow(np.transpose(tc, (1, 2, 0))); ax[0].set_title(f"{name} true colour", fontsize=9)
        ax[1].imshow(np.transpose(fc, (1, 2, 0))); ax[1].set_title(f"{name} NIR-R-G", fontsize=9)
        for x in ax:
            x.axis("off")
        fig.tight_layout()
        p = os.path.join(outdir, f"{name}.png")
        fig.savefig(p, dpi=110); plt.close(fig)
        index[name] = dict(row=r0, col=c0, size=size)
        print(f"{name}: row {r0} col {c0} size {size} -> {p}")
    json.dump(index, open(os.path.join(outdir, "index.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
