"""step10_probes.py — sample named candidate ROIs (mosaic pixel coords), print
their mean spectra diagnostics, and render a verification montage.

The probe list IS the human survey: each entry is a small window that is visually
confirmed from the montage, then used as a class prototype / training seed.
"""
import json
import os
import numpy as np
import rslib as R
import mosaic_io as M

# name, row, col, half-size (px)   [0.364 m/px]
PROBES = [
    ("art_turf",     1700,  990, 14),
    ("art_turf_b",   1780,  950, 14),
    ("track_red",    1590,  985,  6),
    ("track_red_b",  1862,  985,  6),
    ("dome_lit",     1560, 1500, 12),
    ("dome_dark",    1470, 1425, 12),
    ("water_w",      1660,  170, 25),
    ("water_se",     1755, 1930, 25),
    ("forest_dense", 1300, 1900, 20),
    ("forest_north",  250, 1300, 20),
    ("forest_lychee",1500, 1560, 15),
    ("lawn_a",       1160,  930, 10),
    ("lawn_b",       1850, 1290, 10),
    ("lawn_c",        980, 1265, 10),
    ("asphalt_a",    1050, 1085,  6),
    ("asphalt_b",     700, 2560,  8),
    ("asphalt_c",    1000, 1620,  6),
    ("concrete_a",    600, 2450, 12),
    ("concrete_b",    500, 2300,  8),
    ("roof_redtile",  620,  800, 10),
    ("roof_blue",     450,  850,  8),
    ("roof_white",    830, 1210,  8),
    ("roof_dark",     420, 2300, 20),
    ("soil_a",       1900,  250, 15),
    ("soil_b",       1120,  300, 12),
    ("courts",       1590, 2636, 12),
]


def main():
    cube = M.cube()
    rows = []
    for name, r, c, half in PROBES:
        r0, r1 = max(0, r - half), min(M.H, r + half)
        c0, c1 = max(0, c - half), min(M.W, c + half)
        spec = np.asarray(cube[:, r0:r1, c0:c1], dtype=np.float32).mean((1, 2))
        flat = np.asarray(cube[:, r0:r1, c0:c1], dtype=np.float32).reshape(M.B, -1)
        rows.append(dict(name=name, r=r, c=c, half=half, spec=spec.tolist(),
                         std=float(spec.std()), n=int(flat.shape[1])))
    json.dump(dict(probes=rows, wl=M.WL.tolist()),
              open(os.path.join(R.CACHE, "probes.json"), "w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # ---- montage of chips
    ncol = 7
    nrow = int(np.ceil(len(PROBES) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 1.5, nrow * 1.7), dpi=110)
    for ax in np.atleast_2d(axes).ravel():
        ax.axis("off")
    wl = [660, 550, 470]
    mask = M.mask()
    for i, p in enumerate(rows):
        ax = np.atleast_2d(axes)[i // ncol, i % ncol]
        s = 31
        r0 = max(0, min(M.H - s, p["r"] - s // 2)); c0 = max(0, min(M.W - s, p["c"] - s // 2))
        a = M.read(wl, rows=(r0, r0 + s))[:, :, c0:c0 + s]
        img = np.stack(a).transpose(1, 2, 0)
        lo, hi = np.percentile(img, 1), np.percentile(img, 99)
        img = np.clip((img - lo) / (hi - lo + 1e-6), 0, 1)
        ax.imshow(img)
        h = p["half"]
        ax.add_patch(plt.Rectangle((s / 2 - h, s / 2 - h), 2 * h, 2 * h, fill=False, ec="yellow", lw=0.8))
        ax.set_title(f"{p['name']} ({p['r']},{p['c']})", fontsize=6)
        ax.axis("off")
    fig.tight_layout(pad=0.2)
    fig.savefig(os.path.join(R.QA, "probe_chips.png"), dpi=110); plt.close(fig)

    # ---- spectra + diagnostics
    fig, ax = plt.subplots(1, 2, figsize=(14, 5), dpi=110)
    def at(sp, w):
        return sp[np.argmin(np.abs(M.WL - w))]
    print(f"{'name':14s} {'ndvi':>6s} {'bright':>6s} {'red':>5s} {'blue':>5s} {'nir':>5s} "
          f"{'nirp':>5s} {'vis':>5s} {'dep680':>6s} {'redamp':>6s}")
    for p in rows:
        sp = np.array(p["spec"])
        R860, R670 = at(sp, 860), at(sp, 670)
        ndvi = (R860 - R670) / (R860 + R670 + 1e-6)
        brt = sp.mean(); nirp = sp[(M.WL >= 780) & (M.WL <= 900)].mean()
        red = R670 / max(at(sp, 550), 1e-6); blue = at(sp, 470) / max(R860, 1e-6)
        dep680 = 1 - at(sp, 680) / max(at(sp, 780), 1e-6)
        redamp = at(sp, 780) - at(sp, 680)
        print(f"{p['name']:14s} {ndvi:+6.3f} {brt:6.3f} {red:5.2f} {blue:5.2f} {at(sp,860):5.3f} "
              f"{nirp:5.3f} {nirp/max(brt,1e-3):5.2f} {dep680:+6.3f} {redamp:+6.3f}")
        ax[0].plot(M.WL, sp, lw=0.9, label=p["name"])
        ax[1].plot(M.WL, sp, lw=0.9)
    ax[0].legend(fontsize=5, ncol=2); ax[1].set_ylim(0, 0.45)
    for a_ in ax:
        a_.set_xlabel("nm"); a_.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(R.QA, "probe_spectra.png"), dpi=110); plt.close(fig)
    print("rows ok, invalid:", int((mask == 0).sum()))


if __name__ == "__main__":
    main()
