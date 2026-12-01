"""step8_rules.py — physics-guided weak labelling (rules) + ROI candidate mining.

Produces
  cache/lab_rules.npy    int8 class map from decision rules (0 = nodata)
  cache/conf_rules.npy   uint8 confidence (0-100) of the rule assignment
  cache/rois_cand.json   candidate ROI blobs per class (for visual confirmation)
  qa/rules_map.png       class map
  qa/rules_rois.png      montage of candidate ROI chips (for visual check)

Class codes
 1 water    2 tree   3 shrub  4 grass   5 artificial turf   6 asphalt
 7 concrete 8 building/roof    9 red rubber track         10 bare soil   11 shadow
"""
import json
import os
import numpy as np
from scipy import ndimage as ndi

import rslib as R
import mosaic_io as M

NAMES = {0: "nodata", 1: "water", 2: "tree", 3: "shrub", 4: "grass", 5: "art_turf",
         6: "asphalt", 7: "concrete", 8: "building", 9: "red_track", 10: "bare_soil",
         11: "shadow"}
COL = {1: (30, 90, 200), 2: (20, 110, 40), 3: (110, 190, 80), 4: (170, 235, 120),
       5: (0, 190, 190), 6: (55, 55, 55), 7: (175, 175, 175), 8: (225, 60, 60),
       9: (250, 40, 160), 10: (170, 130, 70), 11: (25, 25, 25)}


def load_feats():
    meta = json.load(open(os.path.join(R.CACHE, "feats_meta.json")))
    F = np.memmap(os.path.join(R.CACHE, "feats.f32"), dtype=np.float32, mode="r",
                  shape=(len(meta["names"]), M.H, M.W))
    d = {n: np.asarray(F[i]) for i, n in enumerate(meta["names"])}
    d["wbi"] = np.clip(d["wbi"], 0, 3)
    return d


def rules(d):
    """vectorised rule cascade -> (lab, conf)"""
    H, W = M.H, M.W
    mask = M.mask() > 0
    ndvi, ndre, reip = d["ndvi"], d["ndre"], d["reip"]
    bright, redness, blueness = d["bright"], d["redness"], d["blueness"]
    nir, green, blue, red = d["b860"], d["b550"], d["b470"], d["b660"]
    tex, ntex = d["nir_std5"], d["ndvi_std5"]
    tex15 = d["bright_std15"]
    psri, curve = d["psri"], d["curve"]

    lab = np.zeros((H, W), np.int8)
    conf = np.zeros((H, W), np.uint8)

    shadow = (bright < 0.055) & mask
    water = (nir < 0.055) & (ndvi < 0.10) & (bright < 0.16) & mask & ~shadow
    veg = (ndvi > 0.30) & mask & ~shadow & ~water
    artif = (veg | ((green > 0.13) & (ndvi > 0.12))) & (nir < 0.30) & (green > 0.13) & mask & ~shadow & ~water
    strong_veg = veg & ~artif

    lab[shadow] = 11; conf[shadow] = 90
    lab[water] = 1; conf[water] = 85

    # --- vegetation sub-types -------------------------------------------
    tree = strong_veg & (ntex > 0.030) & (reip > 714)
    grass = strong_veg & (ntex <= 0.030) & (bright > 0.145)
    shrub = strong_veg & ~tree & ~grass
    lab[shrub] = 3; conf[shrub] = 60
    lab[grass] = 4; conf[grass] = 65
    lab[tree] = 2; conf[tree] = 70
    lab[artif] = 5; conf[artif] = 55            # artificial turf / very green flat surface

    nonveg = mask & ~shadow & ~water & ~strong_veg & ~artif
    rtrack = nonveg & (redness > 1.35) & (bright > 0.10) & (bright < 0.42)
    lab[rtrack] = 9; conf[rtrack] = 75
    rest = nonveg & ~rtrack
    roof = rest & (bright > 0.34)
    lab[roof] = 8; conf[roof] = 60
    rest2 = rest & ~roof
    asphalt = rest2 & (bright < 0.145) & (ndvi < 0.22)
    lab[asphalt] = 6; conf[asphalt] = 65
    rest3 = rest2 & ~asphalt
    soil = rest3 & (ndvi > 0.13) & (ndvi < 0.34) & (redness < 1.30) & (psri < 0.15)
    lab[soil] = 10; conf[soil] = 55
    conc = rest3 & ~soil
    lab[conc] = 7; conf[conc] = 50
    conf[~mask] = 0
    return lab, conf


def roi_candidates(lab, per_class=6, min_px=1500):
    """largest homogeneous blobs per class -> candidate ROIs"""
    out = {}
    for c in range(1, 12):
        m = lab == c
        if m.sum() < min_px:
            continue
        labcc, n = ndi.label(m)
        if n == 0:
            continue
        sizes = ndi.sum(m, labcc, range(1, n + 1))
        order = np.argsort(sizes)[::-1][:per_class]
        items = []
        for o in order:
            comp = labcc == (o + 1)
            er = ndi.binary_erosion(comp, np.ones((5, 5)))
            if er.sum() < 400:
                er = comp
            rr, cc = np.nonzero(er)
            items.append(dict(n=int(len(rr)), r0=int(rr.min()), r1=int(rr.max()),
                              c0=int(cc.min()), c1=int(cc.max()),
                              cy=int(rr.mean()), cx=int(cc.mean())))
        out[c] = items
    return out


def montage(lab, cands, path, size=130, ncol=6):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    wl = [660, 550, 470]
    rows = []
    for c, items in cands.items():
        for it in items:
            rows.append((c, it))
    nrow = int(np.ceil(len(rows) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 1.45, nrow * 1.55), dpi=110)
    axes = np.atleast_2d(axes)
    for ax in axes.ravel():
        ax.axis("off")
    for i, (c, it) in enumerate(rows):
        ax = axes[i // ncol, i % ncol]
        r0 = max(0, min(M.H - size, it["cy"] - size // 2))
        c0 = max(0, min(M.W - size, it["cx"] - size // 2))
        a = M.read(wl, rows=(r0, r0 + size))[:, :, c0:c0 + size]
        img = np.stack([a[0], a[1], a[2]]).transpose(1, 2, 0)
        lo, hi = np.percentile(img, 2), np.percentile(img, 98)
        img = np.clip((img - lo) / (hi - lo + 1e-6), 0, 1)
        ov = lab[r0:r0 + size, c0:c0 + size] == c
        img = img * 0.45 + 0.55 * np.array(COL[c]) / 255.0 * ov[..., None] + (1 - ov[..., None]) * img * 0.55
        ax.imshow(img)
        ax.set_title(f"{c}:{NAMES[c]} n={it['n']} ({it['cy']},{it['cx']})", fontsize=5.5)
        ax.axis("off")
    fig.tight_layout(pad=0.2)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def main():
    d = load_feats()
    lab, conf = rules(d)
    mask = M.mask() > 0
    np.save(os.path.join(R.CACHE, "lab_rules.npy"), lab)
    np.save(os.path.join(R.CACHE, "conf_rules.npy"), conf)
    tot = mask.sum()
    print("class fractions:", flush=True)
    for c in range(1, 12):
        print(f"  {c:2d} {NAMES[c]:12s} {(lab == c).sum()/tot*100:6.2f}%")
    print(f"  unassigned   {((lab == 0) & mask).sum()/tot*100:6.2f}%")

    rgb = np.zeros((M.H, M.W, 3), np.float32)
    for c in range(1, 12):
        rgb[lab == c] = np.array(COL[c], np.float32) / 255
    rgb[~mask] = 0
    M.save_png(os.path.join(R.QA, "rules_map.png"),
               M.downscale(np.transpose(rgb, (2, 0, 1)), 3).transpose(1, 2, 0),
               "rule-based weak labels")
    cands = roi_candidates(lab)
    json.dump({str(k): v for k, v in cands.items()},
              open(os.path.join(R.CACHE, "rois_cand.json"), "w"), indent=1)
    montage(lab, cands, os.path.join(R.QA, "rules_rois.png"))
    print("done")


if __name__ == "__main__":
    main()
