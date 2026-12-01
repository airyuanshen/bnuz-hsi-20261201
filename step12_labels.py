"""step12_labels.py — weak labelling v2: physics rules + SLIC superpixel consensus.

1. rule classes from physics thresholds (11 classes)
2. "strict cores" = very high-precision subsets used as trusted seeds
3. SLIC superpixels on (PC1..3, NDVI)
4. per-superpixel label = majority of strict cores, else majority of rules if pure enough
5. outputs
     cache/plabel.npy     int8 superpixel-consensus label (0 = unlabelled)
     cache/plabel_conf.npy uint8 confidence 0-255
     cache/strict.npy     int8 strict-core label (seeds, 0 = none)
     cache/slic.npy       int32 superpixel id
     qa/plabel_map.png, qa/strict_rois.png (selection montage)
"""
import json
import os
import time
import numpy as np
from scipy import ndimage as ndi

import rslib as R
import mosaic_io as M

NAMES = {0: "none", 1: "water", 2: "tree", 3: "shrub", 4: "grass", 5: "art_turf",
         6: "asphalt", 7: "concrete", 8: "building", 9: "red_track", 10: "bare_soil",
         11: "shadow"}
COL = {1: (30, 90, 200), 2: (20, 110, 40), 3: (110, 190, 80), 4: (170, 235, 120),
       5: (0, 190, 190), 6: (55, 55, 55), 7: (175, 175, 175), 8: (225, 60, 60),
       9: (250, 40, 160), 10: (170, 130, 70), 11: (25, 25, 25)}


def load_feats():
    meta = json.load(open(os.path.join(R.CACHE, "feats_meta.json")))
    F = np.memmap(os.path.join(R.CACHE, "feats.f32"), dtype=np.float32, mode="r",
                  shape=(len(meta["names"]), M.H, M.W))
    d = {n: np.asarray(F[i], dtype=np.float32) for i, n in enumerate(meta["names"])}
    d["wbi"] = np.clip(d["wbi"], 0, 3)
    d["dep680"] = 1.0 - d["b680"] / np.maximum(d["b800"], 1e-3)
    d["nirp"] = np.clip(d["b860"], 0, 1)
    return d


def classify_rules(d):
    mask = M.mask() > 0
    ndvi, ndre, reip = d["ndvi"], d["ndre"], d["reip"]
    brt, redness, blueness = d["bright"], d["redness"], d["blueness"]
    nir, green, blue = d["b860"], d["b550"], d["b470"]
    b860 = nir
    tex = d["nir_std5"]; ntex = d["ndvi_std5"]; tex15 = d["bright_std15"]
    psri, dep = d["psri"], d["dep680"]
    lab = np.zeros((M.H, M.W), np.int8)
    strict = np.zeros((M.H, M.W), np.int8)

    shadow = mask & (brt < 0.05)
    water = mask & ~shadow & (nir < 0.055) & (ndvi < 0.10) & (blueness > 1.15)
    turfish = mask & ~shadow & ~water & (dep < 0.20) & (ndvi > 0.0) & (ndvi < 0.32) \
        & (brt > 0.09) & (brt < 0.21) & (redness < 1.10) & (blueness < 1.25)
    red = mask & ~shadow & ~water & ~turfish & (redness > 1.32) & (redness < 2.6) \
        & (brt > 0.10) & (brt < 0.34) & (nir > 0.10)
    veg = mask & ~shadow & ~water & ~turfish & ~red & (ndvi > 0.32)
    nonveg = mask & ~shadow & ~water & ~turfish & ~red & ~veg
    roof = nonveg & (brt > 0.30)
    asph = nonveg & ~roof & (brt < 0.145) & (blueness > 0.95) & (ndvi < 0.24)
    soil = nonveg & ~roof & ~asph & (ndvi > 0.14) & (ndvi < 0.35) & (redness > 0.88) \
        & (redness < 1.32) & (psri < 0.10) & (brt > 0.14)
    conc = nonveg & ~roof & ~asph & ~soil

    lab[shadow] = 11
    lab[water] = 1
    lab[turfish] = 5
    lab[red] = 9
    lab[roof] = 8
    lab[asph] = 6
    lab[soil] = 10
    lab[conc] = 7
    tree = veg & ((tex15 > 0.055) | (ntex > 0.045)) & (ndre > 0.28)
    grass = veg & ~tree & (ndvi > 0.52) & (brt > 0.185) & (ntex < 0.035)
    shrub = veg & ~tree & ~grass
    lab[shrub] = 3; lab[grass] = 4; lab[tree] = 2

    # ---- strict, high-precision cores (priority order, no overwrite) ----
    def put(m, c):
        strict[m & (strict == 0)] = c
    put(mask & (brt < 0.045), 11)                                          # shadow
    put(mask & (nir < 0.040) & (ndvi < 0.02) & (brt < 0.12), 1)            # water
    put(mask & (brt < 0.080) & (ndvi < 0.10) & (blueness > 1.4), 1)        # darker water
    put(mask & (brt > 0.50) & (ndvi < 0.15), 8)                            # bright roof/metal
    put(mask & (ndvi > 0.80) & (b860 > 0.38) & (brt < 0.30), 2)            # dense canopy
    put(mask & (redness > 1.55) & (redness < 2.4) & (b860 > 0.17) & (b860 < 0.30)
        & (brt > 0.14) & (brt < 0.26) & (dep > 0.03) & (dep < 0.20), 9)    # red rubber
    put(mask & (dep < 0.10) & (ndvi > 0.03) & (ndvi < 0.22) & (brt > 0.105)
        & (brt < 0.175) & (redness < 0.95) & (redness > 0.60), 5)          # artificial turf
    put(mask & (ndvi > 0.62) & (b860 > 0.30) & (b860 < 0.45) & (brt > 0.20)
        & (ntex < 0.025) & (tex15 < 0.05), 4)                              # smooth turf/lawn
    put(mask & (brt < 0.080) & (ndvi < 0.12) & (blueness > 0.95), 6)       # dark asphalt
    put(mask & (brt > 0.235) & (brt < 0.34) & (ndvi < 0.08) & (dep < 0.25), 7)   # paving
    put(mask & (ndvi > 0.14) & (ndvi < 0.28) & (redness > 0.95) & (redness < 1.25)
        & (b860 > 0.18) & (dep > 0.30), 10)                                # sparse veg / bare
    return lab, strict


def slic(n_seg=90000, compact=10.0):
    meta = json.load(open(os.path.join(R.CACHE, "feats_meta.json")))
    names = meta["names"]
    F = np.memmap(os.path.join(R.CACHE, "feats.f32"), dtype=np.float32, mode="r",
                  shape=(len(names), M.H, M.W))
    chans = [np.asarray(F[names.index(n)], dtype=np.float32) for n in ("pc01", "pc02", "pc03", "ndvi")]
    img = np.dstack(chans)
    img = np.nan_to_num(img)
    img = (img - img.reshape(-1, 4).mean(0)) / (img.reshape(-1, 4).std(0) + 1e-6)
    from skimage.segmentation import slic as sk_slic
    t0 = time.time()
    seg = sk_slic(img, n_segments=n_seg, compactness=compact, start_label=0,
                  channel_axis=-1, max_num_iter=8, enforce_connectivity=True, sigma=0)
    print(f"SLIC {seg.max()+1} segments, {time.time()-t0:.0f}s", flush=True)
    return seg.astype(np.int32)


def superpixel_consensus(seg, strict, lab):
    n = seg.max() + 1
    out = np.zeros((M.H, M.W), np.int8)
    conf = np.zeros((M.H, M.W), np.uint8)
    tot = np.bincount(seg.ravel(), minlength=n).astype(np.float64)
    # strict majority
    s_cnt = np.zeros((n, 12))
    ok = strict.ravel() > 0
    np.add.at(s_cnt, (seg.ravel()[ok], strict.ravel()[ok].astype(np.int64)), 1)
    r_cnt = np.zeros((n, 12))
    ok2 = lab.ravel() > 0
    np.add.at(r_cnt, (seg.ravel()[ok2], lab.ravel()[ok2].astype(np.int64)), 1)
    s_max = s_cnt[:, 1:].max(1); s_arg = s_cnt[:, 1:].argmax(1) + 1
    r_max = r_cnt[:, 1:].max(1); r_arg = r_cnt[:, 1:].argmax(1) + 1
    use_s = (s_max >= np.maximum(8, 0.35 * tot))
    use_r = (~use_s) & (r_max >= 0.55 * tot)
    sp = np.where(use_s, s_arg, np.where(use_r, r_arg, 0)).astype(np.int8)
    spc = np.where(use_s, np.minimum(255, 120 + 135 * s_max / np.maximum(tot, 1)),
                   np.where(use_r, np.minimum(200, 60 + 140 * r_max / np.maximum(tot, 1)), 0))
    out = sp[seg].astype(np.int8)
    conf = spc[seg].astype(np.uint8)
    return out, conf, sp


def main():
    d = load_feats()
    mask = M.mask() > 0
    lab, strict = classify_rules(d)
    np.save(os.path.join(R.CACHE, "lab_rules2.npy"), lab)
    np.save(os.path.join(R.CACHE, "strict.npy"), strict)
    print("rule fractions:")
    for c in range(1, 12):
        print(f"  {c:2d} {NAMES[c]:10s} rules {(lab == c).sum()/mask.sum()*100:6.2f}%   strict {(strict == c).sum()/mask.sum()*100:6.3f}%")
    seg = slic()
    np.save(os.path.join(R.CACHE, "slic.npy"), seg)
    pl, conf, sp = superpixel_consensus(seg, strict, lab)
    np.save(os.path.join(R.CACHE, "plabel.npy"), pl)
    np.save(os.path.join(R.CACHE, "plabel_conf.npy"), conf)
    print("pseudo-label coverage %.1f%%" % ((pl > 0).mean() * 100 / mask.mean()))
    for c in range(1, 12):
        print(f"  {c:2d} {NAMES[c]:10s} {(pl == c).sum()/mask.sum()*100:6.2f}%")

    rgb = np.zeros((M.H, M.W, 3), np.float32)
    for c in range(1, 12):
        rgb[pl == c] = np.array(COL[c], np.float32) / 255
    rgb[~mask | (pl == 0)] = 0.1
    M.save_png(os.path.join(R.QA, "plabel_map.png"),
               M.downscale(np.transpose(rgb, (2, 0, 1)), 3).transpose(1, 2, 0),
               "superpixel-consensus pseudo labels")


if __name__ == "__main__":
    main()
