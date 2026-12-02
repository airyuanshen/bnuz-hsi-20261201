"""step18_dataset.py — build the labelled datasets.

Class legend (10 classes)
  1 water   2 tree   3 grass (incl. shrub / low vegetation)   4 art_turf
  5 asphalt 6 concrete/paving   7 building/roof   8 red rubber track
  9 sparse/dry vegetation       10 shadow

Two label sources
  * ROI (visual survey)  -> validation / accuracy reference.  ROIs are square
    windows whose class was confirmed on the verification montages; only the
    inner 80 % is used to limit mixed pixels at the border.
  * weak labels (superpixel-consensus of the physics rules) -> training pool,
    with every ROI window punched out so the reference stays independent.

Writes cache/ds.npz with feature matrices + labels, and cache/ds_meta.json.
"""
import json
import os
import numpy as np

import rslib as R
import mosaic_io as M

NAMES = {1: "water", 2: "tree", 3: "grass", 4: "art_turf", 5: "asphalt",
         6: "concrete", 7: "building", 8: "red_track", 9: "sparse_veg", 10: "shadow"}
OLD2NEW = {1: 1, 2: 2, 3: 3, 4: 3, 5: 4, 6: 5, 7: 6, 8: 7, 9: 8, 10: 9, 11: 10}

# ---- original 40 ROI table (v1, visually verified) -------------
ROIS_V1 = [
    (1, 1611, 270, 28), (1, 783, 2122, 24), (1, 1917, 2082, 24), (1, 1758, 2376, 18),
    (1, 1038, 1946, 18), (1, 934, 476, 18), (1, 779, 2120, 14), (1, 1310, 1009, 14),
    (2, 857, 723, 24), (2, 1538, 2115, 18), (2, 619, 1134, 24), (2, 2118, 2168, 24),
    (2, 1900, 1600, 18),
    (3, 893, 2410, 14), (3, 981, 1645, 12), (3, 2009, 1124, 16),
    (4, 1700, 975, 30), (4, 1760, 975, 18),
    (5, 889, 2592, 10), (5, 637, 2721, 10), (5, 1071, 1233, 9),
    (6, 614, 2479, 16), (6, 467, 1912, 10), (6, 442, 1882, 12),
    (7, 1510, 1437, 14), (7, 770, 1412, 11), (7, 936, 1036, 11), (7, 521, 2730, 14),
    (7, 1350, 420, 8), (7, 1385, 340, 8), (7, 1384, 355, 6), (7, 1361, 419, 6),
    (8, 1322, 2598, 14), (8, 1875, 990, 6), (8, 1869, 994, 6), (8, 1891, 884, 6),
    (8, 1896, 1085, 6), (8, 1851, 1110, 6), (8, 1321, 2596, 6),
    (9, 710, 2637, 16),
]

# ---- E5 expanded +16 visually & spectrally verified ROIs (full 10-class coverage) ----
ROIS_E5_ADDED = [
    # +4 asphalt carriageways (visually confirmed pure road surfaces)
    (5, 1306, 1571, 8), (5, 770, 2454, 6), (5, 1774, 2249, 6), (5, 975, 1433, 6),
    # +2 warm-orange plaza tile paving -> concrete (fixes plaza-to-red_track confusion!)
    (6, 507, 2523, 6), (6, 655, 2403, 6),
    # +4 building roofs (1 pitched red-tile L-roof, 1 light roof panel, 2 dark flat teaching roofs)
    (7, 1537, 2495, 6), (7, 1373, 382, 7), (7, 944, 1144, 8), (7, 848, 1221, 8),
    # +1 open smooth lawn north of central wetland (zero canopy shadow)
    (3, 1067, 1522, 9),
    # +1 dry sparse turf / bare soil in 300 m track D-zone (enables sparse_veg in LORO!)
    (9, 1470, 2614, 9),
    # +4 building cast shadows on land (strictly non-water; enables shadow in 10-class LORO!)
    (10, 944, 1239, 6), (10, 1134, 506, 6), (10, 372, 2195, 6), (10, 865, 999, 6),
]

ROIS = ROIS_V1 if os.environ.get("BNUZ_ROI_SET", "v2").strip().lower() == "v1" else (ROIS_V1 + ROIS_E5_ADDED)


def main():
    meta = json.load(open(os.path.join(R.CACHE, "feats_meta.json")))
    names = meta["names"]
    F = np.memmap(os.path.join(R.CACHE, "feats.f32"), dtype=np.float32, mode="r",
                  shape=(len(names), M.H, M.W))
    mask = M.mask() > 0
    plabel = np.load(os.path.join(R.CACHE, "plabel.npy"))
    conf = np.load(os.path.join(R.CACHE, "plabel_conf.npy"))
    newlab = np.zeros_like(plabel)
    for o, n in OLD2NEW.items():
        newlab[plabel == o] = n

    # ---- ROI masks ------------------------------------------------------
    roi_id = np.zeros((M.H, M.W), np.uint8)
    roi_cls = np.zeros((M.H, M.W), np.int8)
    roi_list = []
    for i, (c, cy, cx, h) in enumerate(ROIS):
        hh = max(2, int(round(h * 0.8)))
        r0, r1 = max(0, cy - hh), min(M.H, cy + hh)
        c0, c1 = max(0, cx - hh), min(M.W, cx + hh)
        sel = mask[r0:r1, c0:c1]
        roi_id[r0:r1, c0:c1][sel] = i + 1
        roi_cls[r0:r1, c0:c1][sel] = c
        roi_list.append(dict(id=i + 1, cls=c, cy=cy, cx=cx, half=hh))
    np.save(os.path.join(R.CACHE, "roi_id.npy"), roi_id)
    np.save(os.path.join(R.CACHE, "roi_cls.npy"), roi_cls)

    # ---- shadow training pixels from the strict rule (no ROI available) --
    brt = np.asarray(F[names.index("bright")])
    shadow_auto = mask & (brt < 0.040) & (roi_id == 0)
    rr, cc = np.nonzero(shadow_auto)
    if len(rr) > 12000:
        sel = np.random.default_rng(3).choice(len(rr), 12000, replace=False)
        rr, cc = rr[sel], cc[sel]
    sy = np.full(len(rr), 10, np.int8)

    # ---- training pool from weak labels ---------------------------------
    tr_r, tr_c, tr_y = [rr], [cc], [sy]
    rng = np.random.default_rng(0)
    PER = 6000
    for c in range(1, 11):
        if c == 10:
            continue
        m = (newlab == c) & (conf > 120) & (roi_id == 0)
        idx_r, idx_c = np.nonzero(m)
        if len(idx_r) == 0:
            print("WARNING empty training class", c, NAMES.get(c))
            continue
        n = min(PER, len(idx_r))
        sel = rng.choice(len(idx_r), n, replace=False)
        tr_r.append(idx_r[sel]); tr_c.append(idx_c[sel]); tr_y.append(np.full(n, c, np.int8))
    tr_r = np.concatenate(tr_r); tr_c = np.concatenate(tr_c); tr_y = np.concatenate(tr_y)

    # ---- validation pixels from ROIs ------------------------------------
    vr, vc = np.nonzero(roi_id > 0)
    vy = roi_cls[vr, vc]
    v_roi = roi_id[vr, vc]
    # keep a spatially disjoint part of the ROIs as a fully held-out test set:
    # every 4th ROI in the list order
    test_rois = {(i + 1) for i, r in enumerate(roi_list) if i % 4 == 0}
    is_test = np.isin(v_roi, list(test_rois))

    def feats(r, c):
        return np.stack([np.asarray(F[j, r, c]) for j in range(len(names))], 1).astype(np.float32)

    Xtr = feats(tr_r, tr_c)
    Xva = feats(vr, vc)
    np.savez_compressed(os.path.join(R.CACHE, "ds.npz"),
                        Xtr=Xtr, ytr=tr_y, Xva=Xva, yva=vy,
                        rtr=tr_r, ctr=tr_c, rva=vr, cva=vc,
                        roiva=v_roi, istest=is_test)
    json.dump(dict(names=list(NAMES.values()), classes=sorted(NAMES),
                   feat_names=names, rois=roi_list,
                   n_train=int(len(tr_y)), n_val=int(len(vy)),
                   test_rois=sorted(test_rois)),
              open(os.path.join(R.CACHE, "ds_meta.json"), "w"), indent=1)
    print("train", Xtr.shape, "val", Xva.shape)
    for c in range(1, 11):
        print(f"  {c:2d} {NAMES[c]:11s} train {(tr_y == c).sum():6d}  val {(vy == c).sum():6d}")


if __name__ == "__main__":
    main()
