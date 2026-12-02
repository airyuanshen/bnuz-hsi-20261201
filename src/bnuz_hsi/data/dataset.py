"""Verified 56-ROI (10-class) ground-truth registry and dataset builder."""
import json
import os
from typing import List, Tuple
import numpy as np

from bnuz_hsi.config import CACHE_DIR, CLASS_NAMES
from bnuz_hsi.data.envi import MosaicStore

# Original 40 visually verified ROIs (v1)
ROIS_V1: List[Tuple[int, int, int, int]] = [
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

# E5 expanded +16 visually & spectrally verified ROIs (full 10-class LORO coverage)
ROIS_E5_ADDED: List[Tuple[int, int, int, int]] = [
    (5, 1306, 1571, 8), (5, 770, 2454, 6), (5, 1774, 2249, 6), (5, 975, 1433, 6),
    (6, 507, 2523, 6), (6, 655, 2403, 6),
    (7, 1537, 2495, 6), (7, 1373, 382, 7), (7, 944, 1144, 8), (7, 848, 1221, 8),
    (3, 1067, 1522, 9),
    (9, 1470, 2614, 9),
    (10, 944, 1239, 6), (10, 1134, 506, 6), (10, 372, 2195, 6), (10, 865, 999, 6),
]

ROIS_56: List[Tuple[int, int, int, int]] = ROIS_V1 + ROIS_E5_ADDED


def build_roi_dataset(store: MosaicStore = None) -> dict:
    """Pack the 56 verified ROIs (inner 80% cores) against the 70-dim feature stack into `ds.npz`."""
    store = store or MosaicStore(CACHE_DIR)
    feat_names, F = store.feature_stack()
    mask = store.mask()

    roi_id = np.zeros((store.H, store.W), np.uint8)
    roi_cls = np.zeros((store.H, store.W), np.int8)
    roi_list = []
    for i, (c, cy, cx, h) in enumerate(ROIS_56):
        hh = max(2, int(round(h * 0.8)))
        r0, r1 = max(0, cy - hh), min(store.H, cy + hh)
        c0, c1 = max(0, cx - hh), min(store.W, cx + hh)
        sel = mask[r0:r1, c0:c1]
        roi_id[r0:r1, c0:c1][sel] = i + 1
        roi_cls[r0:r1, c0:c1][sel] = c
        roi_list.append(dict(id=i + 1, cls=c, cy=cy, cx=cx, half=hh))

    np.save(os.path.join(store.cache_dir, "roi_id.npy"), roi_id)
    np.save(os.path.join(store.cache_dir, "roi_cls.npy"), roi_cls)

    vr, vc = np.nonzero(roi_id > 0)
    vy = roi_cls[vr, vc]
    v_roi = roi_id[vr, vc]
    test_rois = {(i + 1) for i in range(len(roi_list)) if i % 4 == 0}
    is_test = np.isin(v_roi, list(test_rois))
    Xva = np.stack([np.asarray(F[j, vr, vc]) for j in range(len(feat_names))], axis=1).astype(np.float32)

    np.savez_compressed(
        os.path.join(store.cache_dir, "ds.npz"),
        Xva=Xva, yva=vy, rva=vr, cva=vc, roiva=v_roi, istest=is_test,
    )
    meta = dict(
        names=list(CLASS_NAMES.values()), classes=sorted(CLASS_NAMES),
        feat_names=feat_names, rois=roi_list,
        n_val=int(len(vy)), test_rois=sorted(test_rois),
    )
    json.dump(meta, open(os.path.join(store.cache_dir, "ds_meta.json"), "w"), indent=1)
    print(f"[dataset] built 56-ROI clean dataset: {Xva.shape} (10 classes)", flush=True)
    return meta
