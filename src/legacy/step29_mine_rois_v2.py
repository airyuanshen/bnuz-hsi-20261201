"""step29_mine_rois_v2.py — Experiment E5: physics-guided ROI expansion for full 10-class LORO
and red-tile roof disambiguation.

Uses Euclidean distance transform (inscribed-circle centres) so linear/oblique features
such as asphalt roads, pitched red-tile roofs, and building cast shadows are accurately
centred without being destroyed by large square morphological erosions.

Keeps all 40 original ROIs from step18_dataset.py (id 1..40) untouched, then mines
spatially separated high-purity candidates for:
  * class 7 building   (red ceramic tile roofs, +5 ROIs)
  * class 3 grass      (smooth open lawn with near-zero canopy shadow, +4 ROIs)
  * class 5 asphalt    (verified road segments & flat dark carriageways, +4 ROIs)
  * class 9 sparse_veg (currently only 1 ROI, +3 ROIs -> enters LORO CV)
  * class 10 shadow    (currently 0 ROIs, +4 ROIs -> enters 10-class LORO & final map)
"""
import json
import os
import numpy as np
from scipy import ndimage as ndi

import rslib as R
import mosaic_io as M
import step18_dataset as S18

NAMES = S18.NAMES

# Visually confirmed historical ROIs from step15 / step21 (checked numerically)
CURATED_CANDIDATES = [
    (5, 1306, 1571, 8, "step15 verified road junction"),
    (7, 1373, 382, 7, "step21 verified red-tile roof rf_d"),
]


def min_dist_to_list(cy, cx, existing):
    if not existing:
        return 9999.0
    return min(float(np.hypot(cy - r[1], cx - r[2])) for r in existing)


def window_stats(cube, F, feat_names, mask, cy, cx, h):
    r0, r1 = cy - h, cy + h
    c0, c1 = cx - h, cx + h
    if r0 < 0 or c0 < 0 or r1 > M.H or c1 > M.W:
        return None
    m = mask[r0:r1, c0:c1]
    valid_frac = float(m.mean())
    if valid_frac < 0.98:
        return None
    sub = np.asarray(cube[:, r0:r1, c0:c1], dtype=np.float32)
    s = np.nanmedian(sub, axis=(1, 2))
    at = lambda w: float(s[np.argmin(np.abs(M.WL - w))])
    g = lambda n: float(np.nanmedian(np.asarray(F[feat_names.index(n), r0:r1, c0:c1], dtype=np.float32)))
    return dict(
        valid_frac=round(valid_frac, 3),
        brt=round(g("bright"), 3),
        ndvi=round(g("ndvi"), 3),
        ndwi=round(g("ndwi"), 3),
        redness=round(g("redness"), 3),
        blueness=round(g("blueness"), 3),
        r535_550=round(g("r535_550"), 3),
        shd25=round(g("canopy_shd25"), 3),
        ntex=round(g("ndvi_std5"), 4),
        R550=round(at(550), 3),
        R670=round(at(670), 3),
        R860=round(at(860), 3),
        dep680=round(at(780) - at(680), 3),
    )


def mine_edt_centres(cond, half, want, existing_all, min_sep=60, min_purity=0.68):
    """Find centres of largest interior pockets via Euclidean distance transform."""
    clean = ndi.binary_opening(cond, structure=np.ones((3, 3)))
    dist = ndi.distance_transform_edt(clean)
    cc, n = ndi.label(clean)
    if n == 0:
        return []
    # Rank connected components by max inscribed radius * sqrt(area)
    cands = []
    objs = ndi.find_objects(cc)
    for cid, sl in enumerate(objs, start=1):
        if sl is None:
            continue
        sub_c = (cc[sl] == cid)
        area = int(sub_c.sum())
        if area < (2 * half) * (2 * half):
            continue
        sub_d = dist[sl] * sub_c
        max_r = float(sub_d.max())
        if max_r < max(3.0, half * 0.55):
            continue
        ly, lx = np.unravel_index(int(np.argmax(sub_d)), sub_d.shape)
        cy = sl[0].start + int(ly)
        cx = sl[1].start + int(lx)
        cands.append((max_r * np.sqrt(area), max_r, area, cy, cx))
    cands.sort(reverse=True)

    picks = []
    for _, max_r, area, cy, cx in cands:
        if len(picks) >= want:
            break
        r0, r1 = cy - half, cy + half
        c0, c1 = cx - half, cx + half
        if r0 < 15 or c0 < 15 or r1 > M.H - 15 or c1 > M.W - 15:
            continue
        purity = float(cond[r0:r1, c0:c1].mean())
        if purity < min_purity:
            continue
        if min_dist_to_list(cy, cx, existing_all + picks) < min_sep:
            continue
        picks.append((0, cy, cx, half, purity, area))
    return picks


def main():
    meta = json.load(open(os.path.join(R.CACHE, "feats_meta.json")))
    feat_names = meta["names"]
    F = np.memmap(os.path.join(R.CACHE, "feats.f32"), dtype=np.float32, mode="r",
                  shape=(len(feat_names), M.H, M.W))
    g = lambda n: np.asarray(F[feat_names.index(n)], dtype=np.float32)
    mask = M.mask() > 0
    cube = M.cube()

    brt = g("bright"); ndvi = g("ndvi"); ndwi = g("ndwi")
    red = g("redness"); blu = g("blueness"); b860 = g("b860")
    shd25 = g("canopy_shd25"); ntex = g("ndvi_std5")
    tex15 = g("bright_std15"); psri = g("psri"); dep = g("dep680")

    occupied = [(c, cy, cx, h) for c, cy, cx, h in S18.ROIS]
    new_rois = []

    # 1) Curated historical ROIs
    for c, cy, cx, h, note in CURATED_CANDIDATES:
        dist = min_dist_to_list(cy, cx, occupied)
        if dist < 25:
            continue
        st = window_stats(cube, F, feat_names, mask, cy, cx, h)
        if st is None:
            continue
        new_rois.append(dict(cls=c, name=NAMES[c], cy=cy, cx=cx, half=h, note=note,
                             min_dist=round(dist, 1), purity=1.0, stats=st))
        occupied.append((c, cy, cx, h))

    # 2a. Red ceramic tile roofs -> class 7 (building)
    cond_red_tile = (
        mask & (red > 1.12) & (red < 2.20) & (brt > 0.255) & (brt < 0.48)
        & (b860 > 0.30) & (b860 < 0.60) & (ndvi < 0.22)
    )
    for _, cy, cx, h, pur, area in mine_edt_centres(cond_red_tile, half=6, want=5, existing_all=occupied, min_sep=60):
        st = window_stats(cube, F, feat_names, mask, cy, cx, h)
        if st:
            new_rois.append(dict(cls=7, name=NAMES[7], cy=cy, cx=cx, half=h,
                                 note="mined red-tile roof", min_dist=round(min_dist_to_list(cy, cx, occupied), 1),
                                 purity=round(pur, 3), stats=st))
            occupied.append((7, cy, cx, h))

    # 2b. Smooth open lawn -> class 3 (grass)
    cond_grass = (
        mask & (ndvi > 0.54) & (ndvi < 0.80) & (brt > 0.16) & (brt < 0.32)
        & (shd25 < 0.030) & (ntex < 0.032) & (tex15 < 0.048)
    )
    for _, cy, cx, h, pur, area in mine_edt_centres(cond_grass, half=9, want=4, existing_all=occupied, min_sep=90):
        st = window_stats(cube, F, feat_names, mask, cy, cx, h)
        if st:
            new_rois.append(dict(cls=3, name=NAMES[3], cy=cy, cx=cx, half=h,
                                 note="mined smooth lawn (low canopy shadow)",
                                 min_dist=round(min_dist_to_list(cy, cx, occupied), 1),
                                 purity=round(pur, 3), stats=st))
            occupied.append((3, cy, cx, h))

    # 2c. Asphalt roads -> class 5 (asphalt)
    cond_asph = (
        mask & (brt > 0.095) & (brt < 0.19) & (ndvi > -0.04) & (ndvi < 0.12)
        & (red > 0.86) & (red < 1.15) & (blu > 0.80) & (blu < 1.28)
        & (dep > -0.02) & (dep < 0.035) & (ntex < 0.03)
    )
    for _, cy, cx, h, pur, area in mine_edt_centres(cond_asph, half=6, want=3, existing_all=occupied, min_sep=80):
        st = window_stats(cube, F, feat_names, mask, cy, cx, h)
        if st:
            new_rois.append(dict(cls=5, name=NAMES[5], cy=cy, cx=cx, half=h,
                                 note="mined asphalt carriageway",
                                 min_dist=round(min_dist_to_list(cy, cx, occupied), 1),
                                 purity=round(pur, 3), stats=st))
            occupied.append((5, cy, cx, h))

    # 2d. Sparse / dry vegetation & bare soil -> class 9 (sparse_veg)
    cond_sparse = (
        mask & (ndvi > 0.16) & (ndvi < 0.42) & (brt > 0.15) & (brt < 0.32)
        & (red > 0.92) & (red < 1.38) & (b860 > 0.17) & (psri > 0.005)
    )
    for _, cy, cx, h, pur, area in mine_edt_centres(cond_sparse, half=9, want=3, existing_all=occupied, min_sep=90):
        st = window_stats(cube, F, feat_names, mask, cy, cx, h)
        if st:
            new_rois.append(dict(cls=9, name=NAMES[9], cy=cy, cx=cx, half=h,
                                 note="mined sparse/dry veg",
                                 min_dist=round(min_dist_to_list(cy, cx, occupied), 1),
                                 purity=round(pur, 3), stats=st))
            occupied.append((9, cy, cx, h))

    # 2e. Deep cast shadow (lakes have R550 > 0.10 & brt > 0.058; true building shadows have brt < 0.055 & R550 < 0.070)
    b550 = g("b550")
    cond_shadow = (
        mask & (brt > 0.004) & (brt < 0.055) & (b550 < 0.070) & (b860 < 0.080)
    )
    for _, cy, cx, h, pur, area in mine_edt_centres(cond_shadow, half=6, want=4, existing_all=occupied, min_sep=80, min_purity=0.70):
        st = window_stats(cube, F, feat_names, mask, cy, cx, h)
        if st:
            new_rois.append(dict(cls=10, name=NAMES[10], cy=cy, cx=cx, half=h,
                                 note="mined cast shadow (non-water)",
                                 min_dist=round(min_dist_to_list(cy, cx, occupied), 1),
                                 purity=round(pur, 3), stats=st))
            occupied.append((10, cy, cx, h))

    print(f"\nMined {len(new_rois)} new ROI candidates:")
    print(f"{'#':>2s} {'cls':<10s} {'(cy,cx)':<12s} {'h':>2s} {'pur':>5s} {'dist':>5s} {'brt':>5s} {'ndvi':>6s} {'ndwi':>6s} {'r535':>5s} {'shd25':>5s}  note")
    for i, r in enumerate(new_rois):
        s = r["stats"]
        print(f"{i:2d} {r['name']:<10s} ({r['cy']:4d},{r['cx']:4d}) {r['half']:2d} {r['purity']:5.2f} {r['min_dist']:5.0f} "
              f"{s['brt']:5.3f} {s['ndvi']:+6.3f} {s['ndwi']:+6.3f} {s['r535_550']:5.3f} {s['shd25']:5.3f}  {r['note']}")

    out_json = os.path.join(R.CACHE, "rois_candidates_v2.json")
    json.dump(new_rois, open(out_json, "w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    CH = 110
    ncol = 6
    nrow = max(1, int(np.ceil(len(new_rois) / ncol)))
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 2.1, nrow * 2.3), dpi=115)
    for ax in np.atleast_2d(axes).ravel():
        ax.axis("off")
    wl3 = [660, 550, 470]
    for i, r in enumerate(new_rois):
        ax = np.atleast_2d(axes)[i // ncol, i % ncol]
        cy, cx, h = r["cy"], r["cx"], r["half"]
        r0 = int(np.clip(cy - CH // 2, 0, M.H - CH))
        c0 = int(np.clip(cx - CH // 2, 0, M.W - CH))
        a = np.asarray(cube[:, r0:r0 + CH, c0:c0 + CH], dtype=np.float32)[[M.bidx(w) for w in wl3]]
        img = np.stack(a).transpose(1, 2, 0)
        lo, hi = np.percentile(img, 2), np.percentile(img, 98)
        ax.imshow(np.clip((img - lo) / (hi - lo + 1e-6), 0, 1))
        ax.add_patch(plt.Rectangle((cx - c0 - h, cy - r0 - h), 2 * h, 2 * h, fill=False, ec="lime", lw=1.2))
        ax.set_title(f"#{i} c{r['cls']}:{r['name']}\n({cy},{cx}) b={r['stats']['brt']:.2f}", fontsize=6.5)
        ax.axis("off")
    fig.tight_layout(pad=0.15)
    out_png = os.path.join(R.QA, "rois_candidates_v2.png")
    fig.savefig(out_png, dpi=115)
    plt.close(fig)
    print(f"Saved {out_json} and {out_png}", flush=True)


if __name__ == "__main__":
    main()
