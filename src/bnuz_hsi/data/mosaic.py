"""Distance-to-nodata nearest-neighbour mosaicking of the 6 orthorectified ENVI HSI strips."""
import json
import os
import time
import numpy as np
from scipy import ndimage as ndi

from bnuz_hsi.config import CACHE_DIR, GridSpec
from bnuz_hsi.data.envi import load_all_strips
from bnuz_hsi.progress import pbar


def build_mosaic(cache_dir: str = CACHE_DIR, grid: GridSpec = GridSpec()) -> dict:
    """Assemble the 245-band north-up EPSG:4326 mosaic (float16) with distance-priority seams."""
    t0 = time.time()
    m_per_lat = 110574.0
    m_per_lon = 111320.0 * np.cos(np.deg2rad(grid.lat0))
    dlon = grid.res_m / m_per_lon
    dlat = grid.res_m / m_per_lat

    cubes = load_all_strips()
    names = list(cubes.keys())
    lon0 = min(c.bbox[0] for c in cubes.values()) - dlon
    lat1 = max(c.bbox[3] for c in cubes.values()) + dlat
    lon1 = max(c.bbox[2] for c in cubes.values())
    lat0 = min(c.bbox[1] for c in cubes.values())
    W = int(np.ceil((lon1 - lon0) / dlon))
    H = int(np.ceil((lat1 - lat0) / dlat))
    print(f"[mosaic] grid={H}x{W} ({H*W/1e6:.2f} Mpx, {W*grid.res_m:.0f}m x {H*grid.res_m:.0f}m)", flush=True)

    score = np.zeros((H, W), dtype=np.int16)
    src = np.full((H, W), -1, dtype=np.int8)
    lons = lon0 + (np.arange(W) + 0.5) * dlon
    lats = lat1 - (np.arange(H) + 0.5) * dlat

    for k, (name, c) in enumerate(cubes.items()):
        t1 = time.time()
        sub = c.read_bands([470, 550, 660, 800, 860])
        valid = np.isfinite(sub).all(0) & (sub.sum(0) > grid.nodata_eps)
        dist = ndi.distance_transform_edt(valid).astype(np.float32)
        sc = np.round((lons - c.ul_lon) / c.dx - 0.5).astype(np.int64)
        sr = np.round((c.ul_lat - lats) / c.dy - 0.5).astype(np.int64)
        inx, iny = (sc >= 0) & (sc < c.samples), (sr >= 0) & (sr < c.lines)
        if not (inx.any() and iny.any()):
            continue
        cols_ok, rows_ok = np.where(inx)[0], np.where(iny)[0]
        cc = np.clip(sc[cols_ok], 0, c.samples - 1)
        rr = np.clip(sr[rows_ok], 0, c.lines - 1)
        dsub = dist[np.ix_(rr, cc)]
        vsub = valid[np.ix_(rr, cc)]
        blk = score[np.ix_(rows_ok, cols_ok)]
        upd = vsub & (dsub.astype(np.int16) > blk)
        blk[upd] = dsub[upd].astype(np.int16)
        score[np.ix_(rows_ok, cols_ok)] = blk
        s = src[np.ix_(rows_ok, cols_ok)]
        s[upd] = k
        src[np.ix_(rows_ok, cols_ok)] = s
        print(f"  [pass A] {name}: valid={valid.mean()*100:5.1f}% ({time.time()-t1:.1f}s)", flush=True)

    mask = (src >= 0).astype(np.uint8)
    np.save(os.path.join(cache_dir, "mosaic_mask.npy"), mask)
    np.save(os.path.join(cache_dir, "mosaic_src.npy"), src)

    c0 = cubes[names[0]]
    keep = np.where((c0.wl >= grid.wl_min) & (c0.wl <= grid.wl_max))[0]
    B = len(keep)
    out = np.memmap(os.path.join(cache_dir, "mosaic.f16"), dtype=np.float16, mode="w+", shape=(B, H, W))
    out[:] = 0

    ROWBLK, BCHUNK = 128, 64
    for r0 in pbar(range(0, H, ROWBLK), desc="[mosaic] pass B", unit="blk"):
        r1 = min(H, r0 + ROWBLK)
        for k in np.unique(src[r0:r1]):
            if k < 0:
                continue
            c = cubes[names[k]]
            sel_r, sel_c = np.where(src[r0:r1] == k)
            sel_r = sel_r + r0
            sc = np.clip(np.round((lons[sel_c] - c.ul_lon) / c.dx - 0.5).astype(np.int64), 0, c.samples - 1)
            sr = np.clip(np.round((c.ul_lat - lats[sel_r]) / c.dy - 0.5).astype(np.int64), 0, c.lines - 1)
            lo, hi = max(0, int(sr.min()) - 1), min(c.lines, int(sr.max()) + 2)
            dense = np.asarray(c.mm[:, lo:hi, :], dtype=np.float32)
            for b0 in range(0, B, BCHUNK):
                b1 = min(B, b0 + BCHUNK)
                out[b0:b1, sel_r, sel_c] = dense[np.asarray(keep[b0:b1])][:, sr - lo, sc].astype(np.float16)
            del dense
        out.flush()
    del out

    meta = dict(
        H=H, W=W, B=B, lon0=lon0, lat1=lat1, dlon=dlon, dlat=dlat,
        res_m=grid.res_m, bands=keep.tolist(), wl=[float(c0.wl[b]) for b in keep],
        strips=names, extent=(lon0, lat0, lon0 + W * dlon, lat1),
        meters_per_deg=(m_per_lon, m_per_lat), rad_norm=False,
    )
    json.dump(meta, open(os.path.join(cache_dir, "mosaic_meta.json"), "w"), indent=1)
    print(f"[mosaic] done in {time.time()-t0:.1f}s (coverage={mask.mean()*100:.1f}%, B={B})", flush=True)
    return meta
