"""step2_mosaic.py — assemble a north-up, nearest-neighbour mosaic of the 6 strips.

Design notes
------------
* The ortho-rectified strips are georeferenced in EPSG:4326 by their ENVI
  `map info` tag, and each strip sits rotated (~11 deg) inside its axis-aligned
  canvas, so the corners are nodata (reflectance == 0).
* Overlaps (~40 % side lap) are resolved with a distance-to-nodata priority:
  the strip whose pixel is furthest from its own swath edge wins.  This keeps
  geometric/radiometric quality high and removes hard seams.
* Resampling is NEAREST NEIGHBOUR on purpose: bilinear interpolation would mix
  the spectral signatures and destroy the radiometric fidelity that the whole
  classification rests on.
* Outputs (cache/):
    mosaic.f16        (B, H, W) float16, BSQ   reflectance mosaic
    mosaic_meta.json  grid geometry, kept band list, wavelength list
    mosaic_mask.npy   (H, W) uint8  1 = valid
    mosaic_src.npy    (H, W) int8   source strip index
"""
import json
import os
import time
import numpy as np
from scipy import ndimage as ndi

import rslib as R

GRID_RES_M = 0.364
LAT0 = 22.35325
METERS_PER_DEG_LAT = 110574.0
METERS_PER_DEG_LON = 111320.0 * np.cos(np.deg2rad(LAT0))
DLON = GRID_RES_M / METERS_PER_DEG_LON
DLAT = GRID_RES_M / METERS_PER_DEG_LAT
NODATA_EPS = 1e-3


def build():
    cubes = R.load_all()
    names = list(cubes)
    # --- union grid -------------------------------------------------------
    lon0 = min(c.bbox[0] for c in cubes.values())
    lat1 = max(c.bbox[3] for c in cubes.values())
    lon1 = max(c.bbox[2] for c in cubes.values())
    lat0 = min(c.bbox[1] for c in cubes.values())
    lon0 -= DLON; lat1 += DLAT
    W = int(np.ceil((lon1 - lon0) / DLON)); H = int(np.ceil((lat1 - lat0) / DLAT))
    print(f"grid {H}x{W} = {H*W/1e6:.2f} Mpx, {W*GRID_RES_M:.0f} m x {H*GRID_RES_M:.0f} m", flush=True)

    # --- pass A: per-strip validity + distance priority -------------------
    score = np.zeros((H, W), dtype=np.int16)
    src = np.full((H, W), -1, dtype=np.int8)
    for k, (name, c) in enumerate(cubes.items()):
        t0 = time.time()
        wl_probe = [470, 550, 660, 800, 860]
        sub = c.read_bands(wl_probe)                       # (5, L, S)
        valid = np.isfinite(sub).all(0) & (sub.sum(0) > NODATA_EPS)
        dist = ndi.distance_transform_edt(valid).astype(np.float32)
        # map strip grid -> mosaic grid (nearest neighbour)
        cols_strip = np.arange(W)
        lons = lon0 + (cols_strip + 0.5) * DLON
        sc = np.round((lons - c.ul_lon) / c.dx - 0.5).astype(np.int64)
        inx = (sc >= 0) & (sc < c.samples)
        rows_m = np.arange(H)
        lats = lat1 - (rows_m + 0.5) * DLAT
        sr = np.round((c.ul_lat - lats) / c.dy - 0.5).astype(np.int64)
        iny = (sr >= 0) & (sr < c.lines)
        if not (inx.any() and iny.any()):
            continue
        cols_ok = np.where(inx)[0]
        rows_ok = np.where(iny)[0]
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
        print(f"  A {name}: valid {valid.mean()*100:5.1f}%  dist max {dist.max():.0f}  {time.time()-t0:.1f}s", flush=True)

    mask = (src >= 0).astype(np.uint8)
    np.save(os.path.join(R.CACHE, "mosaic_mask.npy"), mask)
    np.save(os.path.join(R.CACHE, "mosaic_src.npy"), src)
    print(f"mosaic coverage {mask.mean()*100:.1f}%", flush=True)

    # --- band subset ------------------------------------------------------
    c0 = cubes[names[0]]
    keep = np.where((c0.wl >= 420) & (c0.wl <= 965))[0]
    B = len(keep)
    print(f"keeping {B} bands {c0.wl[keep[0]]:.0f}-{c0.wl[keep[-1]]:.0f} nm", flush=True)

    out = np.memmap(os.path.join(R.CACHE, "mosaic.f16"), dtype=np.float16, mode="w+", shape=(B, H, W))
    out[:] = 0

    # --- pass B: gather spectra ------------------------------------------
    ROWBLK, BCHUNK = 128, 64
    for r0 in range(0, H, ROWBLK):
        r1 = min(H, r0 + ROWBLK)
        ids, counts = np.unique(src[r0:r1], return_counts=True)
        for k in ids:
            if k < 0:
                continue
            c = cubes[names[k]]
            sel_r, sel_c = np.where(src[r0:r1] == k)
            sel_r = sel_r + r0
            lons = lon0 + (sel_c + 0.5) * DLON
            lats = lat1 - (sel_r + 0.5) * DLAT
            sc = np.round((lons - c.ul_lon) / c.dx - 0.5).astype(np.int64)
            sr = np.round((c.ul_lat - lats) / c.dy - 0.5).astype(np.int64)
            np.clip(sc, 0, c.samples - 1, out=sc); np.clip(sr, 0, c.lines - 1, out=sr)
            rm, rx = sr.min(), sr.max()
            lo = max(0, rm - 1); hi = min(c.lines, rx + 2)
            dense = np.asarray(c.mm[:, lo:hi, :], dtype=np.float32)      # (272, h, S)
            for b0 in range(0, B, BCHUNK):
                b1 = min(B, b0 + BCHUNK)
                bands = keep[b0:b1]
                vals = dense[np.asarray(bands)][:, sr - lo, sc].astype(np.float16)   # (b, n)
                out[b0:b1, sel_r, sel_c] = vals
            del dense
        print(f"  B rows {r0}-{r1} ids {ids.tolist()} {time.time()-t0:.0f}s", flush=True)
        out.flush()
    del out

    meta = dict(H=H, W=W, B=B, lon0=lon0, lat1=lat1, dlon=DLON, dlat=DLAT,
                res_m=GRID_RES_M, bands=keep.tolist(), wl=[float(c0.wl[b]) for b in keep],
                strips=names, extent=(lon0, lat0, lon0 + W * DLON, lat1),
                meters_per_deg=(METERS_PER_DEG_LON, METERS_PER_DEG_LAT))
    json.dump(meta, open(os.path.join(R.CACHE, "mosaic_meta.json"), "w"), indent=1)
    print("mosaic done", flush=True)


if __name__ == "__main__":
    build()
