"""step2_mosaic.py — assemble a north-up, nearest-neighbour mosaic of the 6 strips,
with optional cross-strip radiometric normalisation (BNUZ_RAD_NORM=1 default).

Design notes
------------
* The ortho-rectified strips are georeferenced in EPSG:4326 by their ENVI
  `map info` tag, and each strip sits rotated (~11 deg) inside its axis-aligned
  canvas, so the corners are nodata (reflectance == 0).
* Overlaps (~40 % side lap) are resolved with a distance-to-nodata priority:
  the strip whose pixel is furthest from its own swath edge wins.
* Radiometric normalisation (E1, enabled when BNUZ_RAD_NORM != "0"):
    1) High-pass column destriping (FPN): smooths tiny adjacent-column gain
       ripples without altering macroscopic terrain reflectance (clipped [0.97, 1.03]).
    2) Pseudo-Invariant Feature (PIF) robust linear regression on 40 % side-lap
       overlaps: anchors to the central strip (`raw_5232_rd_rf_or`) and propagates
       outward via iteratively reweighted least squares (Huber-like IRLS) per band,
       clipped to a in [0.85, 1.18], |b| <= 0.025 (falls back to gain-only if R^2 < 0.70).
    3) Quantitative QA: measures overlap RMSE / MRAE and seam discontinuity ratio
       before vs after normalisation -> work/cache/experiments/e1_radnorm.json.
* Resampling is NEAREST NEIGHBOUR on purpose to preserve spectral fidelity.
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


def robust_linear_fit(x, y, n_iter=6):
    """Huber-like IRLS for y = a * x + b with physical guardrails."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y) & (x > 1e-3) & (y > 1e-3)
    x, y = x[ok], y[ok]
    if len(x) < 200:
        return 1.0, 0.0, 0.0
    w = np.ones_like(x)
    a, b = 1.0, 0.0
    for _ in range(n_iter):
        sw = w.sum()
        if sw <= 1e-9:
            break
        mx = (w * x).sum() / sw
        my = (w * y).sum() / sw
        dx = x - mx
        dy = y - my
        varx = (w * dx * dx).sum()
        if varx <= 1e-12:
            a, b = float(my / max(mx, 1e-6)), 0.0
            break
        a = float((w * dx * dy).sum() / varx)
        b = float(my - a * mx)
        resid = y - (a * x + b)
        mad = float(np.median(np.abs(resid - np.median(resid)))) + 1e-5
        delta = 1.5 * 1.4826 * mad
        abs_r = np.abs(resid)
        w = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-9))
    pred = a * x + b
    ss_res = float(np.sum(w * (y - pred) ** 2))
    my = float(np.sum(w * y) / max(np.sum(w), 1e-9))
    ss_tot = float(np.sum(w * (y - my) ** 2)) + 1e-12
    r2 = max(0.0, 1.0 - ss_res / ss_tot)
    if r2 < 0.70:
        ratio = float(np.median(y / np.maximum(x, 1e-4)))
        a = float(np.clip(ratio, 0.85, 1.18))
        b = 0.0
    else:
        a = float(np.clip(a, 0.85, 1.18))
        b = float(np.clip(b, -0.025, 0.025))
    return a, b, r2


def compute_col_destripe(cubes, names, keep, valid_maps):
    """High-pass column FPN gain correction per strip and kept band."""
    gains = {}
    B = len(keep)
    for name in names:
        c = cubes[name]
        v = valid_maps[name]
        # Only use well-supported interior columns
        col_cnt = v.sum(axis=0)
        good_cols = col_cnt >= max(80, int(0.15 * c.lines))
        # Estimate broadband FPN from 5 representative bands to stay fast & low-noise,
        # then smooth along column axis with a 15-col median filter to extract high-pass ripple.
        probe_idx = [c.band_index(w) for w in (470, 550, 660, 750, 860)]
        sub = np.asarray(c.mm[probe_idx], dtype=np.float32)  # (5, L, S)
        broad = sub.mean(axis=0)
        col_sum = np.where(v, broad, 0.0).sum(axis=0)
        col_mean = np.where(good_cols, col_sum / np.maximum(col_cnt, 1), np.nan)
        # Fill missing edge columns via nearest valid
        idx_ok = np.where(np.isfinite(col_mean))[0]
        if len(idx_ok) > 20:
            filled = np.interp(np.arange(c.samples), idx_ok, col_mean[idx_ok])
            smooth = ndi.median_filter(filled, size=15, mode="nearest")
            g = np.where(smooth > 1e-3, filled / np.maximum(smooth, 1e-4), 1.0)
            g = np.clip(g, 0.97, 1.03).astype(np.float32)
            g[~good_cols] = 1.0
        else:
            g = np.ones(c.samples, dtype=np.float32)
        gains[name] = g
    return gains


def compute_pif_norm(cubes, names, keep, H, W, lon0, lat1, valid_maps, dist_maps, col_gains):
    """Fit per-strip, per-band linear radiometric alignment anchored on central strip."""
    B = len(keep)
    K = len(names)
    # Precompute mosaic-grid -> strip-grid coordinates for every strip
    lons = lon0 + (np.arange(W) + 0.5) * DLON
    lats = lat1 - (np.arange(H) + 0.5) * DLAT

    strip_sc, strip_sr, strip_in_mask, strip_dist_m = [], [], [], []
    for name in names:
        c = cubes[name]
        sc = np.round((lons - c.ul_lon) / c.dx - 0.5).astype(np.int64)
        sr = np.round((c.ul_lat - lats) / c.dy - 0.5).astype(np.int64)
        inx = (sc >= 0) & (sc < c.samples)
        iny = (sr >= 0) & (sr < c.lines)
        sc_c = np.clip(sc, 0, c.samples - 1)
        sr_c = np.clip(sr, 0, c.lines - 1)
        m = np.zeros((H, W), dtype=bool)
        dm = np.zeros((H, W), dtype=np.float32)
        if inx.any() and iny.any():
            r_ok = np.where(iny)[0]
            c_ok = np.where(inx)[0]
            m[np.ix_(r_ok, c_ok)] = valid_maps[name][np.ix_(sr_c[r_ok], sc_c[c_ok])]
            dm[np.ix_(r_ok, c_ok)] = dist_maps[name][np.ix_(sr_c[r_ok], sc_c[c_ok])]
        strip_sc.append(sc_c)
        strip_sr.append(sr_c)
        strip_in_mask.append(m)
        strip_dist_m.append(dm)

    # Anchor on central strip (raw_5232_rd_rf_or, index 2) and propagate outward
    anchor = 2
    order = [(2, 1), (1, 0), (2, 3), (3, 4), (4, 5)]
    A = np.ones((K, B), dtype=np.float32)
    Boff = np.zeros((K, B), dtype=np.float32)
    pair_stats = []
    rng = np.random.default_rng(42)

    for ref_k, mov_k in order:
        ov = strip_in_mask[ref_k] & strip_in_mask[mov_k] & (strip_dist_m[ref_k] > 20) & (strip_dist_m[mov_k] > 20)
        rr, cc = np.nonzero(ov)
        if len(rr) < 500:
            print(f"  PIF {names[mov_k]}->{names[ref_k]}: too few overlap pixels ({len(rr)}), skipping", flush=True)
            continue
        # Subsample candidate overlap pixels before full spectral read
        if len(rr) > 80000:
            sel = rng.choice(len(rr), 80000, replace=False)
            rr, cc = rr[sel], cc[sel]

        def sample_probe(k, rr_, cc_):
            c = cubes[names[k]]
            sr_ = strip_sr[k][rr_]
            sc_ = strip_sc[k][cc_]
            g = col_gains[names[k]][sc_]
            idx = [c.band_index(w) for w in (470, 550, 670, 860)]
            vals = np.stack([np.asarray(c.mm[b][sr_, sc_], dtype=np.float32) / g for b in idx], axis=0)
            return vals  # (4, N)

        p_ref = sample_probe(ref_k, rr, cc)
        p_mov = sample_probe(mov_k, rr, cc)
        # Apply already-computed alignment to ref_k
        ref_bidx = [int(np.argmin(np.abs(cubes[names[0]].wl[keep] - w))) for w in (470, 550, 670, 860)]
        for i, bi in enumerate(ref_bidx):
            p_ref[i] = A[ref_k, bi] * p_ref[i] + Boff[ref_k, bi]

        brt_r = p_ref.mean(0)
        brt_m = p_mov.mean(0)
        ndwi_r = (p_ref[1] - p_ref[3]) / (p_ref[1] + p_ref[3] + 1e-4)
        ndwi_m = (p_mov[1] - p_mov[3]) / (p_mov[1] + p_mov[3] + 1e-4)
        ratio = brt_r / np.maximum(brt_m, 1e-4)
        q05, q95 = np.percentile(ratio[np.isfinite(ratio)], [5, 95])
        # PIF mask: avoid shadow, water, specular bright roofs, and extreme mismatch/outliers
        pif = (
            (brt_r > 0.045) & (brt_r < 0.42) &
            (brt_m > 0.045) & (brt_m < 0.42) &
            (p_ref[3] > 0.05) & (p_mov[3] > 0.05) &
            (ndwi_r < 0.15) & (ndwi_m < 0.15) &
            (ratio >= q05) & (ratio <= q95)
        )
        rr_p, cc_p = rr[pif], cc[pif]
        if len(rr_p) > 25000:
            sel = rng.choice(len(rr_p), 25000, replace=False)
            rr_p, cc_p = rr_p[sel], cc_p[sel]

        c_ref = cubes[names[ref_k]]
        c_mov = cubes[names[mov_k]]
        # Filter out high-gradient edges (1-2 px ortho parallax) using 5x5 local std on NIR
        nir_b = c_ref.band_index(860)
        nir_ref = np.asarray(c_ref.mm[nir_b], dtype=np.float32)
        m_ref = ndi.uniform_filter(nir_ref, 5)
        s_ref = np.sqrt(np.maximum(ndi.uniform_filter(nir_ref * nir_ref, 5) - m_ref * m_ref, 0.0))
        sr_r0, sc_r0 = strip_sr[ref_k][rr_p], strip_sc[ref_k][cc_p]
        grad_vals = s_ref[sr_r0, sc_r0]
        g_thr = float(np.percentile(grad_vals, 55))
        flat_ok = grad_vals <= g_thr
        if flat_ok.sum() >= 1000:
            rr_p, cc_p = rr_p[flat_ok], cc_p[flat_ok]

        sr_r, sc_r = strip_sr[ref_k][rr_p], strip_sc[ref_k][cc_p]
        sr_m, sc_m = strip_sr[mov_k][rr_p], strip_sc[mov_k][cc_p]
        g_r = col_gains[names[ref_k]][sc_r]
        g_m = col_gains[names[mov_k]][sc_m]
        rad_mode = os.environ.get("BNUZ_RAD_MODE", "gain").strip().lower()

        rmse_before_list, rmse_after_list, mrae_before_list, mrae_after_list, r2_list = [], [], [], [], []
        raw_a = np.ones(B, dtype=np.float64)
        raw_b = np.zeros(B, dtype=np.float64)
        vr_cache = []
        for bi, b in enumerate(keep):
            vr = np.asarray(c_ref.mm[b][sr_r, sc_r], dtype=np.float32) / g_r
            vr = A[ref_k, bi] * vr + Boff[ref_k, bi]
            vm = np.asarray(c_mov.mm[b][sr_m, sc_m], dtype=np.float32) / g_m
            if rad_mode == "irls":
                a, bo, r2 = robust_linear_fit(vm, vr)
            else:
                # Zero-intercept symmetric median-ratio gain (immune to regression dilution)
                ok = np.isfinite(vr) & np.isfinite(vm) & (vr > 0.02) & (vm > 0.02)
                if ok.sum() >= 200:
                    a = float(np.clip(np.median(vr[ok] / vm[ok]), 0.88, 1.15))
                    corr = float(np.corrcoef(vm[ok], vr[ok])[0, 1]) if ok.sum() > 2 else 0.0
                    r2 = max(0.0, corr * corr)
                else:
                    a, r2 = 1.0, 0.0
                bo = 0.0
            raw_a[bi] = a
            raw_b[bi] = bo
            r2_list.append(r2)
            if bi % 8 == 0:
                vr_cache.append((bi, vr, vm))

        if rad_mode != "irls":
            # Smooth gain curve across wavelength axis so narrow absorption features are preserved
            raw_a = ndi.gaussian_filter1d(raw_a, sigma=5.0, mode="nearest")
            raw_a = np.clip(raw_a, 0.88, 1.15)
        A[mov_k] = raw_a.astype(np.float32)
        Boff[mov_k] = raw_b.astype(np.float32)
        for bi, vr, vm in vr_cache:
            vm_corr = A[mov_k, bi] * vm + Boff[mov_k, bi]
            rmse_before_list.append(float(np.sqrt(np.mean((vr - vm) ** 2))))
            rmse_after_list.append(float(np.sqrt(np.mean((vr - vm_corr) ** 2))))
            mrae_before_list.append(float(np.median(np.abs(vr - vm) / np.maximum(vr, 0.02))))
            mrae_after_list.append(float(np.median(np.abs(vr - vm_corr) / np.maximum(vr, 0.02))))

        st = dict(
            pair=f"{names[mov_k]} -> {names[ref_k]}",
            n_pif=int(len(rr_p)),
            mean_a=round(float(A[mov_k].mean()), 4),
            mean_b=round(float(Boff[mov_k].mean()), 5),
            mean_r2=round(float(np.mean(r2_list)), 4),
            rmse_before=round(float(np.mean(rmse_before_list)), 5),
            rmse_after=round(float(np.mean(rmse_after_list)), 5),
            rmse_drop_pct=round(100.0 * (1.0 - np.mean(rmse_after_list) / max(np.mean(rmse_before_list), 1e-9)), 2),
            mrae_before=round(float(np.mean(mrae_before_list)), 4),
            mrae_after=round(float(np.mean(mrae_after_list)), 4),
        )
        pair_stats.append(st)
        print(f"  PIF {st['pair']}: n={st['n_pif']} mean_a={st['mean_a']:.4f} mean_b={st['mean_b']:+.5f} "
              f"R2={st['mean_r2']:.3f} RMSE {st['rmse_before']:.4f}->{st['rmse_after']:.4f} (-{st['rmse_drop_pct']:.1f}%)",
              flush=True)

    return A, Boff, pair_stats


def eval_seam_ratio(arr_band, src):
    """Compute seam discontinuity ratio: median |diff| across seams / within strips."""
    valid = src >= 0
    # Horizontal neighbours
    v_h = valid[:, :-1] & valid[:, 1:]
    diff_h = np.abs(arr_band[:, 1:] - arr_band[:, :-1])
    seam_h = v_h & (src[:, :-1] != src[:, 1:])
    intra_h = v_h & (src[:, :-1] == src[:, 1:])
    # Vertical neighbours
    v_v = valid[:-1, :] & valid[1:, :]
    diff_v = np.abs(arr_band[1:, :] - arr_band[:-1, :])
    seam_v = v_v & (src[:-1, :] != src[1:, :])
    intra_v = v_v & (src[:-1, :] == src[1:, :])
    seam_vals = np.concatenate([diff_h[seam_h], diff_v[seam_v]])
    intra_vals = np.concatenate([diff_h[intra_h][::5], diff_v[intra_v][::5]])
    s_med = float(np.median(seam_vals)) if len(seam_vals) else 0.0
    i_med = float(np.median(intra_vals)) if len(intra_vals) else 1e-6
    return round(s_med / max(i_med, 1e-6), 4), round(s_med, 5), round(i_med, 5)


def build():
    t0 = time.time()
    rad_norm = os.environ.get("BNUZ_RAD_NORM", "0").strip() == "1"
    print(f"step2_mosaic: BNUZ_RAD_NORM={int(rad_norm)}", flush=True)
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
    valid_maps, dist_maps = {}, {}
    for k, (name, c) in enumerate(cubes.items()):
        t1 = time.time()
        wl_probe = [470, 550, 660, 800, 860]
        sub = c.read_bands(wl_probe)                       # (5, L, S)
        valid = np.isfinite(sub).all(0) & (sub.sum(0) > NODATA_EPS)
        dist = ndi.distance_transform_edt(valid).astype(np.float32)
        valid_maps[name] = valid
        dist_maps[name] = dist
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
        print(f"  A {name}: valid {valid.mean()*100:5.1f}%  dist max {dist.max():.0f}  {time.time()-t1:.1f}s", flush=True)

    mask = (src >= 0).astype(np.uint8)
    np.save(os.path.join(R.CACHE, "mosaic_mask.npy"), mask)
    np.save(os.path.join(R.CACHE, "mosaic_src.npy"), src)
    print(f"mosaic coverage {mask.mean()*100:.1f}%", flush=True)

    # --- band subset ------------------------------------------------------
    c0 = cubes[names[0]]
    keep = np.where((c0.wl >= 420) & (c0.wl <= 965))[0]
    B = len(keep)
    print(f"keeping {B} bands {c0.wl[keep[0]]:.0f}-{c0.wl[keep[-1]]:.0f} nm", flush=True)

    # --- optional radiometric normalisation (E1) --------------------------
    col_gains = {n: np.ones(cubes[n].samples, dtype=np.float32) for n in names}
    A = np.ones((len(names), B), dtype=np.float32)
    Boff = np.zeros((len(names), B), dtype=np.float32)
    pair_stats = []
    seam_before = {}
    if rad_norm:
        print("computing high-pass column FPN destriping ...", flush=True)
        col_gains = compute_col_destripe(cubes, names, keep, valid_maps)
        print("computing overlap PIF robust linear regression ...", flush=True)
        A, Boff, pair_stats = compute_pif_norm(cubes, names, keep, H, W, lon0, lat1,
                                               valid_maps, dist_maps, col_gains)
        # Measure seam metric before normalisation on 4 diagnostic wavelengths
        for w in (470, 550, 670, 860):
            bi = int(np.argmin(np.abs(c0.wl[keep] - w)))
            b_raw = int(keep[bi])
            raw_img = np.zeros((H, W), dtype=np.float32)
            for k, name in enumerate(names):
                c = cubes[name]
                rr_k, cc_k = np.where(src == k)
                if len(rr_k) == 0:
                    continue
                lons_k = lon0 + (cc_k + 0.5) * DLON
                lats_k = lat1 - (rr_k + 0.5) * DLAT
                sc_k = np.clip(np.round((lons_k - c.ul_lon) / c.dx - 0.5).astype(np.int64), 0, c.samples - 1)
                sr_k = np.clip(np.round((c.ul_lat - lats_k) / c.dy - 0.5).astype(np.int64), 0, c.lines - 1)
                raw_img[rr_k, cc_k] = np.asarray(c.mm[b_raw][sr_k, sc_k], dtype=np.float32)
            ratio_b, sm_b, in_b = eval_seam_ratio(raw_img, src)
            seam_before[str(w)] = dict(seam_ratio=ratio_b, seam_med=sm_b, intra_med=in_b)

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
            name = names[k]
            c = cubes[name]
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
            g_inv = (1.0 / col_gains[name][sc])[None, :]                 # (1, n)
            for b0 in range(0, B, BCHUNK):
                b1 = min(B, b0 + BCHUNK)
                bands = keep[b0:b1]
                vals = dense[np.asarray(bands)][:, sr - lo, sc]          # (b, n) float32
                if rad_norm:
                    vals = vals * g_inv
                    vals = vals * A[k, b0:b1, None] + Boff[k, b0:b1, None]
                    np.clip(vals, 0.0, 2.5, out=vals)
                out[b0:b1, sel_r, sel_c] = vals.astype(np.float16)
            del dense
        print(f"  B rows {r0}-{r1} ids {ids.tolist()} {time.time()-t0:.0f}s", flush=True)
        out.flush()

    seam_after = {}
    if rad_norm:
        for w in (470, 550, 670, 860):
            bi = int(np.argmin(np.abs(c0.wl[keep] - w)))
            img = np.asarray(out[bi], dtype=np.float32)
            ratio_a, sm_a, in_a = eval_seam_ratio(img, src)
            seam_after[str(w)] = dict(seam_ratio=ratio_a, seam_med=sm_a, intra_med=in_a)
            sb = seam_before[str(w)]["seam_ratio"]
            print(f"  seam @{w}nm: {sb:.4f} -> {ratio_a:.4f}", flush=True)
        exp_dir = os.path.join(R.CACHE, "experiments")
        os.makedirs(exp_dir, exist_ok=True)
        json.dump(dict(
            rad_norm=True,
            anchor_strip=names[2],
            pairs=pair_stats,
            seam_before=seam_before,
            seam_after=seam_after,
            elapsed_s=round(time.time() - t0, 2),
        ), open(os.path.join(exp_dir, "e1_radnorm.json"), "w"), indent=1)
    del out

    meta = dict(H=H, W=W, B=B, lon0=lon0, lat1=lat1, dlon=DLON, dlat=DLAT,
                res_m=GRID_RES_M, bands=keep.tolist(), wl=[float(c0.wl[b]) for b in keep],
                strips=names, extent=(lon0, lat0, lon0 + W * DLON, lat1),
                meters_per_deg=(METERS_PER_DEG_LON, METERS_PER_DEG_LAT),
                rad_norm=rad_norm)
    json.dump(meta, open(os.path.join(R.CACHE, "mosaic_meta.json"), "w"), indent=1)
    print("mosaic done", flush=True)


if __name__ == "__main__":
    build()
