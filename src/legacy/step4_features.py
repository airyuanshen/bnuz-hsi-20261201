"""step4_features.py — build a per-pixel spectral / spatial / superpixel feature stack.

Feature families (v2 = 70 features; set BNUZ_FEAT_VER=v1 for original 40 features):
  [Original 40]
  *  8 diagnostic raw bands (470..860 nm)
  * 14 spectral indices (NDVI, NDRE, REIP, PRI, PSRI, WBI, NDWI, brightness, ...)
  * 12 principal components (PCA fit directly on the current mosaic)
  *  6 baseline spatial texture layers (7 px / 21 px std & mean + Sobel edge)

  [E2 Upgrade +30]
  *  6 red-tile vs rubber-track & material ratios (R535/R550, NIR/Red, dep680, ...)
  * 10 illumination-invariant spectral shape layers (4x L2-norm bands, 2x continuum-
       removal absorption depths, 4x narrowband 1st derivatives incl. red-edge slope)
  *  6 multi-scale canopy texture & self-shadow density layers (35 px std, 21 px range,
       25 px & 51 px local relative-dark shadow fractions -> separates tree vs grass)
  *  8 SLIC superpixel context layers (per-superpixel mean & std of NDVI/NIR/bright/PC1-3)

Output: cache/feats.f32 (F, H, W) float32 + cache/feats_meta.json + cache/slic.npy
"""
import json
import os
import time
import numpy as np
from scipy import ndimage as ndi

import rslib as R
import mosaic_io as M

BANDIAG = [470, 550, 660, 680, 710, 750, 800, 860]
F_DIAG = len(BANDIAG)


# ---------------------------------------------------------------- PCA fit
def fit_pca(nsamp=240000):
    """Fit PCA directly on valid pixels sampled from the current mosaic so PCA basis
    always matches the radiometric calibration of mosaic.f16."""
    m = M.cube()
    mask = M.mask() > 0
    rr, cc = np.nonzero(mask)
    rng = np.random.default_rng(1)
    sel = rng.choice(len(rr), min(nsamp, len(rr)), replace=False)
    sel.sort()
    rr_s, cc_s = rr[sel], cc[sel]
    X = np.empty((len(rr_s), M.B), dtype=np.float32)
    chunk = 16384
    for i in range(0, len(rr_s), chunk):
        j = min(len(rr_s), i + chunk)
        X[i:j] = np.asarray(m[:, rr_s[i:j], cc_s[i:j]], dtype=np.float32).T
    ok = (np.nanmax(X[:, ::10], 1) > 0.01) & np.isfinite(X).all(1)
    X = X[ok]
    mu = X.mean(0)
    Xc = X - mu
    cov = (Xc.T @ Xc) / max(1, len(X) - 1)
    w, V = np.linalg.eigh(cov)
    order = np.argsort(w)[::-1]
    w, V = w[order], V[:, order]
    evr = w / w.sum()
    print("PCA on", X.shape, "explained var:", np.cumsum(evr)[:20].round(3), flush=True)
    np.savez(os.path.join(R.CACHE, "pca.npz"), mu=mu, comp=V[:, :16], evr=evr,
             wl=np.array(M.WL))
    return mu, V[:, :16]


# ---------------------------------------------------------------- indices
def indices_from(B, wl):
    """B: dict wl-> (h,w) float32 arrays."""
    g = lambda w: B[w]
    eps = 1e-4
    R470, R500, R550, R670, R680, R700 = g(470), g(500), g(550), g(670), g(680), g(700)
    R710, R720, R740, R750, R780 = g(710), g(720), g(740), g(750), g(780)
    R800, R860, R900, R940 = g(800), g(860), g(900), g(940)
    I = {}
    I["ndvi"] = (R860 - R670) / (R860 + R670 + eps)
    I["ndre"] = (R860 - R720) / (R860 + R720 + eps)
    I["ndre730"] = (R860 - g(730)) / (R860 + g(730) + eps)
    I["cire"] = R780 / (R710 + eps) - 1.0
    I["reip"] = 700.0 + 40.0 * ((R670 + R780) / 2.0 - R700) / (R740 - R700 + eps)
    I["pri"] = (g(531) - g(570)) / (g(531) + g(570) + eps)
    I["psri"] = (R680 - R500) / (R750 + eps)
    I["wbi"] = R900 / (R940 + eps)
    I["ndwi"] = (R550 - R860) / (R550 + R860 + eps)
    I["bright"] = (R470 + R550 + R670 + R800 + R860) / 5.0
    I["redness"] = R670 / (R550 + eps)
    I["blueness"] = R470 / (R860 + eps)
    I["slope"] = (R860 - R470) / 390.0
    I["curve"] = (R470 + R860) / 2.0 - g(660)
    return I


def extra_spectral_from(B, sub, wl, red_mask, re_mask):
    """Compute E2 illumination-invariant shape & red-tile/rubber discriminative ratios."""
    g = lambda w: B[w]
    eps = 1e-4
    R470, R520, R535, R550 = g(470), g(520), g(535), g(550)
    R650, R660, R670, R680, R690, R700 = g(650), g(660), g(670), g(680), g(690), g(700)
    R720, R730, R780, R860 = g(720), g(730), g(780), g(860)

    # Full-spectrum L2 norm for brightness-invariant shape features
    l2 = np.sqrt(np.sum(sub * sub, axis=0) + 1e-6)
    # Linear continuum envelope between 470 nm and 860 nm
    cont550 = R470 + (R860 - R470) * ((550.0 - 470.0) / 390.0)
    cont670 = R470 + (R860 - R470) * ((670.0 - 470.0) / 390.0)

    E = {}
    # Material / red-tile vs rubber-track ratios (6)
    E["r535_550"] = np.clip(R535 / (R550 + eps), 0.0, 3.0)
    E["nir_red"] = np.clip(R860 / (R660 + eps), 0.0, 20.0)
    E["dep680"] = R780 - R680
    E["r470_660"] = np.clip(R470 / (R660 + eps), 0.0, 5.0)
    E["r700_660"] = np.clip(R700 / (R660 + eps), 0.0, 5.0)
    red_m = sub[red_mask].mean(axis=0)
    re_m = sub[re_mask].mean(axis=0)
    E["r650_780"] = np.clip(red_m / (re_m + eps), 0.0, 5.0)

    # Illumination-invariant shape + continuum removal + narrowband 1st derivatives (10)
    E["l2_470"] = R470 / l2
    E["l2_550"] = R550 / l2
    E["l2_670"] = R670 / l2
    E["l2_860"] = R860 / l2
    E["cr_550"] = np.clip(1.0 - R550 / np.maximum(cont550, 0.01), -2.0, 2.0)
    E["cr_670"] = np.clip(1.0 - R670 / np.maximum(cont670, 0.01), -2.0, 2.0)
    E["d1_535"] = (R550 - R520) / 30.0
    E["d1_670"] = (R690 - R650) / 40.0
    E["d1_715"] = (R730 - R700) / 30.0
    E["d1_750"] = (R780 - R720) / 60.0
    return E


IDX_NAMES = ["ndvi", "ndre", "ndre730", "cire", "reip", "pri", "psri", "wbi",
             "ndwi", "bright", "redness", "blueness", "slope", "curve"]
PC_NAMES = [f"pc{i+1:02d}" for i in range(12)]
TEX_NAMES = ["nir_std5", "ndvi_std5", "ndvi_mean15", "nir_mean15", "bright_std15", "edge"]

EXTRA_SPEC_NAMES = [
    "r535_550", "nir_red", "dep680", "r470_660", "r700_660", "r650_780",
    "l2_470", "l2_550", "l2_670", "l2_860", "cr_550", "cr_670",
    "d1_535", "d1_670", "d1_715", "d1_750",
]
EXTRA_TEX_NAMES = [
    "nir_std35", "ndvi_std35", "bright_std35", "nir_range21",
    "canopy_shd25", "canopy_shd51",
]
SP_NAMES = [
    "sp_ndvi_mean", "sp_ndvi_std", "sp_nir_std", "sp_bright_mean",
    "sp_bright_std", "sp_pc01_mean", "sp_pc02_mean", "sp_pc03_mean",
]


def compute_slic_and_sp_stats(out, feat_names, mask):
    """Run SLIC on (PC1..3, NDVI) and compute per-superpixel context mean & std layers."""
    from skimage.segmentation import slic as sk_slic
    chans = [np.asarray(out[feat_names.index(n)], dtype=np.float32) for n in ("pc01", "pc02", "pc03", "ndvi")]
    img = np.dstack(chans)
    img = np.nan_to_num(img)
    flat = img.reshape(-1, 4)
    img = (img - flat.mean(0)) / (flat.std(0) + 1e-6)
    t0 = time.time()
    seg = sk_slic(img, n_segments=90000, compactness=10.0, start_label=0,
                  channel_axis=-1, max_num_iter=8, enforce_connectivity=True, sigma=0).astype(np.int32)
    print(f"  SLIC {seg.max()+1} segments in {time.time()-t0:.1f}s", flush=True)
    np.save(os.path.join(R.CACHE, "slic.npy"), seg)

    n_sp = int(seg.max()) + 1
    seg_flat = seg.ravel()
    m_flat = mask.ravel().astype(np.float64)
    cnt = np.bincount(seg_flat, weights=m_flat, minlength=n_sp)
    denom = np.maximum(cnt, 1.0)

    def sp_mean_std(layer_name):
        arr = np.asarray(out[feat_names.index(layer_name)], dtype=np.float64).ravel()
        arr = np.nan_to_num(arr)
        s1 = np.bincount(seg_flat, weights=arr * m_flat, minlength=n_sp)
        s2 = np.bincount(seg_flat, weights=(arr * arr) * m_flat, minlength=n_sp)
        mu = s1 / denom
        sd = np.sqrt(np.maximum(s2 / denom - mu * mu, 0.0))
        return mu[seg].astype(np.float32), sd[seg].astype(np.float32)

    ndvi_m, ndvi_s = sp_mean_std("ndvi")
    _, nir_s = sp_mean_std("b860")
    brt_m, brt_s = sp_mean_std("bright")
    pc1_m, _ = sp_mean_std("pc01")
    pc2_m, _ = sp_mean_std("pc02")
    pc3_m, _ = sp_mean_std("pc03")
    return [ndvi_m, ndvi_s, nir_s, brt_m, brt_s, pc1_m, pc2_m, pc3_m]


def build():
    ver = os.environ.get("BNUZ_FEAT_VER", "v2").strip().lower()
    use_v2 = ver != "v1"
    feat_names = [f"b{w}" for w in BANDIAG] + IDX_NAMES + PC_NAMES + TEX_NAMES
    if use_v2:
        feat_names = feat_names + EXTRA_SPEC_NAMES + EXTRA_TEX_NAMES + SP_NAMES
    print(f"step4_features: BNUZ_FEAT_VER={ver} (F={len(feat_names)})", flush=True)

    mu, comp = fit_pca()
    wl = M.WL
    mask = M.mask() > 0
    F = len(feat_names)
    out = np.memmap(os.path.join(R.CACHE, "feats.f32"), dtype=np.float32,
                    mode="w+", shape=(F, M.H, M.W))
    m = M.cube()
    need = sorted(set(
        BANDIAG + [470, 500, 520, 531, 535, 550, 570, 650, 660, 670, 680, 690,
                   700, 710, 720, 730, 740, 750, 780, 800, 860, 900, 940]
    ))
    npos = {w: M.bidx(w) for w in need}
    red_mask = (wl > 650) & (wl < 700)
    re_mask = (wl > 720) & (wl < 780)
    texbase = F_DIAG + len(IDX_NAMES) + 12
    extra_spec_base = texbase + len(TEX_NAMES)

    t0 = time.time()
    ROW = 32
    for r0 in range(0, M.H, ROW):
        r1 = min(M.H, r0 + ROW)
        sub = np.asarray(m[:, r0:r1, :], dtype=np.float32)      # (245, h, W)
        ok = mask[r0:r1][None]
        B = {w: sub[npos[w]] for w in need}
        I = indices_from(B, wl)
        feats = np.zeros((F, r1 - r0, M.W), dtype=np.float32)
        for i, w in enumerate(BANDIAG):
            feats[i] = B[w]
        for i, name in enumerate(IDX_NAMES):
            feats[F_DIAG + i] = I[name]
        X = np.transpose(sub, (1, 2, 0)).reshape(-1, len(wl)) - mu
        pcs = (X @ comp).reshape(r1 - r0, M.W, comp.shape[1])
        for i in range(12):
            feats[F_DIAG + len(IDX_NAMES) + i] = pcs[:, :, i]
        if use_v2:
            E = extra_spectral_from(B, sub, wl, red_mask, re_mask)
            for i, name in enumerate(EXTRA_SPEC_NAMES):
                feats[extra_spec_base + i] = E[name]
        out[:, r0:r1] = np.where(ok, feats, 0)
        if (r0 // ROW) % 12 == 0:
            print(f"  rows {r0}/{M.H} {time.time()-t0:.0f}s", flush=True)
    out.flush()

    # ---------------- baseline texture pass (6 layers) ----------------
    nir = np.asarray(out[BANDIAG.index(800), :, :])
    ndvi = np.asarray(out[F_DIAG + IDX_NAMES.index("ndvi"), :, :])
    bright = np.asarray(out[F_DIAG + IDX_NAMES.index("bright"), :, :])
    nirm = ndi.uniform_filter(nir, 7); nir2 = ndi.uniform_filter(nir * nir, 7)
    out[texbase + 0] = np.sqrt(np.maximum(nir2 - nirm ** 2, 0))
    ndm = ndi.uniform_filter(ndvi, 7); nd2 = ndi.uniform_filter(ndvi * ndvi, 7)
    out[texbase + 1] = np.sqrt(np.maximum(nd2 - ndm ** 2, 0))
    out[texbase + 2] = ndi.uniform_filter(ndvi, 21)
    out[texbase + 3] = ndi.uniform_filter(nir, 21)
    bm = ndi.uniform_filter(bright, 21); b2 = ndi.uniform_filter(bright * bright, 21)
    out[texbase + 4] = np.sqrt(np.maximum(b2 - bm ** 2, 0))
    out[texbase + 5] = np.hypot(ndi.sobel(ndvi, 0), ndi.sobel(ndvi, 1))

    if use_v2:
        # ---------------- multi-scale canopy texture & shadow density (6 layers) ----
        et_base = extra_spec_base + len(EXTRA_SPEC_NAMES)
        nir_m35 = ndi.uniform_filter(nir, 35); nir_s35 = ndi.uniform_filter(nir * nir, 35)
        out[et_base + 0] = np.sqrt(np.maximum(nir_s35 - nir_m35 ** 2, 0))
        nd_m35 = ndi.uniform_filter(ndvi, 35); nd_s35 = ndi.uniform_filter(ndvi * ndvi, 35)
        out[et_base + 1] = np.sqrt(np.maximum(nd_s35 - nd_m35 ** 2, 0))
        br_m35 = ndi.uniform_filter(bright, 35); br_s35 = ndi.uniform_filter(bright * bright, 35)
        out[et_base + 2] = np.sqrt(np.maximum(br_s35 - br_m35 ** 2, 0))
        # Fast 21x21 range via separable max/min filters
        out[et_base + 3] = ndi.maximum_filter(nir, size=21) - ndi.minimum_filter(nir, size=21)
        # Local canopy self-shadow fraction: fraction of pixels locally darker than 72% of local mean
        bm25 = ndi.uniform_filter(bright, 25)
        dark25 = (mask & (bright < 0.72 * np.maximum(bm25, 0.04))).astype(np.float32)
        out[et_base + 4] = ndi.uniform_filter(dark25, 25)
        bm51 = ndi.uniform_filter(bright, 51)
        dark51 = (mask & (bright < 0.72 * np.maximum(bm51, 0.04))).astype(np.float32)
        out[et_base + 5] = ndi.uniform_filter(dark51, 51)

        # ---------------- SLIC superpixel context layers (8 layers) ----------------
        sp_base = et_base + len(EXTRA_TEX_NAMES)
        sp_layers = compute_slic_and_sp_stats(out, feat_names, mask)
        for i, arr in enumerate(sp_layers):
            out[sp_base + i] = arr

    out[:, ~mask] = 0
    out.flush()
    json.dump(dict(names=feat_names, bands=BANDIAG, idx=IDX_NAMES, F=F,
                   texbase=texbase, version=ver),
              open(os.path.join(R.CACHE, "feats_meta.json"), "w"), indent=1)
    print("features done", F, round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    build()
