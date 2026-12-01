"""step4_features.py — build a per-pixel spectral / spatial feature stack.

Feature families (F ~= 40), all computed from the 245-band mosaic:
  * 12 principal components (PCA on the full 422-964 nm reflectance, fit on a
    360 k-pixel stratified sample)
  * 8 diagnostic raw bands (blue/green/red/red-edge/NIR/near-IR)
  * 14 spectral indices (greenness, red-edge, water, brightness/redness, ...)
  * 6 spatial texture / context layers (local contrast & mean of NIR/NDVI)
Output: cache/feats.f32 (F, H, W) float32 + cache/feats_meta.json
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
def fit_pca(nper=60000):
    X = []
    for s in R.STRIPS:
        a = np.load(os.path.join(R.CACHE, f"sample_{s}.npy"))[:, M.BANDS].astype(np.float32)
        scale = a[:, ::10]
        ok = (np.nanmax(scale, 1) > 0.01) & np.isfinite(a).all(1)
        a = a[ok]
        idx = np.random.default_rng(1).choice(len(a), min(nper, len(a)), replace=False)
        X.append(a[idx])
    X = np.concatenate(X)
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


IDX_NAMES = ["ndvi", "ndre", "ndre730", "cire", "reip", "pri", "psri", "wbi",
             "ndwi", "bright", "redness", "blueness", "slope", "curve"]
PC_NAMES = [f"pc{i+1:02d}" for i in range(12)]
TEX_NAMES = ["nir_std5", "ndvi_std5", "ndvi_mean15", "nir_mean15", "bright_std15", "edge"]
FEAT_NAMES = [f"b{w}" for w in BANDIAG] + IDX_NAMES + PC_NAMES + TEX_NAMES


def build():
    mu, comp = fit_pca()
    wl = M.WL
    mask = M.mask() > 0
    F = len(FEAT_NAMES)
    out = np.memmap(os.path.join(R.CACHE, "feats.f32"), dtype=np.float32,
                    mode="w+", shape=(F, M.H, M.W))
    m = M.cube()
    # index of each needed wavelength inside the mosaic band list
    need = sorted(set(BANDIAG + [500, 531, 570, 700, 720, 730, 740, 780, 900, 940, 710, 750, 800, 860, 470, 550, 660, 670, 680]))
    npos = {w: M.bidx(w) for w in need}
    pcpos = [12 + i for i in range(12)]           # position of PC layers inside FEAT_NAMES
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
        out[:, r0:r1] = np.where(ok, feats, 0)
        if (r0 // ROW) % 12 == 0:
            print(f"  rows {r0}/{M.H} {time.time()-t0:.0f}s", flush=True)
    out.flush()
    # ---------------- texture pass (needs neighbours) ----------------
    nir = np.asarray(out[3, :, :])           # b680? use dedicated fetch
    nir = np.asarray(out[BANDIAG.index(800), :, :])
    ndvi = np.asarray(out[F_DIAG + IDX_NAMES.index("ndvi"), :, :])
    bright = np.asarray(out[F_DIAG + IDX_NAMES.index("bright"), :, :])
    texbase = F_DIAG + len(IDX_NAMES) + 12
    nirm = ndi.uniform_filter(nir, 7); nir2 = ndi.uniform_filter(nir * nir, 7)
    out[texbase + 0] = np.sqrt(np.maximum(nir2 - nirm ** 2, 0))
    ndm = ndi.uniform_filter(ndvi, 7); nd2 = ndi.uniform_filter(ndvi * ndvi, 7)
    out[texbase + 1] = np.sqrt(np.maximum(nd2 - ndm ** 2, 0))
    out[texbase + 2] = ndi.uniform_filter(ndvi, 21)
    out[texbase + 3] = ndi.uniform_filter(nir, 21)
    bm = ndi.uniform_filter(bright, 21); b2 = ndi.uniform_filter(bright * bright, 21)
    out[texbase + 4] = np.sqrt(np.maximum(b2 - bm ** 2, 0))
    out[texbase + 5] = np.hypot(ndi.sobel(ndvi, 0), ndi.sobel(ndvi, 1))
    out[:, ~mask] = 0
    out.flush()
    json.dump(dict(names=FEAT_NAMES, bands=BANDIAG, idx=IDX_NAMES, F=F,
                   texbase=texbase), open(os.path.join(R.CACHE, "feats_meta.json"), "w"), indent=1)
    print("features done", F, time.time() - t0, flush=True)


if __name__ == "__main__":
    build()
