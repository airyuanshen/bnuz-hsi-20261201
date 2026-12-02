"""70-dimensional spectral, physical-shape, multi-scale canopy texture, and SLIC superpixel feature stack."""
import json
import os
import time
import numpy as np
from scipy import ndimage as ndi

from bnuz_hsi.config import CACHE_DIR
from bnuz_hsi.data.envi import MosaicStore
from bnuz_hsi.progress import pbar

BANDIAG = [470, 550, 660, 680, 710, 750, 800, 860]
IDX_NAMES = [
    "ndvi", "ndre", "ndre730", "cire", "reip", "pri", "psri", "wbi",
    "ndwi", "bright", "redness", "blueness", "slope", "curve",
]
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


def _fit_pca(store: MosaicStore, nsamp: int = 240000):
    m = store.cube()
    mask = store.mask()
    rr, cc = np.nonzero(mask)
    rng = np.random.default_rng(1)
    sel = np.sort(rng.choice(len(rr), min(nsamp, len(rr)), replace=False))
    rr_s, cc_s = rr[sel], cc[sel]
    X = np.empty((len(rr_s), store.B), dtype=np.float32)
    for i in range(0, len(rr_s), 16384):
        j = min(len(rr_s), i + 16384)
        X[i:j] = np.asarray(m[:, rr_s[i:j], cc_s[i:j]], dtype=np.float32).T
    X = X[(np.nanmax(X[:, ::10], 1) > 0.01) & np.isfinite(X).all(1)]
    mu = X.mean(0)
    Xc = X - mu
    w, V = np.linalg.eigh((Xc.T @ Xc) / max(1, len(X) - 1))
    order = np.argsort(w)[::-1]
    w, V = w[order], V[:, order]
    evr = w / w.sum()
    np.savez(os.path.join(store.cache_dir, "pca.npz"), mu=mu, comp=V[:, :16], evr=evr, wl=store.wl)
    return mu, V[:, :16]


def build_features(store: MosaicStore = None) -> dict:
    """Compute the 70-layer feature cube (`feats.f32`) and SLIC superpixel partition (`slic.npy`)."""
    from skimage.segmentation import slic as sk_slic

    t0 = time.time()
    store = store or MosaicStore(CACHE_DIR)
    feat_names = (
        [f"b{w}" for w in BANDIAG] + IDX_NAMES + PC_NAMES + TEX_NAMES
        + EXTRA_SPEC_NAMES + EXTRA_TEX_NAMES + SP_NAMES
    )
    F = len(feat_names)
    mu, comp = _fit_pca(store)
    wl = store.wl
    mask = store.mask()
    m = store.cube()
    out = np.memmap(os.path.join(store.cache_dir, "feats.f32"), dtype=np.float32,
                    mode="w+", shape=(F, store.H, store.W))

    need = sorted(set(
        BANDIAG + [470, 500, 520, 531, 535, 550, 570, 650, 660, 670, 680, 690,
                   700, 710, 720, 730, 740, 750, 780, 800, 860, 900, 940]
    ))
    npos = {w: store.bidx(w) for w in need}
    red_mask = (wl > 650) & (wl < 700)
    re_mask = (wl > 720) & (wl < 780)
    f_diag = len(BANDIAG)
    texbase = f_diag + len(IDX_NAMES) + 12
    extra_spec_base = texbase + len(TEX_NAMES)
    eps = 1e-4

    for r0 in pbar(range(0, store.H, 32), desc="[features] spectral+PCA", unit="blk"):
        r1 = min(store.H, r0 + 32)
        sub = np.asarray(m[:, r0:r1, :], dtype=np.float32)
        ok = mask[r0:r1][None]
        B = {w: sub[npos[w]] for w in need}
        g = lambda w: B[w]
        R470, R500, R520, R535, R550 = g(470), g(500), g(520), g(535), g(550)
        R650, R660, R670, R680, R690, R700 = g(650), g(660), g(670), g(680), g(690), g(700)
        R710, R720, R730, R740, R750, R780 = g(710), g(720), g(730), g(740), g(750), g(780)
        R800, R860, R900, R940 = g(800), g(860), g(900), g(940)

        feats = np.zeros((F, r1 - r0, store.W), dtype=np.float32)
        for i, w in enumerate(BANDIAG):
            feats[i] = B[w]

        I = {
            "ndvi": (R860 - R670) / (R860 + R670 + eps),
            "ndre": (R860 - R720) / (R860 + R720 + eps),
            "ndre730": (R860 - R730) / (R860 + R730 + eps),
            "cire": R780 / (R710 + eps) - 1.0,
            "reip": 700.0 + 40.0 * ((R670 + R780) / 2.0 - R700) / (R740 - R700 + eps),
            "pri": (g(531) - g(570)) / (g(531) + g(570) + eps),
            "psri": (R680 - R500) / (R750 + eps),
            "wbi": R900 / (R940 + eps),
            "ndwi": (R550 - R860) / (R550 + R860 + eps),
            "bright": (R470 + R550 + R670 + R800 + R860) / 5.0,
            "redness": R670 / (R550 + eps),
            "blueness": R470 / (R860 + eps),
            "slope": (R860 - R470) / 390.0,
            "curve": (R470 + R860) / 2.0 - R660,
        }
        for i, name in enumerate(IDX_NAMES):
            feats[f_diag + i] = I[name]

        pcs = ((np.transpose(sub, (1, 2, 0)).reshape(-1, len(wl)) - mu) @ comp).reshape(r1 - r0, store.W, comp.shape[1])
        for i in range(12):
            feats[f_diag + len(IDX_NAMES) + i] = pcs[:, :, i]

        l2 = np.sqrt(np.sum(sub * sub, axis=0) + 1e-6)
        cont550 = R470 + (R860 - R470) * ((550.0 - 470.0) / 390.0)
        cont670 = R470 + (R860 - R470) * ((670.0 - 470.0) / 390.0)
        E = {
            "r535_550": np.clip(R535 / (R550 + eps), 0.0, 3.0),
            "nir_red": np.clip(R860 / (R660 + eps), 0.0, 20.0),
            "dep680": R780 - R680,
            "r470_660": np.clip(R470 / (R660 + eps), 0.0, 5.0),
            "r700_660": np.clip(R700 / (R660 + eps), 0.0, 5.0),
            "r650_780": np.clip(sub[red_mask].mean(axis=0) / (sub[re_mask].mean(axis=0) + eps), 0.0, 5.0),
            "l2_470": R470 / l2, "l2_550": R550 / l2, "l2_670": R670 / l2, "l2_860": R860 / l2,
            "cr_550": np.clip(1.0 - R550 / np.maximum(cont550, 0.01), -2.0, 2.0),
            "cr_670": np.clip(1.0 - R670 / np.maximum(cont670, 0.01), -2.0, 2.0),
            "d1_535": (R550 - R520) / 30.0, "d1_670": (R690 - R650) / 40.0,
            "d1_715": (R730 - R700) / 30.0, "d1_750": (R780 - R720) / 60.0,
        }
        for i, name in enumerate(EXTRA_SPEC_NAMES):
            feats[extra_spec_base + i] = E[name]
        out[:, r0:r1] = np.where(ok, feats, 0.0)
    out.flush()

    nir = np.asarray(out[BANDIAG.index(800)])
    ndvi = np.asarray(out[f_diag + IDX_NAMES.index("ndvi")])
    bright = np.asarray(out[f_diag + IDX_NAMES.index("bright")])

    def _std(a, k):
        m1 = ndi.uniform_filter(a, k)
        return np.sqrt(np.maximum(ndi.uniform_filter(a * a, k) - m1 * m1, 0.0))

    out[texbase + 0] = _std(nir, 7)
    out[texbase + 1] = _std(ndvi, 7)
    out[texbase + 2] = ndi.uniform_filter(ndvi, 21)
    out[texbase + 3] = ndi.uniform_filter(nir, 21)
    out[texbase + 4] = _std(bright, 21)
    out[texbase + 5] = np.hypot(ndi.sobel(ndvi, 0), ndi.sobel(ndvi, 1))

    et_base = extra_spec_base + len(EXTRA_SPEC_NAMES)
    out[et_base + 0] = _std(nir, 35)
    out[et_base + 1] = _std(ndvi, 35)
    out[et_base + 2] = _std(bright, 35)
    out[et_base + 3] = ndi.maximum_filter(nir, size=21) - ndi.minimum_filter(nir, size=21)
    out[et_base + 4] = ndi.uniform_filter((mask & (bright < 0.72 * np.maximum(ndi.uniform_filter(bright, 25), 0.04))).astype(np.float32), 25)
    out[et_base + 5] = ndi.uniform_filter((mask & (bright < 0.72 * np.maximum(ndi.uniform_filter(bright, 51), 0.04))).astype(np.float32), 51)

    chans = [np.asarray(out[feat_names.index(n)], dtype=np.float32) for n in ("pc01", "pc02", "pc03", "ndvi")]
    img = np.nan_to_num(np.dstack(chans))
    flat = img.reshape(-1, 4)
    img = (img - flat.mean(0)) / (flat.std(0) + 1e-6)
    seg = sk_slic(img, n_segments=90000, compactness=10.0, start_label=0,
                  channel_axis=-1, max_num_iter=8, enforce_connectivity=True, sigma=0).astype(np.int32)
    np.save(os.path.join(store.cache_dir, "slic.npy"), seg)

    n_sp = int(seg.max()) + 1
    seg_flat, m_flat = seg.ravel(), mask.ravel().astype(np.float64)
    denom = np.maximum(np.bincount(seg_flat, weights=m_flat, minlength=n_sp), 1.0)

    def _sp_ms(lname):
        arr = np.nan_to_num(np.asarray(out[feat_names.index(lname)], dtype=np.float64).ravel())
        mu_s = np.bincount(seg_flat, weights=arr * m_flat, minlength=n_sp) / denom
        sd_s = np.sqrt(np.maximum(np.bincount(seg_flat, weights=(arr * arr) * m_flat, minlength=n_sp) / denom - mu_s * mu_s, 0.0))
        return mu_s[seg].astype(np.float32), sd_s[seg].astype(np.float32)

    ndvi_m, ndvi_s = _sp_ms("ndvi")
    _, nir_s = _sp_ms("b860")
    brt_m, brt_s = _sp_ms("bright")
    pc1_m, _ = _sp_ms("pc01")
    pc2_m, _ = _sp_ms("pc02")
    pc3_m, _ = _sp_ms("pc03")
    sp_base = et_base + len(EXTRA_TEX_NAMES)
    for i, arr in enumerate([ndvi_m, ndvi_s, nir_s, brt_m, brt_s, pc1_m, pc2_m, pc3_m]):
        out[sp_base + i] = arr

    out[:, ~mask] = 0.0
    out.flush()
    meta = dict(names=feat_names, bands=BANDIAG, idx=IDX_NAMES, F=F, texbase=texbase, version="v2")
    json.dump(meta, open(os.path.join(store.cache_dir, "feats_meta.json"), "w"), indent=1)
    print(f"[features] built {F}-dim stack + {n_sp} SLIC segments in {time.time()-t0:.1f}s", flush=True)
    return meta
