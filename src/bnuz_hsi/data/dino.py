"""Dense sliding-window Visual Foundation Model (DINOv2 / DINOv3 SAT-493M) feature extraction."""
import os
import time
from typing import Dict, Sequence
import numpy as np
import torch
import torch.nn.functional as F_nn

from bnuz_hsi.config import CACHE_DIR
from bnuz_hsi.data.envi import MosaicStore
from bnuz_hsi.device import get_torch_device
from bnuz_hsi.progress import pbar

VFM_PRESETS = {
    "dinov2": dict(
        model_name="vit_base_patch14_reg4_dinov2.lvd142m",
        pca_dims={"rgb": 16, "cir": 16},
        cache_file="dino_v2_pca32.f16",
    ),
    "dinov3_sat": dict(
        model_name="vit_large_patch16_dinov3.sat493m",
        pca_dims={"rgb": 24, "cir": 16},
        cache_file="dino_v3_sat_pca40.f16",
    ),
}


def build_global_view(store: MosaicStore, wls: Sequence[float], mask: np.ndarray) -> np.ndarray:
    """Build globally 2%-98% stretched (H, W, 3) float32 [0, 1] composite view."""
    arr = store.read_wavelengths(wls)
    out = np.zeros((store.H, store.W, 3), dtype=np.float32)
    for c in range(3):
        vals = arr[c][mask]
        lo, hi = np.percentile(vals, [2, 98])
        out[:, :, c] = np.clip((arr[c] - lo) / max(hi - lo, 1e-5), 0.0, 1.0)
        out[~mask, c] = 0.0
    return out


def extract_vfm_cube(
    preset_key: str,
    store: MosaicStore = None,
    force_rebuild: bool = False,
) -> str:
    """Extract overlapped cosine-blended dense VFM tokens + per-view PCA -> cached float16 cube."""
    import timm

    cfg = VFM_PRESETS[preset_key]
    store = store or MosaicStore(CACHE_DIR)
    cache_path = os.path.join(store.cache_dir, cfg["cache_file"])
    pca_dims: Dict[str, int] = cfg["pca_dims"]
    total_d = sum(pca_dims.values())

    if (not force_rebuild) and os.path.exists(cache_path):
        print(f"Reusing cached VFM cube: {cache_path} ({total_d}x{store.H}x{store.W})", flush=True)
        return cache_path

    t0 = time.time()
    dev = get_torch_device()
    mask = store.mask()
    views = {
        "rgb": build_global_view(store, [660, 550, 470], mask),
        "cir": build_global_view(store, [860, 660, 550], mask),
    }

    print(f"Loading VFM backbone: {cfg['model_name']} on {dev} ...", flush=True)
    model = timm.create_model(cfg["model_name"], pretrained=True, num_classes=0, dynamic_img_size=True).to(dev)
    model.eval()
    ps = model.patch_embed.patch_size[0]
    n_prefix = getattr(model, "num_prefix_tokens", 1)
    tile = 518 if ps == 14 else 512
    stride = 392 if ps == 14 else 384
    gh, gw = tile // ps, tile // ps

    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    GH_full = int(np.ceil(store.H / ps))
    GW_full = int(np.ceil(store.W / ps))

    def tile_starts(L: int, t: int, s: int):
        pts = list(range(0, max(1, L - t + 1), s))
        if pts[-1] + t < L:
            pts.append(max(0, L - t))
        return pts

    r_starts = tile_starts(store.H, tile, stride)
    c_starts = tile_starts(store.W, tile, stride)
    w2d = np.outer(np.hanning(gh + 2)[1:-1], np.hanning(gw + 2)[1:-1]).astype(np.float32) + 0.1
    mask_g = F_nn.interpolate(
        torch.from_numpy(mask.astype(np.float32))[None, None], size=(GH_full, GW_full), mode="area"
    )[0, 0].numpy() > 0.2

    out_cube = np.memmap(cache_path, dtype=np.float16, mode="w+", shape=(total_d, store.H, store.W))
    ch_offset = 0

    for vname, k_pca in pca_dims.items():
        img_hwc = views[vname]
        tv = time.time()
        with torch.inference_mode(), torch.amp.autocast("cuda", enabled=(dev.type == "cuda")):
            D = model.forward_features(torch.zeros((1, 3, tile, tile), device=dev)).shape[-1]

        acc = np.zeros((D, GH_full, GW_full), dtype=np.float32)
        wsum = np.zeros((GH_full, GW_full), dtype=np.float32)
        batch_imgs, batch_coords = [], []

        def flush_batch():
            if not batch_imgs:
                return
            x = torch.from_numpy(np.stack(batch_imgs)).permute(0, 3, 1, 2).to(dev, non_blocking=True)
            x = (x - mean) / std
            with torch.inference_mode(), torch.amp.autocast("cuda", enabled=(dev.type == "cuda")):
                toks = model.forward_features(x)[:, n_prefix:, :]
            toks = toks.float().cpu().numpy().reshape(len(batch_imgs), gh, gw, D).transpose(0, 3, 1, 2)
            for idx_b, (r0, c0) in enumerate(batch_coords):
                gr0, gc0 = r0 // ps, c0 // ps
                gr1, gc1 = min(GH_full, gr0 + gh), min(GW_full, gc0 + gw)
                dh, dw = gr1 - gr0, gc1 - gc0
                acc[:, gr0:gr1, gc0:gc1] += toks[idx_b, :, :dh, :dw] * w2d[:dh, :dw][None]
                wsum[gr0:gr1, gc0:gc1] += w2d[:dh, :dw]
            batch_imgs.clear()
            batch_coords.clear()

        total_tiles = len(r_starts) * len(c_starts)
        with pbar(total=total_tiles, desc=f"  [{preset_key}:{vname}]", unit="tile") as bar:
            for r0 in r_starts:
                for c0 in c_starts:
                    patch = img_hwc[r0:r0 + tile, c0:c0 + tile]
                    if patch.shape[0] < tile or patch.shape[1] < tile:
                        pad = np.zeros((tile, tile, 3), dtype=np.float32)
                        pad[:patch.shape[0], :patch.shape[1]] = patch
                        patch = pad
                    batch_imgs.append(patch)
                    batch_coords.append((r0, c0))
                    if len(batch_imgs) >= 4:
                        flush_batch()
                        bar.update(4)
            rem = len(batch_imgs)
            flush_batch()
            if rem:
                bar.update(rem)

        acc /= np.maximum(wsum[None], 1e-6)
        X_g = acc[:, mask_g].T
        mu = X_g.mean(0, keepdims=True)
        Xc = X_g - mu
        cov = (Xc.T @ Xc) / max(1, len(Xc) - 1)
        evals, evecs = np.linalg.eigh(cov)
        order = np.argsort(evals)[::-1]
        V = evecs[:, order[:k_pca]].astype(np.float32)
        evr = float(evals[order[:k_pca]].sum() / max(evals.sum(), 1e-9))

        proj_g = ((acc.reshape(D, -1).T - mu) @ V).T.reshape(k_pca, GH_full, GW_full)
        proj_hi = F_nn.interpolate(
            torch.from_numpy(proj_g)[None], size=(store.H, store.W), mode="bilinear", align_corners=False
        )[0].numpy()
        proj_hi[:, ~mask] = 0.0
        out_cube[ch_offset:ch_offset + k_pca] = proj_hi.astype(np.float16)
        ch_offset += k_pca
        print(f"  [{preset_key}] view={vname}: D={D} -> PCA {k_pca} (var={evr*100:.1f}%) in {time.time()-tv:.1f}s", flush=True)

    out_cube.flush()
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    print(f"Saved VFM cube -> {cache_path} ({total_d}x{store.H}x{store.W}) in {time.time()-t0:.1f}s", flush=True)
    return cache_path
