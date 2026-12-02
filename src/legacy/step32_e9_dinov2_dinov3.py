"""step32_e9_dinov2_dinov3.py — Experiment E9: Visual Foundation Models (DINOv2 & DINOv3 SAT-493M)
cross-modal fusion with 245-band UAV hyperspectral features under strict 56-ROI 10-class LORO.

Models evaluated:
  1) DINOv2: timm `vit_base_patch14_reg4_dinov2.lvd142m` (RGB + CIR dual-view dense tokens -> 32-dim PCA)
  2) DINOv3 Aerial/Satellite: timm `vit_large_patch16_dinov3.sat493m` (pretrained on 493M 0.6m
     ortho imagery — exact scale match to 0.364m UAV! RGB + CIR dual-view dense tokens -> 40-dim PCA)

Evaluates:
  * Vision-only probes (`dinov2_only_mlp`, `dinov3_sat_only_mlp`) -> quantifies RGB/CIR VFM alone
  * Cross-modal fusion (HSI + DINOv2 / DINOv3-SAT) with RF, XGBoost GPU, and Residual MLP GPU
  * Saves dense full-scene PCA cubes (`dino_v2_pca32.f16`, `dino_v3_sat_pca40.f16`) for fast
    full-map inference in step24_final.py if selected!
"""
import json
import os
import time
from collections import Counter
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_sample_weight
import xgboost as xgb
import torch
import torch.nn as nn
import torch.nn.functional as F_nn
import timm

# Keep all HuggingFace downloads on E drive instead of C drive and silence exFAT symlink warnings
os.environ.setdefault("HF_HOME", r"E:\huggingface_cache")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import rslib as R
import mosaic_io as M
import step27_loro_gpu_suite as S27


def build_global_view(wls, mask):
    """Build globally stretched (H, W, 3) float32 [0, 1] view so tiles stay radiometrically consistent."""
    arr = M.read(wls)  # (3, H, W)
    out = np.zeros((M.H, M.W, 3), dtype=np.float32)
    for c in range(3):
        vals = arr[c][mask]
        lo, hi = np.percentile(vals, [2, 98])
        out[:, :, c] = np.clip((arr[c] - lo) / max(hi - lo, 1e-5), 0.0, 1.0)
        out[~mask, c] = 0.0
    return out


def extract_dense_vfm_pca(model_name, views_dict, mask, dev, pca_dims_per_view, cache_path):
    """Extract overlapped sliding-window dense patch tokens on GPU, blend seamlessly,
    and fit per-view PCA over valid scene pixels -> (sum_dims, H, W) float16 cube."""
    total_d = sum(pca_dims_per_view.values())
    if os.path.exists(cache_path):
        cube = np.memmap(cache_path, dtype=np.float16, mode="r", shape=(total_d, M.H, M.W))
        print(f"Reusing cached VFM dense features: {cache_path} {cube.shape}", flush=True)
        return np.asarray(cube, dtype=np.float32)

    t0 = time.time()
    print(f"\nLoading VFM backbone: {model_name} ...", flush=True)
    model = timm.create_model(model_name, pretrained=True, num_classes=0, dynamic_img_size=True).to(dev)
    model.eval()
    ps = model.patch_embed.patch_size[0]
    n_prefix = getattr(model, "num_prefix_tokens", 1)
    # Pick tile size divisible by patch_size (~512-518 px)
    tile = 518 if ps == 14 else 512
    stride = 392 if ps == 14 else 384
    gh = tile // ps
    gw = tile // ps
    print(f"  patch_size={ps}, prefix_tokens={n_prefix}, tile={tile}, stride={stride}, grid={gh}x{gw}", flush=True)

    # ImageNet mean/std used by timm DINOv2 / DINOv3
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    # Low-res feature grid covers full scene at 1/ps resolution (~165x202 -> tiny memory!)
    GH_full = int(np.ceil(M.H / ps))
    GW_full = int(np.ceil(M.W / ps))

    # Build tile top-left positions covering full image
    def tile_starts(L, t, s):
        pts = list(range(0, max(1, L - t + 1), s))
        if pts[-1] + t < L:
            pts.append(max(0, L - t))
        return pts

    r_starts = tile_starts(M.H, tile, stride)
    c_starts = tile_starts(M.W, tile, stride)

    # Smooth 2D cosine blending weight on patch grid (gh, gw) to eliminate tile borders
    wy = np.hanning(gh + 2)[1:-1].astype(np.float32)
    wx = np.hanning(gw + 2)[1:-1].astype(np.float32)
    w2d = np.outer(wy, wx) + 0.1  # (gh, gw)

    # Valid mask downsampled to patch grid
    mask_g = F_nn.interpolate(
        torch.from_numpy(mask.astype(np.float32))[None, None], size=(GH_full, GW_full), mode="area"
    )[0, 0].numpy() > 0.2

    out_cube = np.memmap(cache_path, dtype=np.float16, mode="w+", shape=(total_d, M.H, M.W))
    ch_offset = 0

    for vname, img_hwc in views_dict.items():
        k_pca = pca_dims_per_view[vname]
        tv = time.time()
        # Probe output dim once
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=(dev.type == "cuda")):
            dummy = torch.zeros((1, 3, tile, tile), device=dev)
            toks = model.forward_features(dummy)
            D = toks.shape[-1]

        acc = np.zeros((D, GH_full, GW_full), dtype=np.float32)
        wsum = np.zeros((GH_full, GW_full), dtype=np.float32)

        batch_imgs, batch_coords = [], []

        def flush_batch():
            if not batch_imgs:
                return
            x = torch.from_numpy(np.stack(batch_imgs)).permute(0, 3, 1, 2).to(dev, non_blocking=True)
            x = (x - mean) / std
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=(dev.type == "cuda")):
                toks = model.forward_features(x)[:, n_prefix:, :]  # (B, gh*gw, D)
            toks = toks.float().cpu().numpy().reshape(len(batch_imgs), gh, gw, D).transpose(0, 3, 1, 2)
            for idx_b, (r0, c0) in enumerate(batch_coords):
                gr0 = r0 // ps
                gc0 = c0 // ps
                gr1 = min(GH_full, gr0 + gh)
                gc1 = min(GW_full, gc0 + gw)
                dh, dw = gr1 - gr0, gc1 - gc0
                acc[:, gr0:gr1, gc0:gc1] += toks[idx_b, :, :dh, :dw] * w2d[:dh, :dw][None]
                wsum[gr0:gr1, gc0:gc1] += w2d[:dh, :dw]
            batch_imgs.clear()
            batch_coords.clear()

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
        flush_batch()

        acc /= np.maximum(wsum[None], 1e-6)  # (D, GH_full, GW_full)
        # Fit PCA on valid patch-grid tokens (fast, exact, low-variance)
        X_g = acc[:, mask_g].T  # (N_valid_grid, D)
        mu = X_g.mean(0, keepdims=True)
        Xc = X_g - mu
        # SVD via smaller dimension (D x D covariance)
        cov = (Xc.T @ Xc) / max(1, len(Xc) - 1)
        evals, evecs = np.linalg.eigh(cov)
        order = np.argsort(evals)[::-1]
        V = evecs[:, order[:k_pca]].astype(np.float32)
        evr = float(evals[order[:k_pca]].sum() / max(evals.sum(), 1e-9))

        # Project entire patch grid to k_pca channels, then bilinearly upsample to (H, W)
        proj_g = ((acc.reshape(D, -1).T - mu) @ V).T.reshape(k_pca, GH_full, GW_full)
        proj_hi = F_nn.interpolate(
            torch.from_numpy(proj_g)[None], size=(M.H, M.W), mode="bilinear", align_corners=False
        )[0].numpy()
        proj_hi[:, ~mask] = 0.0
        out_cube[ch_offset:ch_offset + k_pca] = proj_hi.astype(np.float16)
        ch_offset += k_pca
        print(f"  view={vname}: D={D} -> PCA {k_pca} (var={evr*100:.1f}%) in {time.time()-tv:.1f}s", flush=True)

    out_cube.flush()
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    print(f"Saved {cache_path} ({total_d}x{M.H}x{M.W}) in {time.time()-t0:.1f}s", flush=True)
    return np.asarray(out_cube, dtype=np.float32)


class ResMLP(nn.Module):
    def __init__(self, d_in, n_cls, hid=256):
        super().__init__()
        self.in_l = nn.Sequential(nn.Linear(d_in, hid), nn.LayerNorm(hid), nn.GELU())
        self.b1 = nn.Sequential(nn.Dropout(0.25), nn.Linear(hid, hid), nn.LayerNorm(hid), nn.GELU(),
                                nn.Dropout(0.25), nn.Linear(hid, hid), nn.LayerNorm(hid))
        self.b2 = nn.Sequential(nn.Dropout(0.25), nn.Linear(hid, hid), nn.LayerNorm(hid), nn.GELU(),
                                nn.Dropout(0.25), nn.Linear(hid, hid), nn.LayerNorm(hid))
        self.head = nn.Sequential(nn.Dropout(0.20), nn.Linear(hid, n_cls))

    def forward(self, x):
        h = self.in_l(x)
        h = F_nn.gelu(h + self.b1(h))
        h = F_nn.gelu(h + self.b2(h))
        return self.head(h)


def train_eval_mlp_fold(dev, Xtr, yy, Xte, n_cls, epochs=25, bs=512, seed=0):
    torch.manual_seed(seed)
    mu = Xtr.mean(0, keepdims=True); sd = Xtr.std(0, keepdims=True) + 1e-6
    T_tr = torch.from_numpy(((Xtr - mu) / sd).astype(np.float32)).to(dev)
    T_te = torch.from_numpy(((Xte - mu) / sd).astype(np.float32)).to(dev)
    Y_tr = torch.from_numpy(yy.astype(np.int64)).to(dev)

    counts = np.bincount(yy, minlength=n_cls).astype(np.float32)
    cw = np.where(counts > 0, (counts.max() / np.maximum(counts, 1.0)) ** 0.5, 0.0)
    lossf = nn.CrossEntropyLoss(weight=torch.from_numpy(cw).to(dev), label_smoothing=0.04)

    net = ResMLP(Xtr.shape[1], n_cls, hid=256).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n = len(yy)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            xb = T_tr[idx] + 0.04 * torch.randn((len(idx), T_tr.shape[1]), device=dev)
            opt.zero_grad(set_to_none=True)
            loss = lossf(net(xb), Y_tr[idx])
            loss.backward()
            opt.step()
        sched.step()
    net.eval()
    with torch.no_grad():
        probs = torch.softmax(net(T_te), dim=1).cpu().numpy()
    return probs


def main():
    t_all = time.time()
    dev = R.get_torch_device()
    mask = M.mask() > 0

    d = np.load(os.path.join(R.CACHE, "ds.npz"))
    Xva, yva, roiva, rva, cva = d["Xva"], d["yva"], d["roiva"], d["rva"], d["cva"]
    meta = json.load(open(os.path.join(R.CACHE, "ds_meta.json")))
    feat_names = meta["feat_names"]
    nosp_idx = [i for i, n in enumerate(feat_names) if not n.startswith("sp_")]

    rois = [(r["id"], r["cls"]) for r in meta["rois"]]
    cnt = Counter(c for _, c in rois)
    ids = [i for i, c in rois if cnt[c] >= 2]
    eval_mask = np.isin(roiva, ids)
    m39 = roiva <= 39

    print("Building global RGB & CIR views from mosaic.f16 ...", flush=True)
    views = dict(
        rgb=build_global_view([660, 550, 470], mask),
        cir=build_global_view([860, 660, 550], mask),
    )

    # 1. Extract DINOv2 (RGB + CIR -> 16+16 = 32 dims)
    v2_cube = extract_dense_vfm_pca(
        "vit_base_patch14_reg4_dinov2.lvd142m", views, mask, dev,
        dict(rgb=16, cir=16), os.path.join(R.CACHE, "dino_v2_pca32.f16")
    )
    Xv2 = v2_cube[:, rva, cva].T.astype(np.float32)  # (N_val, 32)
    del v2_cube

    # 2. Extract DINOv3 SAT-493M (0.6m aerial pretrained! RGB 24 + CIR 16 = 40 dims)
    v3_cube = extract_dense_vfm_pca(
        "vit_large_patch16_dinov3.sat493m", views, mask, dev,
        dict(rgb=24, cir=16), os.path.join(R.CACHE, "dino_v3_sat_pca40.f16")
    )
    Xv3 = v3_cube[:, rva, cva].T.astype(np.float32)  # (N_val, 40)
    Xv3_rgb = Xv3[:, :24]
    del v3_cube

    print(f"\nRunning 56-ROI 10-class LORO for DINOv2 & DINOv3 SAT-493M (device={dev}) ...", flush=True)
    results = {}
    oof = {}

    def run_loro(tag, X_mat, kind):
        t0 = time.time()
        P = np.zeros((len(yva), 10), dtype=np.float32)
        for fi, r in enumerate(ids):
            m_tr = np.isin(roiva, [x for x in ids if x != r])
            m_te = roiva == r
            Xtr, ytr = X_mat[m_tr], yva[m_tr]
            cls = np.unique(ytr)
            idx_map = {int(c): i for i, c in enumerate(cls)}
            yy = np.array([idx_map[int(c)] for c in ytr], dtype=np.int64)
            if kind == "mlp":
                sub = S27.balanced_cap_indices(yy, cap_per_cls=1800, seed=fi)
                pr = train_eval_mlp_fold(dev, Xtr[sub], yy[sub], X_mat[m_te], len(cls), epochs=25, seed=fi)
            elif kind == "rf":
                mdl = RandomForestClassifier(
                    n_estimators=350, n_jobs=-1, min_samples_leaf=2,
                    class_weight="balanced_subsample", random_state=0)
                mdl.fit(Xtr, yy)
                pr = mdl.predict_proba(X_mat[m_te])
            elif kind == "xgb":
                sw = np.power(compute_sample_weight("balanced", yy), 0.5)
                mdl = xgb.XGBClassifier(**R.xgb_params(
                    n_estimators=250, max_depth=5, learning_rate=0.08, max_bin=128,
                    subsample=0.80, colsample_bytree=0.35, colsample_bylevel=0.65,
                    min_child_weight=5, reg_lambda=5.0, reg_alpha=0.5,
                    objective="multi:softprob", num_class=len(cls), random_state=0, verbosity=0))
                mdl.fit(Xtr, yy, sample_weight=sw)
                pr = R.xgb_predict_proba(mdl, X_mat[m_te])
            full = np.zeros((m_te.sum(), 10), dtype=np.float32)
            for j, c in enumerate(cls):
                full[:, int(c) - 1] = pr[:, j]
            P[m_te] = full
        secs = round(time.time() - t0, 1)
        oof[tag] = P
        r56 = S27.eval_from_proba(yva, P, eval_mask)
        r39 = S27.eval_from_proba(yva, P, m39)
        r56["seconds"] = secs
        results[tag] = dict(all56=r56, orig39=r39, seconds=secs)
        S27.print_result(tag + " [56]", r56, secs)
        print(f"   [orig39] OA={r39['OA']*100:.2f}% kappa={r39['kappa']:.3f} macroF1={r39['macro_f1']:.3f}", flush=True)

    # Pure VFM baselines (no HSI 245-band features)
    run_loro("dinov2_only_mlp", Xv2, "mlp")
    run_loro("dinov3_sat_rgb_mlp", Xv3_rgb, "mlp")
    run_loro("dinov3_sat_only_mlp", Xv3, "mlp")

    # Cross-modal HSI + DINOv2 fusion
    X_hsi_v2_70 = np.hstack([Xva, Xv2])
    X_hsi_v2_62 = np.hstack([Xva[:, nosp_idx], Xv2])
    run_loro("hsi_dinov2_mlp", X_hsi_v2_70, "mlp")
    run_loro("hsi_dinov2_rf", X_hsi_v2_70, "rf")
    run_loro("hsi_dinov2_xgb", X_hsi_v2_62, "xgb")

    # Cross-modal HSI + DINOv3 SAT-493M fusion
    X_hsi_v3_70 = np.hstack([Xva, Xv3])
    X_hsi_v3_62 = np.hstack([Xva[:, nosp_idx], Xv3])
    run_loro("hsi_dinov3sat_mlp", X_hsi_v3_70, "mlp")
    run_loro("hsi_dinov3sat_rf", X_hsi_v3_70, "rf")
    run_loro("hsi_dinov3sat_xgb", X_hsi_v3_62, "xgb")

    exp_dir = os.path.join(R.CACHE, "experiments")
    out_json = os.path.join(exp_dir, "e9_dino_fusion.json")
    json.dump(dict(total_seconds=round(time.time() - t_all, 1), results=results),
              open(out_json, "w"), indent=1)
    np.savez_compressed(os.path.join(exp_dir, "e9_dino_oof.npz"),
                        yva=yva, roiva=roiva, eval_mask=eval_mask, **oof)
    print(f"\nSaved {out_json} (total {time.time()-t_all:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
