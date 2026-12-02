"""Production training engine with GPU AMP, cached graph/feature slicing, and self-contained model bundles."""
from collections import Counter
import json
import os
import time
from typing import Dict, List, Optional, Tuple
import joblib
import numpy as np
import torch
import torch.nn as nn

from bnuz_hsi.config import CACHE_DIR, MODEL_DIR, PATCH_LAYERS_12
from bnuz_hsi.data.envi import MosaicStore
from bnuz_hsi.data.graph import build_or_load_superpixel_graph
from bnuz_hsi.device import get_torch_device
from bnuz_hsi.models.networks import CNN2D, MultiScaleSSRN, ResMLP, SuperpixelGAT
from bnuz_hsi.models.tabular import balanced_cap_indices, fit_catboost, fit_rf, fit_svm, fit_xgb
from bnuz_hsi.progress import pbar


def gather_patches_fast(rr: np.ndarray, cc: np.ndarray, arrs: List[np.ndarray], ps: int) -> np.ndarray:
    """Memory-efficient padded patch extraction in float16."""
    pad = ps // 2
    C = len(arrs)
    H, W = arrs[0].shape
    out = np.empty((len(rr), C, ps, ps), dtype=np.float16)
    order = np.argsort(rr, kind="stable")
    rr_s, cc_s = rr[order], cc[order]
    step = 2048
    for i in range(0, len(rr_s), step):
        j = min(len(rr_s), i + step)
        r0, r1 = int(rr_s[i]), int(rr_s[j - 1]) + 1
        lo, hi = max(0, r0 - pad), min(H, r1 + pad)
        blk = np.zeros((C, r1 - r0 + 2 * pad, W + 2 * pad), dtype=np.float32)
        for ci, a in enumerate(arrs):
            blk[ci, lo - (r0 - pad):hi - (r0 - pad), pad:W + pad] = a[lo:hi]
        for k in range(i, j):
            r_ = int(rr_s[k]) - r0
            c_ = int(cc_s[k])
            out[order[k]] = blk[:, r_:r_ + ps, c_:c_ + ps].astype(np.float16)
    return out


def train_patch_cnn(kind: str, rva: np.ndarray, cva: np.ndarray, yva_1based: np.ndarray,
                    feat_names: List[str], F: np.memmap, dev, epochs: int = 16, bs: int = 256) -> dict:
    ps = 29 if kind == "ms_ssrn" else 15
    layers = [l for l in PATCH_LAYERS_12 if l in feat_names]
    arrs = [np.asarray(F[feat_names.index(n)], dtype=np.float32) for n in layers]
    P = gather_patches_fast(rva, cva, arrs, ps=ps)
    yy = (yva_1based - 1).astype(np.int64)
    sub = balanced_cap_indices(yy, cap_per_cls=2200, seed=0)
    Ptr = P[sub].astype(np.float32)
    ytr = yy[sub]

    mu = Ptr.mean((0, 2, 3), dtype=np.float64, keepdims=True).astype(np.float32)
    sd = Ptr.std((0, 2, 3), dtype=np.float64, keepdims=True).astype(np.float32) + 1e-6
    T_tr = torch.from_numpy(((Ptr - mu) / sd).astype(np.float16)).to(dev)
    Y_tr = torch.from_numpy(ytr).to(dev)

    counts = np.bincount(ytr, minlength=10).astype(np.float32)
    cw = np.where(counts > 0, (counts.max() / np.maximum(counts, 1.0)) ** 0.5, 0.0)
    lossf = nn.CrossEntropyLoss(weight=torch.from_numpy(cw).to(dev), label_smoothing=0.03)

    torch.manual_seed(0)
    net = (MultiScaleSSRN(len(layers), 10) if kind == "ms_ssrn" else CNN2D(len(layers), 10)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda"))

    n = len(ytr)
    with pbar(range(epochs), desc=f"  [train:{kind}]", unit="ep") as bar:
        for _ in bar:
            net.train()
            perm = torch.randperm(n, device=dev)
            loss_sum, steps = 0.0, 0
            for i in range(0, n, bs):
                idx = perm[i:i + bs]
                xb = T_tr[idx].float()
                if torch.rand(1).item() < 0.5:
                    xb = torch.flip(xb, dims=[3])
                if torch.rand(1).item() < 0.5:
                    xb = torch.flip(xb, dims=[2])
                krot = int(torch.randint(0, 4, (1,)).item())
                if krot:
                    xb = torch.rot90(xb, krot, dims=[2, 3])
                xb = xb * (1.0 + 0.04 * torch.randn((len(idx), 1, 1, 1), device=dev))
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(dev.type == "cuda")):
                    loss = lossf(net(xb), Y_tr[idx])
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                loss_sum += float(loss.detach())
                steps += 1
            sched.step()
            bar.set_postfix(loss=f"{loss_sum/max(steps,1):.4f}", lr=f"{sched.get_last_lr()[0]:.1e}")

    state = {k: v.cpu() for k, v in net.state_dict().items()}
    del T_tr, Y_tr, net
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return dict(kind=kind, ps=ps, layers=layers, mu=mu, sd=sd, state_dict=state)


def train_resmlp(X: np.ndarray, yva_1based: np.ndarray, dev, epochs: int = 28, bs: int = 512) -> dict:
    yy = (yva_1based - 1).astype(np.int64)
    sub = balanced_cap_indices(yy, cap_per_cls=2200, seed=0)
    Xtr, ytr = X[sub], yy[sub]
    mu = Xtr.mean(0, keepdims=True).astype(np.float32)
    sd = (Xtr.std(0, keepdims=True) + 1e-6).astype(np.float32)
    T_tr = torch.from_numpy(((Xtr - mu) / sd).astype(np.float32)).to(dev)
    Y_tr = torch.from_numpy(ytr).to(dev)

    counts = np.bincount(ytr, minlength=10).astype(np.float32)
    cw = np.where(counts > 0, (counts.max() / np.maximum(counts, 1.0)) ** 0.5, 0.0)
    lossf = nn.CrossEntropyLoss(weight=torch.from_numpy(cw).to(dev), label_smoothing=0.04)

    torch.manual_seed(0)
    net = ResMLP(Xtr.shape[1], 10, hid=256).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n = len(ytr)
    with pbar(range(epochs), desc="  [train:resmlp]", unit="ep") as bar:
        for _ in bar:
            net.train()
            perm = torch.randperm(n, device=dev)
            loss_sum, steps = 0.0, 0
            for i in range(0, n, bs):
                idx = perm[i:i + bs]
                xb = T_tr[idx] + 0.04 * torch.randn((len(idx), T_tr.shape[1]), device=dev)
                opt.zero_grad(set_to_none=True)
                loss = lossf(net(xb), Y_tr[idx])
                loss.backward()
                opt.step()
                loss_sum += float(loss.detach())
                steps += 1
            sched.step()
            bar.set_postfix(loss=f"{loss_sum/max(steps,1):.4f}")
    state = {k: v.cpu() for k, v in net.state_dict().items()}
    del T_tr, Y_tr, net
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return dict(kind="resmlp", d_in=int(Xtr.shape[1]), mu=mu, sd=sd, state_dict=state)


def train_sp_gat(rva: np.ndarray, cva: np.ndarray, yva_1based: np.ndarray,
                 feat_names: List[str], F: np.memmap, seg: np.ndarray, mask: np.ndarray,
                 cache_dir: str, dev, epochs: int = 160, hidden: int = 128) -> dict:
    X_norm, _, src_np, dst_np, aff_np = build_or_load_superpixel_graph(feat_names, F, seg, mask, cache_dir=cache_dir)
    sp_va = seg[rva, cva]
    sp_to_votes: Dict[int, List[int]] = {}
    for sp_id, yc in zip(sp_va, yva_1based):
        sp_to_votes.setdefault(int(sp_id), []).append(int(yc))
    tr_nodes = np.array(sorted(sp_to_votes.keys()), dtype=np.int64)
    tr_labels = np.array([Counter(sp_to_votes[n]).most_common(1)[0][0] for n in tr_nodes], dtype=np.int64) - 1

    counts = np.bincount(tr_labels, minlength=10).astype(np.float32)
    cw = np.where(counts > 0, (counts.max() / np.maximum(counts, 1.0)) ** 0.5, 0.0)
    lossf = nn.CrossEntropyLoss(weight=torch.from_numpy(cw).to(dev), label_smoothing=0.04)

    X_t = torch.from_numpy(X_norm).to(dev)
    src_t = torch.from_numpy(src_np).to(dev)
    dst_t = torch.from_numpy(dst_np).to(dev)
    aff_t = torch.from_numpy(aff_np).to(dev)
    tr_nodes_t = torch.from_numpy(tr_nodes).to(dev)
    tr_y_t = torch.from_numpy(tr_labels).to(dev)

    torch.manual_seed(0)
    net = SuperpixelGAT(X_norm.shape[1], 10, hidden=hidden).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    with pbar(range(epochs), desc="  [train:sp_gat]", unit="ep") as bar:
        for _ in bar:
            net.train()
            opt.zero_grad(set_to_none=True)
            logits = net(X_t + 0.03 * torch.randn_like(X_t), src_t, dst_t, aff_t)
            loss = lossf(logits[tr_nodes_t], tr_y_t)
            loss.backward()
            opt.step()
            sched.step()
            bar.set_postfix(loss=f"{float(loss.detach()):.4f}")

    state = {k: v.cpu() for k, v in net.state_dict().items()}
    del X_t, src_t, dst_t, aff_t, tr_nodes_t, tr_y_t, net
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return dict(kind="sp_gat", d_in=int(X_norm.shape[1]), hidden=hidden, state_dict=state)


def train_production_bundle(
    specs: List[dict],
    bundle_name: str = "production_bundle",
    store: Optional[MosaicStore] = None,
) -> str:
    """Train all models specified in `specs` once and persist as a reusable bundle.

    Supported kinds: rf | xgb | catboost | svm | cnn2d | ms_ssrn | resmlp | sp_gat
    """
    t0 = time.time()
    store = store or MosaicStore(CACHE_DIR)
    feat_names, F = store.feature_stack()
    nosp_idx = [i for i, n in enumerate(feat_names) if not n.startswith("sp_")]

    ds = np.load(os.path.join(store.cache_dir, "ds.npz"))
    Xva, yva, rva, cva = ds["Xva"], ds["yva"], ds["rva"], ds["cva"]
    yy = (yva - 1).astype(np.int64)
    dev = get_torch_device()

    bundle_dir = os.path.join(MODEL_DIR, bundle_name)
    os.makedirs(bundle_dir, exist_ok=True)
    dino_cache: Dict[str, np.ndarray] = {}

    def get_tabular_X(spec: dict) -> Tuple[np.ndarray, Optional[List[int]]]:
        fidx = nosp_idx if spec.get("use_nosp", False) else None
        X_base = Xva[:, fidx] if fidx is not None else Xva
        dfile = spec.get("dino_file")
        if dfile:
            if dfile not in dino_cache:
                dc = store.dino_cube(dfile, spec["dino_ch"])
                if dc is None:
                    raise FileNotFoundError(f"Missing cached DINO cube: {dfile}")
                dino_cache[dfile] = np.asarray(dc[:, rva, cva].T, dtype=np.float32)
            X_base = np.hstack([X_base, dino_cache[dfile]])
        return np.ascontiguousarray(X_base, dtype=np.float32), fidx

    manifest_models = []
    n_models = len(specs)
    print(f"Training bundle '{bundle_name}' ({n_models} models, device={dev}) ...", flush=True)
    for idx_m, spec in enumerate(specs, 1):
        name = spec["name"]
        kind = spec["kind"]
        tm = time.time()
        print(f"[{idx_m}/{n_models}] Fitting {name} ({kind}) ...", flush=True)
        entry = dict(spec)
        if kind in ("rf", "xgb", "catboost", "svm"):
            X_tr, fidx = get_tabular_X(spec)
            if kind == "rf":
                obj = fit_rf(X_tr, yy, n_estimators=spec.get("n_estimators", 400))
            elif kind == "xgb":
                obj = fit_xgb(X_tr, yy, n_cls=10, n_estimators=spec.get("n_estimators", 300))
            elif kind == "catboost":
                obj = fit_catboost(X_tr, yy, iterations=spec.get("iterations", 600))
            else:
                obj = fit_svm(X_tr, yy)
            fname = f"{name}.joblib"
            joblib.dump(obj, os.path.join(bundle_dir, fname))
            entry["artifact"] = fname
            entry["feat_idx"] = fidx
        elif kind in ("cnn2d", "ms_ssrn"):
            ckpt = train_patch_cnn(kind, rva, cva, yva, feat_names, F, dev,
                                   epochs=spec.get("epochs", 16))
            fname = f"{name}.pt"
            torch.save(ckpt, os.path.join(bundle_dir, fname))
            entry["artifact"] = fname
        elif kind == "resmlp":
            X_tr, fidx = get_tabular_X(spec)
            ckpt = train_resmlp(X_tr, yva, dev, epochs=spec.get("epochs", 28))
            fname = f"{name}.pt"
            torch.save(ckpt, os.path.join(bundle_dir, fname))
            entry["artifact"] = fname
            entry["feat_idx"] = fidx
        elif kind == "sp_gat":
            ckpt = train_sp_gat(rva, cva, yva, feat_names, F, store.slic(), store.mask(),
                                store.cache_dir, dev, epochs=spec.get("epochs", 160))
            fname = f"{name}.pt"
            torch.save(ckpt, os.path.join(bundle_dir, fname))
            entry["artifact"] = fname
        else:
            raise ValueError(f"Unsupported model kind: {kind}")

        dt = round(time.time() - tm, 2)
        entry["train_seconds"] = dt
        manifest_models.append(entry)
        print(f"  [train] {name:20s} ({kind:8s}) done in {dt:5.2f}s", flush=True)

    manifest = dict(
        bundle_name=bundle_name,
        created_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        n_features=len(feat_names),
        n_train_pixels=int(len(yva)),
        total_train_seconds=round(time.time() - t0, 2),
        models=manifest_models,
    )
    json.dump(manifest, open(os.path.join(bundle_dir, "manifest.json"), "w"), indent=1)
    print(f"Saved model bundle -> {bundle_dir} (total {manifest['total_train_seconds']}s)", flush=True)
    return bundle_dir
