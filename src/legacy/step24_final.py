"""step24_final.py — deploy the E5 champion 3-way heterogeneous ensemble on full 10-class
56-ROI dataset, run full-scene 6.57 Mpx inference on GPU + CPU, apply SLIC superpixel
confidence-weighted voting, and emit all GIS/image/statistics products.

Deployed ensemble (10 classes, weights verified via E5 56-ROI LORO OOF):
  * 0.35 Random Forest (70-dim spectral + shape + multi-scale texture + superpixel)
  * 0.20 Regularised XGBoost GPU (62-dim non-superpixel features, CUDA hist)
  * 0.45 12-channel 15x15 Spectral-Spatial 2D-CNN GPU (CUDA AMP inference)
"""
import json
import os
import time
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_sample_weight
import xgboost as xgb
import torch

import rslib as R
import mosaic_io as M
import step20_map as S20
import step27_loro_gpu_suite as S27

NAMES = S20.NAMES
WEIGHTS = dict(rf=0.35, xgb=0.20, cnn2d=0.45)


def train_full_cnn2d(rva, cva, yva, feat_names, F, dev, epochs=16, bs=256):
    Pva, pat_layers = S27.build_patches_v2(rva, cva, feat_names, F)
    yy = (yva - 1).astype(np.int64)
    sub = S27.balanced_cap_indices(yy, cap_per_cls=2200, seed=0)
    Ptr, ytr = Pva[sub], yy[sub]

    mu = Ptr.mean((0, 2, 3), dtype=np.float64, keepdims=True).astype(np.float32)
    sd = Ptr.std((0, 2, 3), dtype=np.float64, keepdims=True).astype(np.float32) + 1e-6
    T_tr = torch.from_numpy(((Ptr - mu) / sd).astype(np.float32)).to(dev)
    Y_tr = torch.from_numpy(ytr).to(dev)

    counts = np.bincount(ytr, minlength=10).astype(np.float32)
    cw = np.where(counts > 0, (counts.max() / np.maximum(counts, 1.0)) ** 0.5, 0.0)
    lossf = torch.nn.CrossEntropyLoss(weight=torch.from_numpy(cw).to(dev), label_smoothing=0.03)

    torch.manual_seed(0)
    net = S27.CNN2D(len(pat_layers), 10).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n = len(ytr)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            xb = T_tr[idx]
            if torch.rand(1).item() < 0.5:
                xb = torch.flip(xb, dims=[3])
            if torch.rand(1).item() < 0.5:
                xb = torch.flip(xb, dims=[2])
            krot = int(torch.randint(0, 4, (1,)).item())
            if krot:
                xb = torch.rot90(xb, krot, dims=[2, 3])
            xb = xb * (1.0 + 0.04 * torch.randn((len(idx), 1, 1, 1), device=dev))
            opt.zero_grad(set_to_none=True)
            loss = lossf(net(xb), Y_tr[idx])
            loss.backward()
            opt.step()
        sched.step()
    net.eval()
    return net, pat_layers, mu, sd


def infer_full_cnn2d(net, pat_layers, mu, sd, feat_names, F, dev):
    arrs = [np.asarray(F[feat_names.index(n)], dtype=np.float32) for n in pat_layers]
    ps = S27.PS
    pad = ps // 2
    C = len(pat_layers)
    out = np.zeros((10, M.H, M.W), dtype=np.float16)
    RB = 16
    bs = 4096 if dev.type == "cuda" else 2048
    mu_b = mu.reshape(C, 1, 1)
    sd_b = sd.reshape(C, 1, 1)
    use_amp = dev.type == "cuda"

    for r0 in range(0, M.H, RB):
        r1 = min(M.H, r0 + RB)
        la, lb = max(0, r0 - pad), min(M.H, r1 + pad)
        blk = np.zeros((C, (r1 - r0) + 2 * pad, M.W + 2 * pad), dtype=np.float32)
        for i, a in enumerate(arrs):
            blk[i, la - (r0 - pad):lb - (r0 - pad), pad:M.W + pad] = a[la:lb]
        blk = (blk - mu_b) / sd_b
        res = np.zeros((10, r1 - r0, M.W), dtype=np.float32)
        for rr in range(r1 - r0):
            row = blk[:, rr:rr + ps, :]
            sw = np.lib.stride_tricks.sliding_window_view(row, (ps, ps), axis=(1, 2))
            sub = np.ascontiguousarray(np.transpose(sw[:, 0, :M.W], (1, 0, 2, 3)))
            with torch.no_grad():
                p = []
                for i in range(0, M.W, bs):
                    x = torch.from_numpy(sub[i:i + bs]).to(dev, non_blocking=True)
                    if use_amp:
                        with torch.amp.autocast("cuda"):
                            logits = net(x)
                    else:
                        logits = net(x)
                    p.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
            res[:, rr] = np.concatenate(p).T
        out[:, r0:r1] = res.astype(np.float16)
        if (r0 // RB) % 30 == 0:
            print(f"  cnn2d full map rows {r0}/{M.H}", flush=True)
    return out


def save_map_with_legend(path, rgb, mask, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    ds = M.downscale(np.transpose(rgb, (2, 0, 1)), 2).transpose(1, 2, 0)
    h, w = ds.shape[0], ds.shape[1]
    fig, ax = plt.subplots(figsize=(12.5, 10.5 * h / w), dpi=115)
    ax.imshow(np.clip(ds, 0, 1), interpolation="nearest")
    ax.set_title(title, fontsize=11, pad=8)
    ax.axis("off")
    handles = [Patch(facecolor=np.array(S20.COL[c]) / 255.0, edgecolor="#444", label=S20.CN[c])
               for c in range(1, 11)]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.075),
              ncol=5, frameon=True, fontsize=8.5, handlelength=1.2)
    fig.tight_layout(pad=0.35)
    fig.savefig(path, dpi=115, bbox_inches="tight")
    plt.close(fig)


def main():
    t_all = time.time()
    d = np.load(os.path.join(R.CACHE, "ds.npz"))
    Xva, yva = d["Xva"], d["yva"]
    rva, cva = d["rva"], d["cva"]
    names, F = S20.load_feats()
    nosp_idx = [i for i, n in enumerate(names) if not n.startswith("sp_")]
    mask = M.mask() > 0
    dev = R.get_torch_device()
    print(f"step24_final: 10-class 3-way GPU ensemble | F={len(names)} | "
          f"torch={dev} | xgb={R.xgb_device()}", flush=True)

    # 1. Train XGBoost GPU (62 non-SP dims)
    t0 = time.time()
    sw = np.power(compute_sample_weight("balanced", yva - 1), 0.5)
    xg = xgb.XGBClassifier(**R.xgb_params(
        n_estimators=300, max_depth=5, learning_rate=0.07, max_bin=128,
        subsample=0.80, colsample_bytree=0.35, colsample_bylevel=0.65,
        min_child_weight=5, reg_lambda=5.0, reg_alpha=0.5,
        objective="multi:softprob", num_class=10, random_state=0, verbosity=0))
    xg.fit(Xva[:, nosp_idx], yva - 1, sample_weight=sw)
    joblib.dump(dict(kind="xgb", clf=xg, feat_idx=nosp_idx),
                os.path.join(R.CACHE, "model_xgb_full_v2.joblib"))
    print(f"xgb trained {time.time()-t0:.1f}s", flush=True)

    # 2. Train Random Forest (70 dims)
    t0 = time.time()
    rf = RandomForestClassifier(n_estimators=400, n_jobs=-1, min_samples_leaf=2,
                                class_weight="balanced_subsample", random_state=0)
    rf.fit(Xva, yva)
    joblib.dump(dict(kind="rf", clf=rf), os.path.join(R.CACHE, "model_rf_full_v2.joblib"))
    print(f"rf trained {time.time()-t0:.1f}s", flush=True)

    # 3. Train 12-ch 15x15 2D-CNN on GPU
    t0 = time.time()
    net, pat_layers, mu_p, sd_p = train_full_cnn2d(rva, cva, yva, names, F, dev, epochs=16)
    torch.save(dict(state_dict={k: v.cpu() for k, v in net.state_dict().items()},
                    layers=pat_layers, mu=mu_p, sd=sd_p),
               os.path.join(R.CACHE, "model_cnn2d_full_v2.pt"))
    print(f"cnn2d trained {time.time()-t0:.1f}s", flush=True)

    # 4. Full-scene inference for all 3 families
    prob = np.zeros((10, M.H, M.W), dtype=np.float32)

    for tag, mdl, fidx in (("rf", rf, None), ("xgb", xg, nosp_idx)):
        out = np.zeros((10, M.H, M.W), dtype=np.float16)
        t0 = time.time()
        cls = np.asarray(mdl.classes_).astype(int)
        if tag == "rf":
            cls = cls - 1
        for r0 in range(0, M.H, 48):
            r1 = min(M.H, r0 + 48)
            cols = range(len(names)) if fidx is None else fidx
            X = np.stack([np.asarray(F[j, r0:r1]).ravel() for j in cols], axis=1)
            p = R.xgb_predict_proba(mdl, X) if tag == "xgb" else mdl.predict_proba(X)
            full = np.zeros((len(p), 10), dtype=np.float32)
            full[:, cls] = p
            out[:, r0:r1] = full.astype(np.float16).reshape(r1 - r0, M.W, 10).transpose(2, 0, 1)
        print(f"  {tag} full map {time.time()-t0:.1f}s", flush=True)
        np.save(os.path.join(R.CACHE, f"prob_full_{tag}.npy"), out)
        prob += WEIGHTS[tag] * np.asarray(out, dtype=np.float32)

    t0 = time.time()
    out_c2d = infer_full_cnn2d(net, pat_layers, mu_p, sd_p, names, F, dev)
    print(f"  cnn2d full map {time.time()-t0:.1f}s", flush=True)
    np.save(os.path.join(R.CACHE, "prob_full_cnn2d.npy"), out_c2d)
    prob += WEIGHTS["cnn2d"] * np.asarray(out_c2d, dtype=np.float32)

    # 5. Argmax + SLIC superpixel confidence-weighted voting
    lab = (prob.argmax(0) + 1).astype(np.int8); lab[~mask] = 0
    maxp = prob.max(0)
    seg = np.load(os.path.join(R.CACHE, "slic.npy"))
    lab_s = S20.superpixel_smooth(lab, prob, None, seg); lab_s[~mask] = 0
    np.save(os.path.join(R.CACHE, "map_final.npy"), lab_s)
    np.save(os.path.join(R.CACHE, "prob_final.npy"), prob.astype(np.float16))

    meta = M.META
    S20.write_envi(os.path.join(R.OUT, "classification_final.dat"), lab_s, meta)
    S20.write_geotiff(os.path.join(R.OUT, "classification_final.tif"), lab_s, meta)
    S20.write_geotiff(os.path.join(R.OUT, "confidence_max.tif"),
                      np.clip(maxp * 255, 0, 255).astype(np.uint8), meta)

    rgb = np.zeros((M.H, M.W, 3), dtype=np.float32)
    for c in range(1, 11):
        rgb[lab_s == c] = np.array(S20.COL[c], np.float32) / 255.0
    rgb[~mask] = 1.0
    save_map_with_legend(
        os.path.join(R.OUT, "classification_final.png"), rgb, mask,
        "北师大珠海校区 无人机高光谱 10类土地覆盖分类 (RF+XGB+2D-CNN GPU 集成)"
    )

    rel = np.clip((maxp - 0.5) / 0.5, 0, 1)
    rel[~mask] = 0
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 7.4), dpi=110)
    im = ax.imshow(M.downscale(rel, 3), cmap="inferno", vmin=0, vmax=1)
    ax.set_title("Classification Confidence (RF+XGB+2D-CNN GPU Ensemble)", fontsize=9.5)
    ax.axis("off"); fig.colorbar(im, ax=ax, shrink=.7)
    fig.tight_layout(); fig.savefig(os.path.join(R.OUT, "confidence_map.png"), dpi=110); plt.close(fig)

    px_ha = (meta["res_m"] ** 2) / 10000.0
    stats = dict(
        version="E6_v2_10class_gpu_ensemble",
        models=list(WEIGHTS.keys()),
        weights=WEIGHTS,
        training="visual+spectral verified ROI survey (56 windows, all 10 classes)",
        n_features=len(names),
        res_m=meta["res_m"],
        extent_deg=meta["extent"],
        total_mapped_ha=round(float(mask.sum()) * px_ha, 2),
        elapsed_seconds=round(time.time() - t_all, 1),
    )
    for c in range(1, 11):
        n = int((lab_s == c).sum())
        stats[NAMES[c]] = dict(cn=S20.CN[c], px=n, ha=round(n * px_ha, 2),
                               pct=round(100.0 * n / max(1, mask.sum()), 2))

    # Attach latest E5 LORO accuracy metrics
    champ_path = os.path.join(R.CACHE, "experiments", "e5_champion_ensembles.json")
    if os.path.exists(champ_path):
        ch = json.load(open(champ_path))
        stats["loro_10class_56roi"] = ch["rf_xgb_cnn2d"]["all56"]
        stats["loro_orig39_benchmark"] = ch["rf_xgb_cnn2d"]["orig39"]
    json.dump(stats, open(os.path.join(R.OUT, "stats.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"\nTotal step24_final elapsed: {stats['elapsed_seconds']}s", flush=True)
    print(json.dumps({k: v for k, v in stats.items() if k in NAMES.values()},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
