"""step27_loro_gpu_suite.py — comprehensive Leave-One-ROI-Out (LORO) benchmark on GPU.

Evaluates traditional + deep spectral-spatial models under strict ROI-level spatial
isolation (zero leakage) and compares out-of-fold probability ensembles:
  * svm_rbf        : RBF SVM with Platt probability calibration (class-balanced cap)
  * xgb_reg_gpu    : Regularised XGBoost on CUDA (strong col-subsampling vs SP overfit)
  * xgb_nosp_gpu   : Ablation of XGBoost without superpixel mean/std layers (first 62 dims)
  * rf             : Random Forest (balanced_subsample)
  * cnn1d_gpu      : 2-channel 1D-CNN (245-band reflectance + 1st derivative) on CUDA
  * cnn2d_gpu      : 12-channel 15x15 spectral-spatial 2D-CNN with flip/rot/gain aug on CUDA
  * hybrid_cnn_gpu : Dual-branch 1D-spectral + 2D-spatial fusion CNN on CUDA
  * Out-of-fold probability ensembles: xgb+rf, svm+xgb, svm+rf+xgb, svm+xgb+cnn2d,
    svm+xgb+rf+cnn2d, svm+xgb+hybrid

Supports BNUZ_EVAL_ONLY_FIRST_N_ROIS (optional, e.g. 40) to evaluate expanded training
sets strictly on the original 39 benchmark ROIs for apples-to-apples comparison.
"""
import json
import os
import time
from collections import Counter
import numpy as np
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_sample_weight
import xgboost as xgb
import torch
import torch.nn as nn

import rslib as R
import mosaic_io as M
import step19_models as S19

NAMES = {1: "water", 2: "tree", 3: "grass", 4: "art_turf", 5: "asphalt",
         6: "concrete", 7: "building", 8: "red_track", 9: "sparse_veg", 10: "shadow"}

PATCH_LAYERS_V2 = [
    "pc01", "pc02", "pc03", "pc04", "ndvi", "ndre",
    "bright", "redness", "r535_550", "l2_670", "canopy_shd25", "nir_std5",
]
PS = 15


def eval_from_proba(y_true, proba, eval_mask=None):
    """Compute OA, kappa, macro-F1 (over evaluated classes), and per-class PA/UA/F1."""
    if eval_mask is not None:
        y_true = y_true[eval_mask]
        proba = proba[eval_mask]
    pred = proba.argmax(axis=1) + 1
    cm = np.zeros((10, 10), dtype=np.int64)
    for t, q in zip(y_true, pred):
        cm[int(t) - 1, int(q) - 1] += 1
    n = int(cm.sum())
    po = float(np.trace(cm) / max(n, 1))
    pe = float((cm.sum(0) * cm.sum(1)).sum() / max(n * n, 1))
    kappa = (po - pe) / max(1.0 - pe, 1e-9)
    per = {}
    f1s = []
    for i, c in enumerate(range(1, 11)):
        sup = int(cm[i].sum())
        tp = int(cm[i, i])
        pred_tot = int(cm[:, i].sum())
        pa = tp / max(1, sup)
        ua = tp / max(1, pred_tot)
        f1 = 2 * pa * ua / max(1e-9, pa + ua)
        per[NAMES[c]] = dict(PA=round(pa, 3), UA=round(ua, 3), F1=round(f1, 3), n=sup)
        if sup > 0:
            f1s.append(f1)
    return dict(
        OA=round(po, 4),
        kappa=round(kappa, 4),
        macro_f1=round(float(np.mean(f1s)) if f1s else 0.0, 4),
        n_eval=n,
        per_class=per,
        cm=cm.tolist(),
    )


def print_result(tag, res, secs=None):
    s_str = f" ({secs:5.1f}s)" if secs is not None else ""
    print(f"{tag:20s} OA={res['OA']*100:5.2f}%  kappa={res['kappa']:.3f}  macroF1={res['macro_f1']:.3f}{s_str}", flush=True)
    parts = [f"{k}:{v['PA']:.2f}/{v['UA']:.2f}" for k, v in res["per_class"].items() if v["n"] > 0]
    print("   PA/UA: " + "  ".join(parts), flush=True)


def build_spec_2ch(rr, cc):
    """Gather (N, 2, B) array: channel 0 = raw reflectance, channel 1 = 1st spectral diff."""
    cube = M.cube()
    S = S19.gather_spectra(rr, cc, cube)  # (N, B) float32
    d1 = np.gradient(S, axis=1).astype(np.float32)
    return np.stack([S, d1], axis=1)


def build_patches_v2(rr, cc, feat_names, F):
    """Gather (N, C, PS, PS) float32 patches for 2D-CNN / Hybrid-CNN."""
    layers = [l for l in PATCH_LAYERS_V2 if l in feat_names]
    arrs = [np.asarray(F[feat_names.index(n)], dtype=np.float32) for n in layers]
    P = S19.gather_patches(rr, cc, arrs, ps=PS).astype(np.float32)
    return P, layers


class CNN1D(nn.Module):
    def __init__(self, in_ch, n_cls):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, 32, 7, padding=3), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 96, 5, padding=2), nn.BatchNorm1d(96), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.25), nn.Linear(96, n_cls),
        )

    def forward(self, x):
        return self.net(x)


class CNN2D(nn.Module):
    def __init__(self, in_ch, n_cls):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 96, 3, padding=1), nn.BatchNorm2d(96), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.30), nn.Linear(96, n_cls),
        )

    def forward(self, x):
        return self.net(x)


class HybridCNN(nn.Module):
    def __init__(self, spec_ch, pat_ch, n_cls):
        super().__init__()
        self.b1 = nn.Sequential(
            nn.Conv1d(spec_ch, 24, 7, padding=3), nn.BatchNorm1d(24), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(24, 48, 5, padding=2), nn.BatchNorm1d(48), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(48, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
        )
        self.b2 = nn.Sequential(
            nn.Conv2d(pat_ch, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Dropout(0.30), nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.20), nn.Linear(64, n_cls),
        )

    def forward(self, xs, xp):
        return self.head(torch.cat([self.b1(xs), self.b2(xp)], dim=1))


def balanced_cap_indices(y, cap_per_cls=1800, seed=0):
    """Class-balanced subsampling so large water/tree ROIs do not swamp grass/asphalt."""
    rng = np.random.default_rng(seed)
    idx_all = []
    for c in np.unique(y):
        ii = np.where(y == c)[0]
        if len(ii) > cap_per_cls:
            ii = rng.choice(ii, cap_per_cls, replace=False)
        idx_all.append(ii)
    out = np.concatenate(idx_all)
    rng.shuffle(out)
    return out


def train_eval_torch_fold(kind, dev, X_tr, y_tr, X_te, n_cls, epochs=12, bs=256, lr=2e-3, seed=0):
    torch.manual_seed(seed)
    # Class inverse-sqrt weights to protect minority classes without destabilising gradients
    counts = np.bincount(y_tr, minlength=n_cls).astype(np.float32)
    cw = np.where(counts > 0, (counts.max() / np.maximum(counts, 1.0)) ** 0.5, 0.0)
    cw_t = torch.from_numpy(cw).to(dev)
    lossf = nn.CrossEntropyLoss(weight=cw_t, label_smoothing=0.03)

    if kind == "cnn1d":
        mu = X_tr.mean((0, 2), keepdims=True); sd = X_tr.std((0, 2), keepdims=True) + 1e-6
        Xtr_n = ((X_tr - mu) / sd).astype(np.float32)
        Xte_n = ((X_te - mu) / sd).astype(np.float32)
        net = CNN1D(Xtr_n.shape[1], n_cls).to(dev)
        T_tr = torch.from_numpy(Xtr_n).to(dev)
        T_te = torch.from_numpy(Xte_n).to(dev)
    elif kind == "cnn2d":
        mu = X_tr.mean((0, 2, 3), dtype=np.float64, keepdims=True).astype(np.float32)
        sd = X_tr.std((0, 2, 3), dtype=np.float64, keepdims=True).astype(np.float32) + 1e-6
        Xtr_n = ((X_tr - mu) / sd).astype(np.float32)
        Xte_n = ((X_te - mu) / sd).astype(np.float32)
        net = CNN2D(Xtr_n.shape[1], n_cls).to(dev)
        T_tr = torch.from_numpy(Xtr_n).to(dev)
        T_te = torch.from_numpy(Xte_n).to(dev)
    else:
        Xs_tr, Xp_tr = X_tr
        Xs_te, Xp_te = X_te
        mus = Xs_tr.mean((0, 2), keepdims=True); sds = Xs_tr.std((0, 2), keepdims=True) + 1e-6
        mup = Xp_tr.mean((0, 2, 3), dtype=np.float64, keepdims=True).astype(np.float32)
        sdp = Xp_tr.std((0, 2, 3), dtype=np.float64, keepdims=True).astype(np.float32) + 1e-6
        Ts_tr = torch.from_numpy(((Xs_tr - mus) / sds).astype(np.float32)).to(dev)
        Ts_te = torch.from_numpy(((Xs_te - mus) / sds).astype(np.float32)).to(dev)
        Tp_tr = torch.from_numpy(((Xp_tr - mup) / sdp).astype(np.float32)).to(dev)
        Tp_te = torch.from_numpy(((Xp_te - mup) / sdp).astype(np.float32)).to(dev)
        net = HybridCNN(Ts_tr.shape[1], Tp_tr.shape[1], n_cls).to(dev)

    Y_tr = torch.from_numpy(y_tr.astype(np.int64)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n = len(y_tr)

    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            yb = Y_tr[idx]
            opt.zero_grad(set_to_none=True)
            if kind == "cnn1d":
                xb = T_tr[idx]
                scale = 1.0 + 0.05 * torch.randn((len(idx), 1, 1), device=dev)
                xb = xb * scale + 0.02 * torch.randn_like(xb)
                logits = net(xb)
            elif kind == "cnn2d":
                xb = T_tr[idx]
                if torch.rand(1).item() < 0.5:
                    xb = torch.flip(xb, dims=[3])
                if torch.rand(1).item() < 0.5:
                    xb = torch.flip(xb, dims=[2])
                krot = int(torch.randint(0, 4, (1,)).item())
                if krot:
                    xb = torch.rot90(xb, krot, dims=[2, 3])
                xb = xb * (1.0 + 0.04 * torch.randn((len(idx), 1, 1, 1), device=dev))
                logits = net(xb)
            else:
                xs = Ts_tr[idx] * (1.0 + 0.05 * torch.randn((len(idx), 1, 1), device=dev))
                xp = Tp_tr[idx]
                if torch.rand(1).item() < 0.5:
                    xp = torch.flip(xp, dims=[3])
                if torch.rand(1).item() < 0.5:
                    xp = torch.flip(xp, dims=[2])
                krot = int(torch.randint(0, 4, (1,)).item())
                if krot:
                    xp = torch.rot90(xp, krot, dims=[2, 3])
                logits = net(xs, xp)
            loss = lossf(logits, yb)
            loss.backward()
            opt.step()
        sched.step()

    net.eval()
    with torch.no_grad():
        if kind == "hybrid":
            probs = torch.softmax(net(Ts_te, Tp_te), dim=1).cpu().numpy()
        else:
            probs = torch.softmax(net(T_te), dim=1).cpu().numpy()
    return probs


def main():
    t_all = time.time()
    d = np.load(os.path.join(R.CACHE, "ds.npz"))
    Xva, yva, roiva = d["Xva"], d["yva"], d["roiva"]
    rva, cva = d["rva"], d["cva"]
    meta = json.load(open(os.path.join(R.CACHE, "ds_meta.json")))
    feat_names = meta["feat_names"]
    rois = [(r["id"], r["cls"]) for r in meta["rois"]]
    cnt = Counter(c for _, c in rois)
    ids = [i for i, c in rois if cnt[c] >= 2]
    eval_max_id = int(os.environ.get("BNUZ_EVAL_MAX_ROI_ID", "0"))
    out_tag = os.environ.get("BNUZ_OUT_TAG", "e3_loro_gpu")

    print(f"LORO GPU Suite: {len(ids)} valid ROIs of {len(rois)}, F={Xva.shape[1]}, "
          f"excluded={[NAMES[c] for c, n in cnt.items() if n < 2]}", flush=True)
    dev = R.get_torch_device()
    print(f"PyTorch device: {dev} ({torch.cuda.get_device_name(0) if dev.type=='cuda' else 'CPU'}) | "
          f"XGB device: {R.xgb_device()}", flush=True)

    F = np.memmap(os.path.join(R.CACHE, "feats.f32"), dtype=np.float32, mode="r",
                  shape=(len(feat_names), M.H, M.W))
    t0 = time.time()
    Sva = build_spec_2ch(rva, cva)
    Pva, pat_layers = build_patches_v2(rva, cva, feat_names, F)
    print(f"Prepared spectra {Sva.shape} and patches {Pva.shape} ({len(pat_layers)} ch) in {time.time()-t0:.1f}s", flush=True)

    eval_idx_all = np.isin(roiva, ids)
    eval_mask_orig = eval_idx_all & (roiva <= eval_max_id) if eval_max_id > 0 else None

    oof = {}
    timings = {}

    def run_tabular(tag, fit_predict_proba_fn, X_mat=Xva):
        t0 = time.time()
        P = np.zeros((len(yva), 10), dtype=np.float32)
        for r in ids:
            m_tr = np.isin(roiva, [x for x in ids if x != r])
            m_te = roiva == r
            Xtr, ytr = X_mat[m_tr], yva[m_tr]
            cls = np.unique(ytr)
            idx_map = {int(c): i for i, c in enumerate(cls)}
            yy = np.array([idx_map[int(c)] for c in ytr], dtype=np.int64)
            pr = fit_predict_proba_fn(Xtr, yy, X_mat[m_te], len(cls))
            full = np.zeros((m_te.sum(), 10), dtype=np.float32)
            for j, c in enumerate(cls):
                full[:, int(c) - 1] = pr[:, j]
            P[m_te] = full
        secs = round(time.time() - t0, 1)
        oof[tag] = P
        timings[tag] = secs
        res = eval_from_proba(yva, P, eval_idx_all)
        res["seconds"] = secs
        print_result(tag, res, secs)
        return res

    results = {}

    # 1. RBF SVM (class-balanced cap + CalibratedClassifierCV, sklearn 1.9+ warning-free)
    def svm_fn(Xtr, yy, Xte, n_cls):
        sub = balanced_cap_indices(yy, cap_per_cls=1800, seed=0)
        Xs, ys = Xtr[sub], yy[sub]
        mu, sd = Xs.mean(0), Xs.std(0) + 1e-6
        base = SVC(kernel="rbf", C=100.0, gamma="scale", class_weight="balanced",
                   cache_size=800, random_state=0)
        mdl = CalibratedClassifierCV(base, cv=3, ensemble=False)
        mdl.fit((Xs - mu) / sd, ys)
        return mdl.predict_proba((Xte - mu) / sd)

    results["svm_rbf_prob"] = run_tabular("svm_rbf_prob", svm_fn)

    # 2. Regularised XGBoost GPU on non-superpixel 62 dims (proven superior in E3)
    def xgb_nosp_fn(Xtr, yy, Xte, n_cls):
        sw = compute_sample_weight("balanced", yy)
        sw = np.power(sw, 0.5)
        mdl = xgb.XGBClassifier(**R.xgb_params(
            n_estimators=250, max_depth=5, learning_rate=0.08, max_bin=128,
            subsample=0.80, colsample_bytree=0.35, colsample_bylevel=0.65,
            min_child_weight=5, reg_lambda=5.0, reg_alpha=0.5,
            objective="multi:softprob", num_class=n_cls, random_state=0, verbosity=0))
        mdl.fit(Xtr, yy, sample_weight=sw)
        return R.xgb_predict_proba(mdl, Xte)

    nosp_idx = [i for i, n in enumerate(feat_names) if not n.startswith("sp_")]
    results["xgb_nosp_gpu"] = run_tabular("xgb_nosp_gpu", xgb_nosp_fn, X_mat=Xva[:, nosp_idx])

    # 3. Random Forest (balanced_subsample)
    def rf_fn(Xtr, yy, Xte, n_cls):
        mdl = RandomForestClassifier(
            n_estimators=300, n_jobs=-1, min_samples_leaf=2,
            class_weight="balanced_subsample", random_state=0)
        mdl.fit(Xtr, yy)
        return mdl.predict_proba(Xte)

    results["rf"] = run_tabular("rf", rf_fn)

    # 4-6. GPU Deep Models under strict LORO
    def run_deep(tag, kind, epochs=12):
        t0 = time.time()
        P = np.zeros((len(yva), 10), dtype=np.float32)
        for fi, r in enumerate(ids):
            m_tr = np.isin(roiva, [x for x in ids if x != r])
            m_te = roiva == r
            ytr = yva[m_tr]
            cls = np.unique(ytr)
            idx_map = {int(c): i for i, c in enumerate(cls)}
            yy = np.array([idx_map[int(c)] for c in ytr], dtype=np.int64)
            sub = balanced_cap_indices(yy, cap_per_cls=1600, seed=fi)
            tr_idx = np.where(m_tr)[0][sub]
            te_idx = np.where(m_te)[0]
            if kind == "cnn1d":
                pr = train_eval_torch_fold("cnn1d", dev, Sva[tr_idx], yy[sub], Sva[te_idx], len(cls), epochs=epochs, seed=fi)
            elif kind == "cnn2d":
                pr = train_eval_torch_fold("cnn2d", dev, Pva[tr_idx], yy[sub], Pva[te_idx], len(cls), epochs=epochs, seed=fi)
            else:
                pr = train_eval_torch_fold("hybrid", dev, (Sva[tr_idx], Pva[tr_idx]), yy[sub],
                                           (Sva[te_idx], Pva[te_idx]), len(cls), epochs=epochs, seed=fi)
            full = np.zeros((m_te.sum(), 10), dtype=np.float32)
            for j, c in enumerate(cls):
                full[:, int(c) - 1] = pr[:, j]
            P[m_te] = full
        secs = round(time.time() - t0, 1)
        oof[tag] = P
        timings[tag] = secs
        res = eval_from_proba(yva, P, eval_idx_all)
        res["seconds"] = secs
        print_result(tag, res, secs)
        return res

    results["cnn1d_gpu"] = run_deep("cnn1d_gpu", "cnn1d", epochs=12)
    results["cnn2d_gpu"] = run_deep("cnn2d_gpu", "cnn2d", epochs=12)
    results["hybrid_cnn_gpu"] = run_deep("hybrid_cnn_gpu", "hybrid", epochs=12)

    # ---------------- Out-of-fold probability ensembles ------------------
    print("\n--- Out-of-fold probability ensembles ---", flush=True)
    ens_specs = {
        "ens_xgb_rf":          [("xgb_nosp_gpu", 0.5), ("rf", 0.5)],
        "ens_svm_xgb":         [("svm_rbf_prob", 0.55), ("xgb_nosp_gpu", 0.45)],
        "ens_svm_rf_xgb":      [("svm_rbf_prob", 0.45), ("xgb_nosp_gpu", 0.30), ("rf", 0.25)],
        "ens_svm_xgb_cnn2d":   [("svm_rbf_prob", 0.35), ("xgb_nosp_gpu", 0.30), ("cnn2d_gpu", 0.35)],
        "ens_svm_xgb_hybrid":  [("svm_rbf_prob", 0.30), ("xgb_nosp_gpu", 0.25), ("hybrid_cnn_gpu", 0.45)],
        "ens_hybrid_plus":     [("svm_rbf_prob", 0.20), ("xgb_nosp_gpu", 0.15), ("hybrid_cnn_gpu", 0.65)],
    }
    for ename, parts in ens_specs.items():
        P = sum(w * oof[k] for k, w in parts)
        oof[ename] = P
        res = eval_from_proba(yva, P, eval_idx_all)
        res["weights"] = {k: w for k, w in parts}
        results[ename] = res
        print_result(ename, res)

    # Optional: apples-to-apples report strictly on original 39 benchmark ROIs
    orig39_results = {}
    if eval_mask_orig is not None:
        print(f"\n--- Strictly evaluated on original ROI id <= {eval_max_id} ---", flush=True)
        for k, P in oof.items():
            r39 = eval_from_proba(yva, P, eval_mask_orig)
            orig39_results[k] = r39
            print_result(k + " [orig39]", r39)

    exp_dir = os.path.join(R.CACHE, "experiments")
    os.makedirs(exp_dir, exist_ok=True)
    payload = dict(
        tag=out_tag,
        n_rois_total=len(rois),
        n_rois_loro=len(ids),
        n_features=int(Xva.shape[1]),
        patch_layers=pat_layers,
        total_seconds=round(time.time() - t_all, 1),
        results=results,
    )
    if orig39_results:
        payload["orig39_results"] = orig39_results
    out_json = os.path.join(exp_dir, f"{out_tag}.json")
    json.dump(payload, open(out_json, "w"), indent=1)
    np.savez_compressed(os.path.join(exp_dir, f"{out_tag}_oof.npz"),
                        yva=yva, roiva=roiva, eval_mask=eval_idx_all, **oof)
    print(f"\nSaved {out_json} (total {payload['total_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
