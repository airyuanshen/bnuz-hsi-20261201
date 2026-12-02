"""step19_models.py — train and compare classifiers on the weak-label training pool
and evaluate them against the visually surveyed ROI reference.

Models
  mindist  : minimum distance to class centroids (classic SAM/minimum-distance)
  svm_lin  : linear SVM
  svm_rbf  : RBF SVM (sub-sampled for tractability)
  rf       : random forest
  xgb      : gradient boosted trees
  cnn1d    : 1-D CNN on the 245-band spectrum
  cnn2d    : spectral-spatial 2-D CNN on 15x15 patches of 8 feature layers
Outputs: cache/metrics.json, cache/model_*.joblib, qa/confusion_*.png
"""
import json
import os
import time
import numpy as np
import joblib

import rslib as R
import mosaic_io as M

NAMES = {1: "water", 2: "tree", 3: "grass", 4: "art_turf", 5: "asphalt",
         6: "concrete", 7: "building", 8: "red_track", 9: "sparse_veg", 10: "shadow"}
PATCH_LAYERS = ["pc01", "pc02", "pc03", "pc04", "ndvi", "ndre", "bright", "redness"]
PS = 15


# ------------------------------------------------------------------ data
def gather_spectra(rr, cc, cube, chunk=4096):
    out = np.empty((len(rr), M.B), np.float32)
    order = np.argsort(rr, kind="stable")
    rr_s, cc_s = rr[order], cc[order]
    for i in range(0, len(rr_s), chunk):
        j = min(len(rr_s), i + chunk)
        out[order[i:j]] = np.asarray(cube[:, rr_s[i:j], cc_s[i:j]], dtype=np.float32).T
    return out


def gather_patches(rr, cc, arrs, ps=PS):
    pad = ps // 2
    out = np.empty((len(rr), len(arrs), ps, ps), np.float16)
    order = np.argsort(rr, kind="stable")
    rr_s, cc_s = rr[order], cc[order]
    step = 2048
    for i in range(0, len(rr_s), step):
        j = min(len(rr_s), i + step)
        r0, r1 = rr_s[i], rr_s[j - 1] + 1
        blk = []
        for a in arrs:
            sub = np.zeros((r1 - r0 + 2 * pad, M.W + 2 * pad), np.float32)
            lo, hi = max(0, r0 - pad), min(M.H, r1 + pad)
            sub[lo - (r0 - pad):hi - (r0 - pad), pad:M.W + pad] = a[lo:hi]
            blk.append(sub)
        blk = np.stack(blk)                       # (L, h, W')
        for k in range(i, j):
            r_ = rr_s[k] - r0
            c_ = cc_s[k]
            out[order[k]] = blk[:, r_:r_ + ps, c_:c_ + ps].astype(np.float16)
    return out


def metrics(y, p, ncls=10):
    from sklearn.metrics import confusion_matrix, cohen_kappa_score
    labs = list(range(1, ncls + 1))
    cm = confusion_matrix(y, p, labels=labs)
    oa = np.trace(cm) / cm.sum()
    kappa = cohen_kappa_score(y, p)
    per = {}
    for i, c in enumerate(labs):
        tp = cm[i, i]; fn = cm[i].sum() - tp; fp = cm[:, i].sum() - tp
        pa = tp / max(1, cm[i].sum()); ua = tp / max(1, cm[i].sum() + fp)
        f1 = 2 * pa * ua / max(1e-9, pa + ua)
        per[NAMES[c]] = dict(PA=round(float(pa), 4), UA=round(float(ua), 4),
                             F1=round(float(f1), 4), n=int(cm[i].sum()))
    return dict(OA=round(float(oa), 4), kappa=round(float(kappa), 4), per_class=per,
                cm=cm.tolist(), labels=labs)


def plot_cm(m, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = np.array(m["cm"], float)
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6.4, 5.6), dpi=110)
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(10)); ax.set_yticks(range(10))
    ax.set_xticklabels([NAMES[c][:8] for c in range(1, 11)], rotation=45, ha="right", fontsize=7)
    ax.set_yticklabels([NAMES[c][:8] for c in range(1, 11)], fontsize=7)
    for i in range(10):
        for j in range(10):
            if cm[i, j]:
                ax.text(j, i, f"{cmn[i,j]*100:.0f}", ha="center", va="center", fontsize=6,
                        color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xlabel("predicted"); ax.set_ylabel("reference (ROI)")
    ax.set_title(f"OA={m['OA']*100:.1f}%  kappa={m['kappa']:.3f}", fontsize=9)
    fig.colorbar(im, ax=ax, shrink=.75, label="user accuracy (row norm.)")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    d = np.load(os.path.join(R.CACHE, "ds.npz"))
    Xtr, ytr, Xva, yva = d["Xtr"], d["ytr"], d["Xva"], d["yva"]
    rtr, ctr, rva, cva = d["rtr"], d["ctr"], d["rva"], d["cva"]
    meta = json.load(open(os.path.join(R.CACHE, "feats_meta.json")))
    names = meta["names"]
    res = {}
    mpath = os.path.join(R.CACHE, "metrics.json")
    if os.path.exists(mpath):
        res = json.load(open(mpath))
        print("resuming, already have:", list(res))
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Ztr, Zva = (Xtr - mu) / sd, (Xva - mu) / sd

    def report(name, y, p, t0, extra=None):
        m = metrics(y, p)
        m["seconds"] = round(time.time() - t0, 1)
        m["reference"] = extra or "ROI (visual survey)"
        res[name] = m
        json.dump(res, open(mpath, "w"), indent=1)
        print(f"{name:9s} OA={m['OA']*100:5.2f}%  kappa={m['kappa']:.3f}  {m['seconds']:6.1f}s", flush=True)
        plot_cm(m, os.path.join(R.QA, f"confusion_{name}.png"))

    # ---------------- 1. minimum distance to centroids -------------------
    if "mindist" not in res:
        t0 = time.time()
        cen = np.stack([Ztr[ytr == c].mean(0) for c in range(1, 11)])
        pred = np.argmin(((Zva[:, None, :] - cen[None]) ** 2).sum(-1), 1) + 1
        report("mindist", yva, pred, t0)

    # ---------------- 2. linear SVM --------------------------------------
    from sklearn.svm import LinearSVC, SVC
    if "svm_lin" not in res:
        t0 = time.time()
        clf = LinearSVC(C=1.0, max_iter=4000).fit(Ztr, ytr)
        report("svm_lin", yva, clf.predict(Zva), t0)
        joblib.dump(clf, os.path.join(R.CACHE, "model_svm_lin.joblib"))

    # ---------------- 3. RBF SVM (subsample) -----------------------------
    if "svm_rbf" not in res:
        t0 = time.time()
        rs = np.random.default_rng(0)
        sub = rs.choice(len(Ztr), min(15000, len(Ztr)), replace=False)
        svc = SVC(kernel="rbf", C=100.0, gamma="scale", cache_size=800).fit(Ztr[sub], ytr[sub])
        report("svm_rbf", yva, svc.predict(Zva), t0, extra="ROI; trained on 15k subset")
        joblib.dump(svc, os.path.join(R.CACHE, "model_svm_rbf.joblib"))

    # ---------------- 4. random forest -----------------------------------
    from sklearn.ensemble import RandomForestClassifier
    if "rf" not in res:
        t0 = time.time()
        rf = RandomForestClassifier(n_estimators=400, n_jobs=-1, min_samples_leaf=2,
                                    class_weight="balanced_subsample", random_state=0)
        rf.fit(Xtr, ytr)
        report("rf", yva, rf.predict(Xva), t0)
        joblib.dump(rf, os.path.join(R.CACHE, "model_rf.joblib"))
    else:
        rf = joblib.load(os.path.join(R.CACHE, "model_rf.joblib"))

    # ---------------- 5. XGBoost -----------------------------------------
    import xgboost as xgb
    if "xgb" not in res:
        t0 = time.time()
        print(f"xgb device: {R.xgb_device()}", flush=True)
        xg = xgb.XGBClassifier(**R.xgb_params(
            n_estimators=400, max_depth=8, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8,
            objective="multi:softprob", num_class=10,
            random_state=0, verbosity=0))
        xg.fit(Xtr, ytr - 1)
        report("xgb", yva, R.xgb_predict(xg, Xva) + 1, t0)
        joblib.dump(xg, os.path.join(R.CACHE, "model_xgb.joblib"))
    else:
        xg = joblib.load(os.path.join(R.CACHE, "model_xgb.joblib"))

    # ---------------- 6/7. CNNs ------------------------------------------
    import torch
    import torch.nn as nn
    dev = R.get_torch_device()
    dev_name = torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU"
    print(f"PyTorch device: {dev} ({dev_name})", flush=True)
    cube = M.cube()
    F = np.memmap(os.path.join(R.CACHE, "feats.f32"), dtype=np.float32, mode="r",
                  shape=(len(names), M.H, M.W))
    arrs = [np.asarray(F[names.index(n)]) for n in PATCH_LAYERS]

    def train_cnn(net, Xa, ya, Xb, yb, epochs=14, bs=256, lr=2e-3, tag=""):
        net = net.to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
        lossf = nn.CrossEntropyLoss()
        n = len(Xa)
        eval_bs = 4096 if dev.type == "cuda" else 2048
        for ep in range(epochs):
            net.train()
            perm = np.random.default_rng(ep).permutation(n)
            tot = 0.0
            for i in range(0, n, bs):
                idx = perm[i:i + bs]
                xb = torch.from_numpy(Xa[idx].astype(np.float32)).to(dev, non_blocking=True)
                yb_ = torch.from_numpy(ya[idx].astype(np.int64) - 1).to(dev, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                out = net(xb)
                loss = lossf(out, yb_)
                loss.backward(); opt.step()
                tot += float(loss.detach()) * len(idx)
            print(f"   {tag} epoch {ep+1}/{epochs} loss {tot/n:.4f}", flush=True)
        net.eval()
        with torch.no_grad():
            p = []
            for i in range(0, len(Xb), eval_bs):
                xb = torch.from_numpy(Xb[i:i + eval_bs].astype(np.float32)).to(dev, non_blocking=True)
                p.append(net(xb).argmax(1).cpu().numpy())
        return np.concatenate(p) + 1

    # --- 1D CNN on spectra
    t0 = time.time()
    Str = gather_spectra(rtr, ctr, cube)
    Sva = gather_spectra(rva, cva, cube)
    smu, ssd = Str.mean(0, keepdims=True), Str.std(0, keepdims=True) + 1e-6
    Str = (Str - smu) / ssd; Sva = (Sva - smu) / ssd
    net = nn.Sequential(
        nn.Conv1d(1, 24, 7, padding=3), nn.ReLU(), nn.BatchNorm1d(24), nn.MaxPool1d(2),
        nn.Conv1d(24, 48, 5, padding=2), nn.ReLU(), nn.BatchNorm1d(48), nn.MaxPool1d(2),
        nn.Conv1d(48, 64, 5, padding=2), nn.ReLU(), nn.BatchNorm1d(64),
        nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(64, 10))
    pred = train_cnn(net, Str[:, None, :], ytr, Sva[:, None, :], yva, epochs=12, tag="cnn1d")
    report("cnn1d", yva, pred, t0)
    torch.save({k: v.cpu() for k, v in net.state_dict().items()}, os.path.join(R.CACHE, "model_cnn1d.pt"))
    np.savez(os.path.join(R.CACHE, "spec_norm.npz"), mu=smu, sd=ssd)

    # --- 2D spectral-spatial CNN
    t0 = time.time()
    Ptr = gather_patches(rtr, ctr, arrs)
    Pva = gather_patches(rva, cva, arrs)
    # Compute stats in float64 to prevent float16 sum overflow across ~12M patch elements
    pmu = Ptr.mean((0, 2, 3), dtype=np.float64, keepdims=True).astype(np.float32)
    psd = Ptr.std((0, 2, 3), dtype=np.float64, keepdims=True).astype(np.float32) + 1e-6
    np.savez(os.path.join(R.CACHE, "patch_norm.npz"), mu=pmu, sd=psd, layers=PATCH_LAYERS, ps=PS)
    Ptr = ((Ptr.astype(np.float32) - pmu) / psd).astype(np.float16)
    Pva = ((Pva.astype(np.float32) - pmu) / psd).astype(np.float16)
    net2 = nn.Sequential(
        nn.Conv2d(8, 32, 5, padding=2), nn.ReLU(), nn.BatchNorm2d(32), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.BatchNorm2d(64), nn.MaxPool2d(2),
        nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.BatchNorm2d(64),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.25), nn.Linear(64, 10))
    pred = train_cnn(net2, Ptr, ytr, Pva, yva, epochs=14, tag="cnn2d")
    report("cnn2d", yva, pred, t0)
    torch.save({k: v.cpu() for k, v in net2.state_dict().items()}, os.path.join(R.CACHE, "model_cnn2d.pt"))

    # ---------------- ensemble (rf + xgb + cnn2d probability average) ----
    t0 = time.time()
    prf = rf.predict_proba(Xva); pxg = R.xgb_predict_proba(xg, Xva)
    net2.eval()
    eval_bs = 4096 if dev.type == "cuda" else 2048
    with torch.no_grad():
        pp = []
        for i in range(0, len(Pva), eval_bs):
            xb = torch.from_numpy(Pva[i:i + eval_bs].astype(np.float32)).to(dev, non_blocking=True)
            pp.append(torch.softmax(net2(xb), 1).cpu().numpy())
    pc = np.concatenate(pp)
    report("ens_rf_xgb_cnn", yva, (prf + pxg + pc).argmax(1) + 1, t0)

    json.dump(res, open(os.path.join(R.CACHE, "metrics.json"), "w"), indent=1)
    print("\nsummary")
    for k, v in sorted(res.items(), key=lambda kv: -kv[1]["OA"]):
        print(f"  {k:16s} OA={v['OA']*100:5.2f}%  kappa={v['kappa']:.3f}")


if __name__ == "__main__":
    main()
