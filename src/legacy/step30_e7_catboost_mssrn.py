"""step30_e7_catboost_mssrn.py — Experiment E7:
  1) CatBoost (GPU oblivious trees, 62-dim non-SP & 70-dim ablation)
  2) Multi-Scale Spectral-Spatial Residual Attention Network (MS-SSRN-SE):
     Dual-scale 9x9 (3.3 m fine edges/materials) + 29x29 (10.5 m full tree crown vs lawn)
     with Squeeze-and-Excitation channel attention, GAP+GMP fusion, and rot/flip/gain aug.

Evaluated strictly on the exact same 56-ROI 10-class LORO AND original 39-ROI benchmark.
"""
import json
import os
import time
from collections import Counter
import numpy as np
from sklearn.utils.class_weight import compute_sample_weight
import torch
import torch.nn as nn
import torch.nn.functional as F_nn
from catboost import CatBoostClassifier

import rslib as R
import mosaic_io as M
import step19_models as S19
import step27_loro_gpu_suite as S27

NAMES = S27.NAMES
PATCH_LAYERS = S27.PATCH_LAYERS_V2
PS_LARGE = 29
PS_SMALL = 9


class SEBlock(nn.Module):
    def __init__(self, ch, r=4):
        super().__init__()
        mid = max(8, ch // r)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(ch, mid), nn.ReLU(inplace=True),
            nn.Linear(mid, ch), nn.Sigmoid(),
        )

    def forward(self, x):
        w = self.fc(x).unsqueeze(-1).unsqueeze(-1)
        return x * w


class ResSEBlock(nn.Module):
    def __init__(self, c_in, c_out, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.se = SEBlock(c_out)
        self.skip = (
            nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm2d(c_out))
            if (stride != 1 or c_in != c_out) else nn.Identity()
        )

    def forward(self, x):
        out = F_nn.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.se(self.bn2(self.conv2(out)))
        return F_nn.relu(out + self.skip(x), inplace=True)


class MultiScaleSSRN(nn.Module):
    """Dual-scale (9x9 fine + 29x29 canopy context) residual SE attention network."""
    def __init__(self, in_ch, n_cls):
        super().__init__()
        # Spectral-channel stem with SE reweighting
        self.stem_fine = nn.Sequential(
            nn.Conv2d(in_ch, 32, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True), SEBlock(32)
        )
        self.fine = nn.Sequential(
            ResSEBlock(32, 48, stride=1),
            ResSEBlock(48, 64, stride=2),
        )
        self.stem_macro = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True), SEBlock(32)
        )
        self.macro = nn.Sequential(
            ResSEBlock(32, 48, stride=2),
            ResSEBlock(48, 64, stride=2),
        )
        self.head = nn.Sequential(
            nn.Dropout(0.35),
            nn.Linear(64 * 4, 96),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(96, n_cls),
        )

    def forward(self, x_large):
        # Crop central 9x9 patch for fine scale inside GPU (zero extra host memory)
        c0 = (x_large.shape[-1] - PS_SMALL) // 2
        x_fine = x_large[:, :, c0:c0 + PS_SMALL, c0:c0 + PS_SMALL]

        ff = self.fine(self.stem_fine(x_fine))
        fm = self.macro(self.stem_macro(x_large))
        feat = torch.cat([
            ff.mean(dim=(2, 3)), ff.amax(dim=(2, 3)),
            fm.mean(dim=(2, 3)), fm.amax(dim=(2, 3)),
        ], dim=1)
        return self.head(feat)


def test_catboost_gpu():
    try:
        X = np.random.randn(32, 4).astype(np.float32)
        y = np.random.randint(0, 3, 32)
        m = CatBoostClassifier(iterations=5, depth=3, task_type="GPU", verbose=0)
        m.fit(X, y)
        return "GPU"
    except Exception as e:
        print(f"CatBoost GPU fallback to CPU ({e})", flush=True)
        return "CPU"


def train_eval_mssrn_fold(dev, P_tr, y_tr, P_te, n_cls, epochs=14, bs=256, seed=0):
    torch.manual_seed(seed)
    mu = P_tr.mean((0, 2, 3), dtype=np.float64, keepdims=True).astype(np.float32)
    sd = P_tr.std((0, 2, 3), dtype=np.float64, keepdims=True).astype(np.float32) + 1e-6

    # Keep large 29x29 patches in fp16 on GPU (~400 MB) and cast mini-batches via AMP
    T_tr = torch.from_numpy(((P_tr - mu) / sd).astype(np.float16)).to(dev)
    T_te = torch.from_numpy(((P_te - mu) / sd).astype(np.float16)).to(dev)
    Y_tr = torch.from_numpy(y_tr.astype(np.int64)).to(dev)

    counts = np.bincount(y_tr, minlength=n_cls).astype(np.float32)
    cw = np.where(counts > 0, (counts.max() / np.maximum(counts, 1.0)) ** 0.5, 0.0)
    lossf = nn.CrossEntropyLoss(weight=torch.from_numpy(cw).to(dev), label_smoothing=0.03)

    net = MultiScaleSSRN(P_tr.shape[1], n_cls).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda"))
    n = len(y_tr)

    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n, device=dev)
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
                logits = net(xb)
                loss = lossf(logits, Y_tr[idx])
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        sched.step()

    net.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(T_te), 1024):
            with torch.amp.autocast("cuda", enabled=(dev.type == "cuda")):
                logits = net(T_te[i:i + 1024].float())
            probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    del T_tr, T_te, Y_tr, net
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(probs, axis=0)


def main():
    t_all = time.time()
    d = np.load(os.path.join(R.CACHE, "ds.npz"))
    Xva, yva, roiva = d["Xva"], d["yva"], d["roiva"]
    rva, cva = d["rva"], d["cva"]
    meta = json.load(open(os.path.join(R.CACHE, "ds_meta.json")))
    feat_names = meta["feat_names"]
    nosp_idx = [i for i, n in enumerate(feat_names) if not n.startswith("sp_")]

    rois = [(r["id"], r["cls"]) for r in meta["rois"]]
    cnt = Counter(c for _, c in rois)
    ids = [i for i, c in rois if cnt[c] >= 2]
    eval_mask = np.isin(roiva, ids)
    m39 = roiva <= 39

    cb_task = test_catboost_gpu()
    dev = R.get_torch_device()
    print(f"E7 Benchmark: {len(ids)} ROIs (10 classes) | CatBoost={cb_task} | PyTorch={dev}", flush=True)

    results = {}
    oof = {}

    def run_catboost(tag, X_mat):
        t0 = time.time()
        P = np.zeros((len(yva), 10), dtype=np.float32)
        for fi, r in enumerate(ids):
            m_tr = np.isin(roiva, [x for x in ids if x != r])
            m_te = roiva == r
            Xtr, ytr = X_mat[m_tr], yva[m_tr]
            cls = np.unique(ytr)
            idx_map = {int(c): i for i, c in enumerate(cls)}
            yy = np.array([idx_map[int(c)] for c in ytr], dtype=np.int64)
            sw = np.power(compute_sample_weight("balanced", yy), 0.5)
            mdl = CatBoostClassifier(
                iterations=600, depth=6, learning_rate=0.07, l2_leaf_reg=5.0,
                loss_function="MultiClass", task_type=cb_task,
                random_seed=0, verbose=0,
            )
            mdl.fit(Xtr, yy, sample_weight=sw)
            pr = mdl.predict_proba(X_mat[m_te])
            full = np.zeros((m_te.sum(), 10), dtype=np.float32)
            for j, c in enumerate(cls):
                full[:, int(c) - 1] = pr[:, j]
            P[m_te] = full
            if (fi + 1) % 14 == 0:
                print(f"  [{tag}] fold {fi+1}/{len(ids)} ({time.time()-t0:.0f}s)", flush=True)
        secs = round(time.time() - t0, 1)
        oof[tag] = P
        r56 = S27.eval_from_proba(yva, P, eval_mask)
        r39 = S27.eval_from_proba(yva, P, m39)
        r56["seconds"] = secs
        results[tag] = dict(all56=r56, orig39=r39, seconds=secs)
        S27.print_result(tag + " [56]", r56, secs)
        print(f"   [orig39] OA={r39['OA']*100:.2f}% kappa={r39['kappa']:.3f} macroF1={r39['macro_f1']:.3f}", flush=True)

    run_catboost("catboost_nosp", Xva[:, nosp_idx])
    run_catboost("catboost_70d", Xva)

    # 3. Multi-Scale Spectral-Spatial Residual SE Network (9x9 + 29x29)
    F = np.memmap(os.path.join(R.CACHE, "feats.f32"), dtype=np.float32, mode="r",
                  shape=(len(feat_names), M.H, M.W))
    layers = [l for l in PATCH_LAYERS if l in feat_names]
    arrs = [np.asarray(F[feat_names.index(n)], dtype=np.float32) for n in layers]
    t0 = time.time()
    P29 = S19.gather_patches(rva, cva, arrs, ps=PS_LARGE)  # (N, 12, 29, 29) float16
    print(f"Gathered 29x29 patches {P29.shape} ({P29.nbytes/1e6:.0f} MB) in {time.time()-t0:.1f}s", flush=True)

    t0 = time.time()
    P_ms = np.zeros((len(yva), 10), dtype=np.float32)
    for fi, r in enumerate(ids):
        m_tr = np.isin(roiva, [x for x in ids if x != r])
        m_te = roiva == r
        ytr = yva[m_tr]
        cls = np.unique(ytr)
        idx_map = {int(c): i for i, c in enumerate(cls)}
        yy = np.array([idx_map[int(c)] for c in ytr], dtype=np.int64)
        sub = S27.balanced_cap_indices(yy, cap_per_cls=1600, seed=fi)
        tr_idx = np.where(m_tr)[0][sub]
        te_idx = np.where(m_te)[0]
        pr = train_eval_mssrn_fold(dev, P29[tr_idx].astype(np.float32), yy[sub],
                                   P29[te_idx].astype(np.float32), len(cls), epochs=14, seed=fi)
        full = np.zeros((m_te.sum(), 10), dtype=np.float32)
        for j, c in enumerate(cls):
            full[:, int(c) - 1] = pr[:, j]
        P_ms[m_te] = full
        if (fi + 1) % 14 == 0:
            print(f"  [ms_ssrn_gpu] fold {fi+1}/{len(ids)} ({time.time()-t0:.0f}s)", flush=True)

    secs = round(time.time() - t0, 1)
    oof["ms_ssrn_gpu"] = P_ms
    r56 = S27.eval_from_proba(yva, P_ms, eval_mask)
    r39 = S27.eval_from_proba(yva, P_ms, m39)
    r56["seconds"] = secs
    results["ms_ssrn_gpu"] = dict(all56=r56, orig39=r39, seconds=secs)
    S27.print_result("ms_ssrn_gpu [56]", r56, secs)
    print(f"   [orig39] OA={r39['OA']*100:.2f}% kappa={r39['kappa']:.3f} macroF1={r39['macro_f1']:.3f}", flush=True)

    exp_dir = os.path.join(R.CACHE, "experiments")
    out_json = os.path.join(exp_dir, "e7_catboost_mssrn.json")
    json.dump(dict(total_seconds=round(time.time() - t_all, 1), catboost_task=cb_task,
                   patch_layers=layers, results=results),
              open(out_json, "w"), indent=1)
    np.savez_compressed(os.path.join(exp_dir, "e7_catboost_mssrn_oof.npz"),
                        yva=yva, roiva=roiva, eval_mask=eval_mask, **oof)
    print(f"Saved {out_json} (total {time.time()-t_all:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
