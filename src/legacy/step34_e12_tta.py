"""e12_tta.py — E12: test-time augmentation (TTA) for the spectral-spatial arm, plus
a fair cross-validated measurement of whether TTA actually helps.

Why TTA: the trainer already augments with flips/rot90 (+4% multiplicative jitter),
so the network is *invariant to the dihedral group by construction*.  Averaging the
8 dihedral views at test time is therefore a free, safe variance reduction with no
retraining and no new data.

Parts
  A  honest CV: ROI-grouped 5-fold on the ms_ssrn arm, plain vs 8-way TTA
  B  deliverable: full-scene inference on the champion_v3 bundle with TTA enabled
     (monkey-patches MultiScaleSSRN.forward only; weights, blending and products
     stay byte-identical to the normal pipeline) -> out_tta/
  C  results -> logs/E12_RESULTS.md
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

ROOT = os.environ.get("HSI_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
CODE = os.path.join(ROOT, "code")
sys.path.insert(0, os.path.join(CODE, "src"))
os.environ.setdefault("BNUZ_HSI_DATA", os.path.join(ROOT, "data"))

import torch                                                     # noqa: E402
import torch.nn as nn                                            # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold          # noqa: E402

from bnuz_hsi.config import CACHE_DIR, CLASS_NAMES               # noqa: E402
from bnuz_hsi.device import get_torch_device                     # noqa: E402
from bnuz_hsi.engine.trainer import gather_patches_fast, train_patch_cnn  # noqa: E402
from bnuz_hsi.models.networks import CNN2D, MultiScaleSSRN        # noqa: E402

RES = {}
LOG = os.path.join(ROOT, "logs", "E12_RESULTS.md")


# ---------------------------------------------------------------- TTA forward
def make_tta_forward(cls):
    orig = cls.forward

    def forward(self, x):
        acc = None
        for k in range(4):
            xr = torch.rot90(x, k, dims=[2, 3])
            for flip in (False, True):
                xv = torch.flip(xr, dims=[3]) if flip else xr
                o = orig(self, xv)
                acc = o if acc is None else acc + o
        return acc / 8.0

    return forward, orig


_MS_TTA_FW, _MS_ORIG = make_tta_forward(MultiScaleSSRN)
orig_forward = {MultiScaleSSRN: _MS_ORIG}


def metrics(y, pred):
    cm = np.zeros((10, 10), np.int64)
    for t, p in zip(y, pred):
        cm[int(t) - 1, int(p) - 1] += 1
    n = cm.sum()
    oa = np.trace(cm) / n
    pe = (cm.sum(0) * cm.sum(1)).sum() / n ** 2
    kappa = (oa - pe) / (1 - pe)
    f1s, per = [], {}
    for i, c in enumerate(range(1, 11)):
        tp = cm[i, i]
        pa = tp / max(1, cm[i].sum()); ua = tp / max(1, cm[i].sum() + cm[:, i].sum() - tp)
        f1 = 2 * pa * ua / max(1e-9, pa + ua)
        f1s.append(f1 if cm[i].sum() else np.nan)
        per[CLASS_NAMES[c]] = dict(PA=round(float(pa), 3), UA=round(float(ua), 3),
                                   F1=round(float(f1), 3), n=int(cm[i].sum()))
    return dict(OA=round(float(oa), 4), kappa=round(float(kappa), 4),
                macro_F1=round(float(np.nanmean(f1s)), 4), per_class=per)


def predict_ckpt(ckpt, rva, cva, feat_names, F, dev, tta=False):
    kind, ps = ckpt["kind"], ckpt["ps"]
    layers = ckpt["layers"]
    arrs = [np.asarray(F[feat_names.index(n)], dtype=np.float32) for n in layers]
    P = gather_patches_fast(rva, cva, arrs, ps=ps).astype(np.float32)
    X = (P - ckpt["mu"]) / ckpt["sd"]
    net = (MultiScaleSSRN(len(layers), 10) if kind == "ms_ssrn" else CNN2D(len(layers), 10)).to(dev)
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    if tta:
        fw, _ = make_tta_forward(type(net))
        type(net).forward = fw
    out = []
    with torch.inference_mode(), torch.amp.autocast("cuda", enabled=(dev.type == "cuda")):
        for i in range(0, len(X), 512):
            xb = torch.from_numpy(X[i:i + 512].astype(np.float16).astype(np.float32)).to(dev)
            out.append(torch.softmax(net(xb).float(), 1).cpu().numpy())
    if tta:
        type(net).forward = orig_forward[type(net)]
    return np.concatenate(out)


# ------------------------------------------------------------------- part A
def part_a(dev):
    d = np.load(os.path.join(CACHE_DIR, "ds.npz"))
    rva, cva, yva, roiva = d["rva"], d["cva"], d["yva"], d["roiva"]
    meta = json.load(open(os.path.join(CACHE_DIR, "ds_meta.json")))
    feat_names = meta["feat_names"]
    H, W = np.load(os.path.join(CACHE_DIR, "mosaic_mask.npy")).shape
    F = np.memmap(os.path.join(CACHE_DIR, "feats.f32"), dtype=np.float32, mode="r",
                  shape=(len(feat_names), H, W))
    ids = np.unique(roiva)
    cls_of = {r["id"]: r["cls"] for r in meta["rois"]}
    y_roi = np.array([cls_of[int(i)] for i in ids])
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    folds = list(sgkf.split(ids, y_roi, groups=ids))
    plain_pred = np.zeros(len(yva), np.int8)
    tta_pred = np.zeros(len(yva), np.int8)
    used = np.zeros(len(yva), bool)
    for fi, (tr, te) in enumerate(folds):
        tr_ids, te_ids = set(ids[tr]), set(ids[te])
        m_tr = np.isin(roiva, list(tr_ids))
        m_te = np.isin(roiva, list(te_ids))
        ytr = yva[m_tr]
        if len(np.unique(ytr)) < 10:
            miss = [CLASS_NAMES[c] for c in range(1, 11) if c not in set(np.unique(ytr).tolist())]
            print(f"  fold {fi}: training set misses {miss} -> fold skipped", flush=True)
            continue
        t0 = time.time()
        ckpt = train_patch_cnn("ms_ssrn", rva[m_tr], cva[m_tr], ytr, feat_names, F, dev, epochs=16)
        p0 = predict_ckpt(ckpt, rva[m_te], cva[m_te], feat_names, F, dev, tta=False)
        p1 = predict_ckpt(ckpt, rva[m_te], cva[m_te], feat_names, F, dev, tta=True)
        plain_pred[m_te] = p0.argmax(1) + 1
        tta_pred[m_te] = p1.argmax(1) + 1
        used |= m_te
        print(f"  fold {fi}: {len(np.unique(ytr))} classes, {m_tr.sum()} train / {m_te.sum()} test, "
              f"{time.time()-t0:.0f}s", flush=True)
    if used.sum() == 0:
        print("  no usable fold", flush=True)
        return
    y = yva[used]
    RES["A_cv_ms_ssrn"] = dict(n=int(used.sum()), folds_used=int(used.any()),
                               plain=metrics(y, plain_pred[used]),
                               tta=metrics(y, tta_pred[used]),
                               agreement=round(float((plain_pred[used] == tta_pred[used]).mean()), 4))
    a = RES["A_cv_ms_ssrn"]
    print(f"[A] ms_ssrn plain OA={a['plain']['OA']*100:.2f}% F1={a['plain']['macro_F1']:.3f} | "
          f"TTA OA={a['tta']['OA']*100:.2f}% F1={a['tta']['macro_F1']:.3f} | "
          f"agreement={a['agreement']*100:.1f}%", flush=True)


# ------------------------------------------------------------------- part B


def part_b():
    import bnuz_hsi.engine.predictor as P
    from bnuz_hsi.engine.predictor import run_production_inference
    from bnuz_hsi.config import OUT_DIR
    out_tta = os.path.join(ROOT, "out_tta")
    os.makedirs(out_tta, exist_ok=True)
    fw, of = make_tta_forward(MultiScaleSSRN)
    orig_forward[MultiScaleSSRN] = of
    MultiScaleSSRN.forward = fw
    print("[B] TTA forward installed on MultiScaleSSRN (8 dihedral views)", flush=True)
    t0 = time.time()
    try:
        run_production_inference(bundle_name="champion_v3", out_dir=out_tta)
    finally:
        MultiScaleSSRN.forward = of
    RES["B_full_map_tta"] = dict(out_dir=out_tta, seconds=round(time.time() - t0, 1))
    st = os.path.join(out_tta, "stats.json")
    if os.path.exists(st):
        s = json.load(open(st))
        RES["B_full_map_tta"]["areas_ha"] = {k: v["ha"] for k, v in s.items()
                                             if isinstance(v, dict) and "ha" in v}
        RES["B_full_map_tta"]["infer_seconds"] = s.get("total_infer_seconds")
    print(f"[B] done in {time.time()-t0:.0f}s -> {out_tta}", flush=True)


def write_md():
    lines = ["# E12：测试时增强（TTA）验证与成图 — 自动生成", ""]
    a = RES.get("A_cv_ms_ssrn")
    if a:
        lines += ["## A 诚实的交叉验证（ROI 分组 5 折，ms_ssrn 单臂）", "",
                  f"n={a['n']} px；plain vs 8 向 TTA：", "",
                  "| 变体 | OA | κ | macro-F1 |", "|---|---|---|---|",
                  f"| plain | {a['plain']['OA']*100:.2f}% | {a['plain']['kappa']:.3f} | {a['plain']['macro_F1']:.3f} |",
                  f"| **TTA** | **{a['tta']['OA']*100:.2f}%** | **{a['tta']['kappa']:.3f}** | **{a['tta']['macro_F1']:.3f}** |",
                  "", f"两图预测一致率 {a['agreement']*100:.1f}%", "",
                  "逐类（TTA）：", "", "| 类 | PA | UA | F1 | n |", "|---|---|---|---|---|"]
        for k, v in a["tta"]["per_class"].items():
            lines.append(f"| {k} | {v['PA']:.3f} | {v['UA']:.3f} | {v['F1']:.3f} | {v['n']} |")
    b = RES.get("B_full_map_tta")
    if b:
        lines += ["", "## B 全图成图（champion_v3 + TTA）", "",
                  f"输出：`{b['out_dir']}`，全图推理 {b.get('infer_seconds')} s", ""]
        if b.get("areas_ha"):
            lines += ["| 类 | 面积 ha |", "|---|---|"]
            lines += [f"| {k} | {v:.2f} |" for k, v in b["areas_ha"].items()]
    open(LOG, "w").write("\n".join(lines) + "\n")
    print("md ->", LOG, flush=True)


def main():
    dev = get_torch_device()
    print(f"[E12] device={dev}", flush=True)
    try:
        part_a(dev)
    except Exception as e:
        import traceback; traceback.print_exc()
        RES["A_error"] = f"{type(e).__name__}: {e}"
    try:
        part_b()
    except Exception as e:
        import traceback; traceback.print_exc()
        RES["B_error"] = f"{type(e).__name__}: {e}"
    json.dump(RES, open(os.path.join(ROOT, "logs", "e12_results.json"), "w"), indent=1)
    write_md()


if __name__ == "__main__":
    main()
