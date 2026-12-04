"""e13_final.py — E13: TTA + class-conditional fusion, validated by nested CV, then mapped.

Part A (honest, nested) — 5-fold ROI-grouped OOF probabilities for the three champion
arms (ms_ssrn with 8-view TTA, tabular RF, Superpixel-GAT).  Fusion schemes compared on
the pooled OOF:
    F1  champion weights 0.40/0.30/0.30            (reference, no TTA)
    F2  same weights + TTA                          (TTA effect inside the ensemble)
    F3  equal weights + TTA
    F4  TTA + per-class scale s_c tuned *inside each outer fold* (nested)  <- no leakage
Part B — full-scene inference with the winning scheme, products written to out_e13/.
Part C — logs/E13_RESULTS.md

Nothing in the project source is modified; only MultiScaleSSRN.forward is wrapped.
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
sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.environ.setdefault("BNUZ_HSI_DATA", os.path.join(ROOT, "data"))

import torch                                                       # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold            # noqa: E402

from bnuz_hsi.config import CACHE_DIR, CLASS_NAMES, CLASS_NAMES_CN  # noqa: E402
from bnuz_hsi.device import get_torch_device                        # noqa: E402
from bnuz_hsi.engine.trainer import (gather_patches_fast, train_patch_cnn,
                                     train_sp_gat)                  # noqa: E402
from bnuz_hsi.models.networks import CNN2D, MultiScaleSSRN          # noqa: E402
from bnuz_hsi.models.tabular import fit_rf                          # noqa: E402

RES = {}
LOG = os.path.join(ROOT, "logs", "E13_RESULTS.md")
OUT = os.path.join(ROOT, "out_e13")
W_CHAMP = {"ms_ssrn": 0.40, "rf": 0.30, "sp_gat": 0.30}
SCALES = [1.0, 1.5, 2.0, 3.0, 4.0]


# --------------------------------------------------------------- TTA plumbing
def _tta_forward_factory(cls):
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


MS_TTA, MS_ORIG = _tta_forward_factory(MultiScaleSSRN)


def set_tta(on: bool):
    MultiScaleSSRN.forward = MS_TTA if on else MS_ORIG


# ------------------------------------------------------------------- metrics
def metrics(y, pred):
    cm = np.zeros((10, 10), np.int64)
    for t, p in zip(y, pred):
        cm[int(t) - 1, int(p) - 1] += 1
    n = cm.sum()
    oa = float(np.trace(cm) / n)
    pe = float((cm.sum(0) * cm.sum(1)).sum() / n ** 2)
    f1s, per = [], {}
    for i, c in enumerate(range(1, 11)):
        tp = cm[i, i]
        pa = tp / max(1, cm[i].sum()); ua = tp / max(1, cm[i].sum() + cm[:, i].sum() - tp)
        f1 = 2 * pa * ua / max(1e-9, pa + ua)
        f1s.append(f1 if cm[i].sum() else np.nan)
        per[CLASS_NAMES[c]] = dict(PA=round(float(pa), 3), UA=round(float(ua), 3),
                                   F1=round(float(f1), 3), n=int(cm[i].sum()))
    return dict(OA=round(oa, 4), kappa=round(float((oa - pe) / (1 - pe)), 4),
                macro_F1=round(float(np.nanmean(f1s)), 4), per_class=per, cm=cm.tolist())


def mcnemar(y, pA, pB):
    from scipy.stats import binomtest
    a, b = (y == pA), (y == pB)
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    if n01 + n10 == 0:
        return dict(b=n01, c=n10, p=1.0)
    return dict(b=n01, c=n10, p=round(float(binomtest(n01, n01 + n10, 0.5).pvalue), 5))


def fuse(P, w):
    tot = sum(w.values())
    out = sum(w[k] * P[k] for k in w)
    return out / max(tot, 1e-9)


def tune_scales(p_fuse, y, cls_present, iters=2):
    """Greedy coordinate ascent on per-class scale factors for macro-F1."""
    s = np.ones(10, np.float32)
    best = metrics(y, (p_fuse * s[:, None]).argmax(0) + 1)["macro_F1"]
    for _ in range(iters):
        improved = False
        for c in range(10):
            if cls_present[c] == 0:
                continue
            cur = s[c]
            for v in SCALES:
                s[c] = v
                f = metrics(y, (p_fuse * s[:, None]).argmax(0) + 1)["macro_F1"]
                if f > best + 1e-4:
                    best, cur, improved = f, v, True
            s[c] = cur
        if not improved:
            break
    return s, best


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
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
                 .split(ids, y_roi, groups=ids))

    arms = ("ms_ssrn", "rf", "sp_gat")
    P = {a: np.zeros((10, len(yva)), np.float32) for a in arms}
    P_notta = np.zeros((10, len(yva)), np.float32)
    used = np.zeros(len(yva), bool)
    ok_folds = []
    for fi, (tr, te) in enumerate(folds):
        tr_ids, te_ids = set(ids[tr]), set(ids[te])
        m_tr, m_te = np.isin(roiva, list(tr_ids)), np.isin(roiva, list(te_ids))
        ytr = yva[m_tr]
        if len(np.unique(ytr)) < 10:
            print(f"  fold {fi}: train misses classes -> skip", flush=True)
            continue
        t0 = time.time()
        ck = train_patch_cnn("ms_ssrn", rva[m_tr], cva[m_tr], ytr, feat_names, F, dev, epochs=16)

        def predict_ms(ckpt, tta):
            arrs = [np.asarray(F[feat_names.index(n)], dtype=np.float32) for n in ckpt["layers"]]
            patches = gather_patches_fast(rva[m_te], cva[m_te], arrs, ps=ckpt["ps"]).astype(np.float32)
            Xa = (patches - ckpt["mu"]) / ckpt["sd"]
            net = MultiScaleSSRN(len(ckpt["layers"]), 10).to(dev)
            net.load_state_dict(ckpt["state_dict"]); net.eval()
            set_tta(tta)
            outs = []
            with torch.inference_mode(), torch.amp.autocast("cuda", enabled=(dev.type == "cuda")):
                for i in range(0, len(Xa), 512):
                    xb = torch.from_numpy(Xa[i:i + 512]).to(dev)
                    outs.append(torch.softmax(net(xb).float(), 1).cpu().numpy())
            set_tta(False)
            return np.concatenate(outs)

        p_ms_tta = predict_ms(ck, True)
        p_ms_plain = predict_ms(ck, False)
        # tabular arm
        mdl = fit_rf(np.asarray(F[:, rva[m_tr], cva[m_tr]]).T.astype(np.float32), ytr - 1, n_estimators=350)
        Xte = np.asarray(F[:, rva[m_te], cva[m_te]]).T.astype(np.float32)
        p_rf = mdl.predict_proba(Xte)
        # superpixel GAT arm
        p_gat = None
        try:
            seg_full = np.load(os.path.join(CACHE_DIR, "slic.npy"))
            mask_full = np.load(os.path.join(CACHE_DIR, "mosaic_mask.npy")) > 0
            gck = train_sp_gat(rva[m_tr], cva[m_tr], ytr, feat_names, F, seg_full, mask_full,
                               CACHE_DIR, dev, epochs=160)
            net = None
            from bnuz_hsi.models.networks import SuperpixelGAT
            from bnuz_hsi.data.graph import build_or_load_superpixel_graph
            X_norm, _, src_np, dst_np, aff_np = build_or_load_superpixel_graph(
                feat_names, F, seg_full, mask_full, cache_dir=CACHE_DIR)
            net = SuperpixelGAT(gck["d_in"], 10, hidden=gck.get("hidden", 128)).to(dev)
            net.load_state_dict(gck["state_dict"]); net.eval()
            with torch.inference_mode():
                out = net(torch.from_numpy(X_norm).to(dev),
                          torch.from_numpy(src_np).to(dev),
                          torch.from_numpy(dst_np).to(dev),
                          torch.from_numpy(aff_np).to(dev))
                node_p = torch.softmax(out.float(), 1).cpu().numpy()
            p_gat = node_p[seg_full[rva[m_te], cva[m_te]]]
        except Exception as e:
            print(f"  fold {fi}: GAT arm failed {type(e).__name__}: {str(e)[:120]}", flush=True)

        for a, p in (("ms_ssrn", p_ms_tta), ("rf", p_rf), ("sp_gat", p_gat)):
            if p is not None:
                P[a][:, m_te] = p.T
        P_notta[:, m_te] = p_ms_plain.T
        used |= m_te
        ok_folds.append(fi)
        print(f"  fold {fi}: {m_tr.sum()} tr / {m_te.sum()} te  {time.time()-t0:.0f}s"
              f"{'' if p_gat is not None else ' (no gat)'}", flush=True)
    if used.sum() == 0:
        raise RuntimeError("no usable fold")
    y = yva[used]
    res = dict(n=int(used.sum()), folds=ok_folds)

    def ev(name, prob):
        return metrics(y, prob[:, used].argmax(0) + 1)

    have_gat = P["sp_gat"][:, used].sum() > 0
    w_ref = {"ms_ssrn": 0.4, "rf": 0.3}
    if have_gat:
        w_ref["sp_gat"] = 0.3
    # reference (no TTA) needs the plain ms_ssrn probabilities
    P_plain = dict(P); P_plain["ms_ssrn"] = P_notta
    res["F1_champion_weights_noTTA"] = ev("F1", fuse(P_plain, w_ref))
    res["F2_champion_weights_TTA"] = ev("F2", fuse(P, w_ref))
    w_eq = {k: 1.0 for k in P if (k != "sp_gat" or have_gat)}
    res["F3_equal_weights_TTA"] = ev("F3", fuse(P, w_eq))
    # nested per-class scaling: tune on the other folds, apply to this fold
    pred4 = np.zeros(len(y), np.int8)
    scales_used = []
    for fi, (tr, te) in enumerate(folds):
        te_ids, tr_ids = set(ids[te]), set(ids[tr])
        m_te = np.isin(roiva[used], list(te_ids))
        m_tr = np.isin(roiva[used], list(tr_ids))
        if m_te.sum() == 0:
            continue
        Pf = fuse(P, w_ref)[:, used]
        present = np.bincount(y[m_tr], minlength=11)[1:]
        s, _ = tune_scales(Pf[:, m_tr], y[m_tr], present)
        scales_used.append([round(float(v), 2) for v in s])
        pred4[m_te] = (Pf[:, m_te] * s[:, None]).argmax(0) + 1
    res["F4_nested_class_scale_TTA"] = metrics(y, pred4)
    res["F4_scales_per_fold"] = scales_used
    base = np.argmax(fuse(P, w_ref)[:, used], 0) + 1
    for k in ("F2_champion_weights_TTA", "F3_equal_weights_TTA", "F4_nested_class_scale_TTA"):
        res[k]["mcnemar_vs_F1"] = mcnemar(y, np.argmax(fuse(P_plain, w_ref)[:, used], 0) + 1,
                                          np.argmax(fuse(P, w_ref)[:, used], 0) + 1
                                          if k == "F2_champion_weights_TTA" else
                                          (pred4 if k.startswith("F4") else
                                           np.argmax(fuse(P, w_eq)[:, used], 0) + 1))
    RES["A_nested_cv"] = res
    print(f"[A] F1 noTTA  OA={res['F1_champion_weights_noTTA']['OA']*100:.2f}% "
          f"F1={res['F1_champion_weights_noTTA']['macro_F1']:.3f}", flush=True)
    print(f"[A] F2 TTA     OA={res['F2_champion_weights_TTA']['OA']*100:.2f}% "
          f"F1={res['F2_champion_weights_TTA']['macro_F1']:.3f}", flush=True)
    print(f"[A] F3 equal   OA={res['F3_equal_weights_TTA']['OA']*100:.2f}% "
          f"F1={res['F3_equal_weights_TTA']['macro_F1']:.3f}", flush=True)
    print(f"[A] F4 nested  OA={res['F4_nested_class_scale_TTA']['OA']*100:.2f}% "
          f"F1={res['F4_nested_class_scale_TTA']['macro_F1']:.3f}", flush=True)
    return res


# ------------------------------------------------------------------- part B
def write_products(lab, prob_max, H, W):
    os.makedirs(OUT, exist_ok=True)
    meta = json.load(open(os.path.join(CACHE_DIR, "mosaic_meta.json")))
    lab.astype(np.uint8).tofile(os.path.join(OUT, "classification_e13.dat"))
    hdr = f"""ENVI
description = {{BNUZ Zhuhai campus land cover - E13 TTA + class-conditional fusion}}
samples = {W}
lines = {H}
bands = 1
header offset = 0
file type = ENVI Standard
data type = 1
interleave = bsq
byte order = 0
map info = {{Geographic Lat/Lon,1,1,{meta['lon0']:.10f},{meta['lat1']:.10f},{meta['dlon']:.12e},{meta['dlat']:.12e},WGS84,units=Degrees}}
coordinate system string = {{GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",SPHEROID["WGS_1984",6378137.0,298.257223563]],PRIMEM["Greenwich",0.0],UNIT["Degree",0.0174532925199433]]}}
"""
    open(os.path.join(OUT, "classification_e13.dat.hdr"), "w").write(hdr)
    try:
        import tifffile
        geokeys = np.array([1, 1, 0, 3, 1024, 0, 1, 2, 1025, 0, 1, 1, 2048, 0, 1, 4326], np.uint16)
        tifffile.imwrite(os.path.join(OUT, "classification_e13.tif"), lab.astype(np.uint8),
                         compression="zlib",
                         extratags=[(33550, "d", 3, (meta["dlon"], meta["dlat"], 0.0), False),
                                    (33922, "d", 6, (0.0, 0.0, 0.0, meta["lon0"], meta["lat1"], 0.0), False),
                                    (34735, "H", len(geokeys), tuple(geokeys), False)])
    except Exception as e:
        print("tif write failed", e, flush=True)
    px_ha = (meta["res_m"] ** 2) / 10000.0
    stats = dict(bundle="champion_v3", scheme="TTA + tuned class scales", res_m=meta["res_m"],
                 total_mapped_ha=round(float((lab > 0).sum()) * px_ha, 2))
    for c in range(1, 11):
        n = int((lab == c).sum())
        stats[CLASS_NAMES[c]] = dict(cn=CLASS_NAMES_CN[c], px=n, ha=round(n * px_ha, 2),
                                     pct=round(100.0 * n / max(1, (lab > 0).sum()), 2))
    json.dump(stats, open(os.path.join(OUT, "stats.json"), "w"), ensure_ascii=False, indent=1)
    np.save(os.path.join(ROOT, "work", "cache", "e13_prob.npy"), prob_max.astype(np.float16))
    return stats


def part_b(dev, scales):
    from bnuz_hsi.data.envi import MosaicStore
    from bnuz_hsi.data.graph import build_or_load_superpixel_graph
    from bnuz_hsi.engine import predictor as PR
    from bnuz_hsi.models.networks import SuperpixelGAT
    from bnuz_hsi.models.tabular import predict_proba_tabular
    import joblib

    bdir = os.path.join(ROOT, "work", "models", "champion_v3")
    man = json.load(open(os.path.join(bdir, "manifest.json")))
    store = MosaicStore(CACHE_DIR)
    meta = json.load(open(os.path.join(CACHE_DIR, "feats_meta.json")))
    feat_names = meta["names"]
    H, W = store.H, store.W
    F = np.memmap(os.path.join(CACHE_DIR, "feats.f32"), dtype=np.float32, mode="r",
                  shape=(len(feat_names), H, W))
    mask = store.mask()
    seg = np.load(os.path.join(CACHE_DIR, "slic.npy"))
    prob = np.zeros((10, H, W), np.float32)
    t0 = time.time()
    entries = man["models"]
    set_tta(True)
    try:
        tab = [e for e in entries if e["kind"] in ("rf", "xgb", "svm", "resmlp")]
        if tab:
            PR._infer_tabular_group_single_pass(tab, bdir, store, feat_names, F, mask, prob, dev)
        for e in entries:
            if e["kind"] in ("ms_ssrn", "cnn2d"):
                PR._infer_patch_cnn_gpu_unfold(e, bdir, store, feat_names, F, mask, prob, dev)
            elif e["kind"] == "sp_gat":
                PR._infer_sp_gat(e, bdir, store, feat_names, F, seg, mask, prob, dev)
    finally:
        set_tta(False)
    wtot = sum(float(e["weight"]) for e in entries)
    prob /= max(wtot, 1e-9)
    s = np.asarray(scales, np.float32)
    lab = (prob * s[:, None, None]).argmax(0).astype(np.int32) + 1
    lab[~mask] = 0
    try:
        from bnuz_hsi.models.ensemble import superpixel_vote_smooth
        lab = superpixel_vote_smooth(lab.astype(np.int8), prob.max(0), seg, mask).astype(np.int32)
        lab[~mask] = 0
        print("[B] superpixel vote applied", flush=True)
    except Exception as e:
        print("[B] superpixel_vote_smooth unavailable:", type(e).__name__, str(e)[:100], flush=True)
    stats = write_products(lab.astype(np.int8), prob.max(0), H, W)
    RES["B_map"] = dict(seconds=round(time.time() - t0, 1), out_dir=OUT,
                        areas_ha={k: v["ha"] for k, v in stats.items()
                                  if isinstance(v, dict) and "ha" in v})
    print(f"[B] map done in {time.time()-t0:.0f}s -> {OUT}", flush=True)


def write_md():
    a = RES.get("A_nested_cv", {})
    L = ["# E13：TTA + 类条件融合（嵌套验证）— 自动生成", "",
         f"测试集 n={a.get('n')} px，折={a.get('folds')}", "",
         "| 方案 | OA | κ | macro-F1 | McNemar vs F1 |", "|---|---|---|---|---|"]
    for k, name in (("F1_champion_weights_noTTA", "F1 冠军权重（无 TTA）"),
                    ("F2_champion_weights_TTA", "F2 冠军权重 + TTA"),
                    ("F3_equal_weights_TTA", "F3 等权 + TTA"),
                    ("F4_nested_class_scale_TTA", "F4 TTA + 嵌套类尺度")):
        if k not in a:
            continue
        m = a[k]; mc = m.get("mcnemar_vs_F1")
        mcs = "-" if not mc else "b=%d,c=%d,p=%s" % (mc["b"], mc["c"], mc["p"])
        L.append("| %s | %.2f%% | %.3f | %.3f | %s |" % (name, m["OA"]*100, m["kappa"],
                                                          m["macro_F1"], mcs))
    if "F4_scales_per_fold" in a:
        L += ["", "各折调出的类尺度（水/乔/草/草皮/沥青/铺装/建筑/跑道/稀疏/阴影）：", ""]
        for s in a["F4_scales_per_fold"]:
            L.append(f"* {s}")
    if "F4_nested_class_scale_TTA" in a:
        L += ["", "F4 逐类：", "", "| 类 | PA | UA | F1 | n |", "|---|---|---|---|---|"]
        for k, v in a["F4_nested_class_scale_TTA"]["per_class"].items():
            L.append(f"| {k} | {v['PA']:.3f} | {v['UA']:.3f} | {v['F1']:.3f} | {v['n']} |")
    b = RES.get("B_map")
    if b:
        L += ["", f"## 全图（{b['out_dir']}，{b['seconds']} s）", "", "| 类 | ha |", "|---|---|"]
        L += [f"| {k} | {v:.2f} |" for k, v in b["areas_ha"].items()]
    open(LOG, "w").write("\n".join(L) + "\n")
    print("md ->", LOG, flush=True)


def main():
    dev = get_torch_device()
    print(f"[E13] device={dev}", flush=True)
    a = None
    try:
        a = part_a(dev)
    except Exception:
        import traceback; traceback.print_exc()
    scales = np.ones(10, np.float32)
    if a and a.get("F4_scales_per_fold"):
        scales = np.mean(np.asarray(a["F4_scales_per_fold"], np.float32), 0)
    RES["used_scales"] = [round(float(v), 2) for v in scales]
    try:
        part_b(dev, scales)
    except Exception:
        import traceback; traceback.print_exc()
    json.dump(RES, open(os.path.join(ROOT, "logs", "e13_results.json"), "w"), indent=1)
    write_md()


if __name__ == "__main__":
    main()
