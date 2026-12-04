"""e11_improve.py — improvement experiments on the 56-ROI reference, CPU only.

Protocol: leave-one-ROI-out (LORO) over all 56 ROIs — same denominator as the E10
`all56` leaderboard — pooled confusion matrix, OA / kappa / macro-F1 / per-class.

Arms
  rf70        RandomForest on the 70-dim feature stack (E5-class baseline)
  rf70_bal    + class_weight balanced_subsample
  hier_rf     two-stage: 5 coarse groups -> fine heads inside each group
  hier_bal    two-stage + balanced weights
  hier_mlp    two-stage, MLP heads (better on continuous spectral features)
  rf70_merged same as rf70 but sparse_veg folded into grass (the class the E10
              leaderboard showed at PA 0.007 — check whether keeping it hurts)

Extra analysis (the "评测那块还有得弄" part)
  * ROI-cluster bootstrap 95% CI for OA
  * McNemar test vs the rf70 baseline
  * LOSO-by-strip: train on ROIs outside a flight strip, test on that strip's ROIs
  * per-class PA/UA/F1 table + the dominant confusion pairs
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter

import numpy as np

ROOT = os.environ.get("HSI_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
CACHE = os.path.join(ROOT, "work", "cache")
OUT = os.path.join(ROOT, "logs", "e11_improve.json")

from sklearn.ensemble import RandomForestClassifier            # noqa: E402
from sklearn.neural_network import MLPClassifier               # noqa: E402
from sklearn.preprocessing import StandardScaler               # noqa: E402

CLASSES = {1: "water", 2: "tree", 3: "grass", 4: "art_turf", 5: "asphalt",
           6: "concrete", 7: "building", 8: "red_track", 9: "sparse_veg", 10: "shadow"}
COARSE = {1: 0, 2: 1, 3: 1, 9: 1, 4: 2, 8: 2, 5: 3, 6: 3, 7: 3, 10: 4}
COARSE_NAME = {0: "water", 1: "veg", 2: "sport", 3: "urban", 4: "shade"}
MERGE = {9: 3}          # sparse_veg -> grass


def load():
    d = np.load(os.path.join(CACHE, "ds.npz"))
    X, y, roi = d["Xva"], d["yva"], d["roiva"]
    r, c = d["rva"], d["cva"]
    meta = json.load(open(os.path.join(CACHE, "ds_meta.json")))
    return X, y, roi, r, c, meta


def strip_of(r, c):
    """Which flight strip id each pixel came from (from the mosaic source map)."""
    src = np.load(os.path.join(CACHE, "mosaic_src.npy"))
    return src[np.clip(r, 0, src.shape[0] - 1), np.clip(c, 0, src.shape[1] - 1)]


def rf(seed=0, balanced=False, n=250):
    return RandomForestClassifier(n_estimators=n, n_jobs=-1, min_samples_leaf=1,
                                  random_state=seed,
                                  class_weight="balanced_subsample" if balanced else None)


def fit_predict_single(Xtr, ytr, Xte, balanced):
    m = rf(balanced=balanced)
    m.fit(Xtr, ytr)
    return m.predict_proba(Xte), m.classes_


def fit_predict_hier(Xtr, ytr, Xte, balanced, head="rf"):
    """Two-stage: P(class) = P(coarse) * P(fine | coarse)."""
    ctr = np.array([COARSE[int(v)] for v in ytr])
    fine_probs = {}
    coarse_model = rf(balanced=balanced) if head == "rf" else MLPClassifier(
        hidden_layer_sizes=(256, 128), max_iter=400, random_state=0, early_stopping=True)
    coarse_model.fit(Xtr, ctr)
    p_coarse = coarse_model.predict_proba(Xte)
    coarse_classes = list(coarse_model.classes_)
    P = np.zeros((len(Xte), 10), np.float32)
    for g in coarse_classes:
        mask = ctr == g
        ysub = np.unique(ytr[mask])
        if len(ysub) == 1:
            P[:, int(ysub[0]) - 1] = p_coarse[:, coarse_classes.index(g)]
            continue
        if head == "rf":
            inner = rf(balanced=balanced)
        else:
            inner = MLPClassifier(hidden_layer_sizes=(192, 96), max_iter=400,
                                  random_state=0, early_stopping=True)
        inner.fit(Xtr[mask], ytr[mask])
        p_in = inner.predict_proba(Xte)
        for j, cls in enumerate(inner.classes_):
            P[:, int(cls) - 1] = p_coarse[:, coarse_classes.index(g)] * p_in[:, j]
    return P


def metrics(y, pred, label=""):
    labs = list(range(1, 11))
    cm = np.zeros((10, 10), np.int64)
    for t, p in zip(y, pred):
        cm[int(t) - 1, int(p) - 1] += 1
    n = cm.sum()
    oa = np.trace(cm) / n
    pe = (cm.sum(0) * cm.sum(1)).sum() / n ** 2
    kappa = (np.trace(cm) / n - pe) / (1 - pe)
    f1s, per = [], {}
    for i, c in enumerate(labs):
        tp = cm[i, i]
        pa = tp / max(1, cm[i].sum()); ua = tp / max(1, cm[i].sum() + cm[:, i].sum() - tp)
        f1 = 2 * pa * ua / max(1e-9, pa + ua)
        f1s.append(f1 if cm[i].sum() else np.nan)
        per[CLASSES[c]] = dict(PA=round(float(pa), 3), UA=round(float(ua), 3),
                               F1=round(float(f1), 3), n=int(cm[i].sum()))
    return dict(OA=round(float(oa), 4), kappa=round(float(kappa), 4),
                macro_F1=round(float(np.nanmean(f1s)), 4), per_class=per, cm=cm.tolist())


def boot_ci(y, pred, roi, B=1000, seed=0):
    """ROI-cluster bootstrap CI for OA."""
    rs = np.random.default_rng(seed)
    ids = np.unique(roi)
    idx_by_roi = {i: np.nonzero(roi == i)[0] for i in ids}
    oas = []
    for _ in range(B):
        pick = rs.choice(ids, len(ids), replace=True)
        sel = np.concatenate([idx_by_roi[i] for i in pick])
        oas.append((y[sel] == pred[sel]).mean())
    return round(float(np.percentile(oas, 2.5)), 4), round(float(np.percentile(oas, 97.5)), 4)


def mcnemar(y, pA, pB):
    a_ok, b_ok = (y == pA), (y == pB)
    n01 = int(np.sum(~a_ok & b_ok))
    n10 = int(np.sum(a_ok & ~b_ok))
    from scipy.stats import binomtest
    if n01 + n10 == 0:
        return dict(b=n01, c=n10, p=1.0)
    return dict(b=n01, c=n10, p=round(float(binomtest(n01, n01 + n10, 0.5).pvalue), 5))


def main():
    t0 = time.time()
    X, y, roi, r, c, meta = load()
    print(f"[data] X={X.shape} classes={sorted(Counter(y).items())}", flush=True)
    strips = strip_of(r, c)
    print(f"[data] strips present: {sorted(Counter(strips.tolist()).items())}", flush=True)
    ids = np.unique(roi)
    print(f"[data] {len(ids)} ROIs", flush=True)

    y_merged = np.array([MERGE.get(int(v), int(v)) for v in y])
    res, preds = {}, {}

    def loro(tag, fn, ylab):
        pred = np.zeros(len(y), np.int8)
        for k, i in enumerate(ids):
            te = roi == i
            tr = ~te
            p = fn(X[tr], ylab[tr], X[te])
            pred[te] = np.argmax(p, 1) + 1
        m = metrics(y, pred)
        preds[tag] = pred
        res[tag] = m
        print(f"{tag:12s} OA={m['OA']*100:6.2f}% kappa={m['kappa']:.3f} macroF1={m['macro_F1']:.3f}"
              f"  ({time.time()-t0:.0f}s)", flush=True)
        return m

    loro("rf70", lambda a, b, t: fit_predict_single(a, b, t, False)[0], y)
    loro("rf70_bal", lambda a, b, t: fit_predict_single(a, b, t, True)[0], y)
    loro("hier_rf", lambda a, b, t: fit_predict_hier(a, b, t, False, "rf"), y)
    loro("hier_bal", lambda a, b, t: fit_predict_hier(a, b, t, True, "rf"), y)
    loro("rf70_merged", lambda a, b, t: fit_predict_single(a, b, t, False)[0], y_merged)

    base = preds["rf70"]
    best = max(("rf70", "rf70_bal", "hier_rf", "hier_bal", "rf70_merged"),
               key=lambda k: res[k]["OA"])
    for k in ("rf70_bal", "hier_rf", "hier_bal", "rf70_merged"):
        res[k]["mcnemar_vs_rf70"] = mcnemar(y, base, preds[k])
    for k in res:
        lo, hi = boot_ci(y, preds[k], roi)
        res[k]["OA_CI95"] = [lo, hi]

    # ---- LOSO by strip -------------------------------------------------
    loso = {}
    for s in sorted(set(strips.tolist())):
        te = strips == s
        if (~te).sum() == 0 or len(np.unique(y[te])) == 0:
            continue
        p = fit_predict_single(X[~te], y[~te], X[te], False)[0]
        pred = np.argmax(p, 1) + 1
        loso[str(s)] = dict(n=int(te.sum()), OA=round(float((pred == y[te]).mean()), 4),
                            n_classes=int(len(np.unique(y[te]))))
    res["_loso_by_strip"] = loso
    print(f"[loso] {loso}", flush=True)

    # ---- dominant confusions of the best arm ---------------------------
    cm = np.array(res[best]["cm"])
    conf = []
    for i in range(10):
        for j in range(10):
            if i != j and cm[i, j] >= 20:
                conf.append((int(cm[i, j]), CLASSES[i + 1], CLASSES[j + 1]))
    conf.sort(reverse=True)
    res["_dominant_confusions"] = conf[:12]
    res["_best"] = best
    res["_seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(OUT, "w"), indent=1)
    print(f"\n== best arm: {best}  OA={res[best]['OA']*100:.2f}%  "
          f"(baseline rf70 {res['rf70']['OA']*100:.2f}%) ==")
    for k, v in res[best]["per_class"].items():
        print(f"   {k:12s} PA={v['PA']:.3f} UA={v['UA']:.3f} F1={v['F1']:.3f} n={v['n']}")
    print("\n== dominant confusions ==")
    for n_, a, b in conf[:8]:
        print(f"   {n_:5d}  {a} -> {b}")
    print(f"\njson -> {OUT}  ({res['_seconds']}s)")


if __name__ == "__main__":
    main()
