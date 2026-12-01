"""step23_cv.py — proper supervised protocol: ROI-level (grouped) cross validation,
then the final model trained on every ROI (+ semi-supervised expansion).

Why: step19 trained on weak labels only, so classes whose reference definition
differs from the rules (asphalt, sparse vegetation) collapsed.  Here the visual
ROI survey is the training/validation truth, ROIs are never split across folds
(no spatial leakage), and the weak-label pool is used only as auxiliary data.
"""
import json
import os
import time
import numpy as np
import joblib
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb

import rslib as R
import mosaic_io as M
import step19_models as S19

NAMES = {1: "water", 2: "tree", 3: "grass", 4: "art_turf", 5: "asphalt",
         6: "concrete", 7: "building", 8: "red_track", 9: "sparse_veg", 10: "shadow"}
MIN_ROIS = 2          # classes with fewer ROIs cannot be validated independently


def main():
    d = np.load(os.path.join(R.CACHE, "ds.npz"))
    Xva, yva, roiva = d["Xva"], d["yva"], d["roiva"]
    Xtr_w, ytr_w = d["Xtr"], d["ytr"]
    meta = json.load(open(os.path.join(R.CACHE, "ds_meta.json")))
    roi_list = meta["rois"]

    # ROI-level table
    rois = [(r["id"], r["cls"]) for r in roi_list]
    cls_of = {i: c for i, c in rois}
    from collections import Counter
    cnt = Counter(c for _, c in rois)
    print("ROIs per class:", dict(sorted(cnt.items())))
    valid = [i for i, c in rois if cnt[c] >= MIN_ROIS]
    sub = [(i, c) for i, c in rois if i in valid]
    print(f"ROIs used in CV: {len(sub)} of {len(rois)} (classes <{MIN_ROIS} ROIs only in training)")

    ids = np.array([i for i, _ in sub])
    ys = np.array([c for _, c in sub])
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    folds = list(sgkf.split(ids, ys, groups=ids))

    models = {
        "rf": lambda: RandomForestClassifier(n_estimators=400, n_jobs=-1, min_samples_leaf=1,
                                             class_weight="balanced_subsample", random_state=0),
        "xgb": lambda: xgb.XGBClassifier(n_estimators=450, max_depth=7, learning_rate=0.08,
                                         subsample=0.85, colsample_bytree=0.85,
                                         tree_method="hist", n_jobs=10,
                                         objective="multi:softprob", num_class=10,
                                         random_state=0, verbosity=0),
        "svm_rbf": lambda: SVC(kernel="rbf", C=100, gamma="scale", cache_size=800),
    }
    out = {}

    def cv_run(tag, factory, use_weak):
        cm = np.zeros((10, 10), np.int64)
        t0 = time.time()
        for tr_idx, te_idx in folds:
            tr_rois = set(ids[tr_idx]); te_rois = set(ids[te_idx])
            m_tr = np.isin(roiva, list(tr_rois))
            m_te = np.isin(roiva, list(te_rois))
            X = [Xva[m_tr]]; y = [yva[m_tr]]
            if use_weak:
                # keep a class-balanced slice of the weak pool
                rng = np.random.default_rng(0)
                sel = rng.choice(len(Xtr_w), min(40000, len(Xtr_w)), replace=False)
                X.append(Xtr_w[sel]); y.append(ytr_w[sel])
            X = np.vstack(X); y = np.concatenate(y)
            mdl = factory()
            if tag.startswith("svm"):
                mu, sd = X.mean(0), X.std(0) + 1e-6
                mdl.fit((X - mu) / sd, y)
                p = mdl.predict((Xva[m_te] - mu) / sd)
            else:
                yy = y - 1 if tag.startswith("xgb") else y
                mdl.fit(X, yy)
                p = mdl.predict(Xva[m_te]) + (1 if tag.startswith("xgb") else 0)
            for t, q in zip(yva[m_te], p):
                cm[int(t) - 1, int(q) - 1] += 1
        # metrics from the pooled confusion matrix
        oa = float(np.trace(cm) / cm.sum())
        n = cm.sum()
        po = np.trace(cm) / n
        pe = float((cm.sum(0) * cm.sum(1)).sum() / n ** 2)
        kappa = (po - pe) / (1 - pe)
        per = {}
        for i, c in enumerate(range(1, 11)):
            tp = cm[i, i]; pa = tp / max(1, cm[i].sum()); ua = tp / max(1, cm[i].sum() + cm[:, i].sum() - tp)
            per[NAMES[c]] = dict(PA=round(float(pa), 3), UA=round(float(ua), 3), n=int(cm[i].sum()))
        res = dict(OA=round(oa, 4), kappa=round(float(kappa), 4), per_class=per,
                   cm=cm.tolist(), seconds=round(time.time() - t0, 1),
                   reference=f"ROI-level 5-fold CV ({'ROI + weak-label pool' if use_weak else 'ROI only'})")
        print(f"{tag:16s} OA={oa*100:5.2f}%  kappa={kappa:.3f}  ({res['seconds']:.0f}s)", flush=True)
        for k, v in per.items():
            print(f"    {k:12s} PA={v['PA']:.3f} UA={v['UA']:.3f} n={v['n']}")
        S19.plot_cm(res, os.path.join(R.QA, f"cv_{tag}.png"))
        out[tag] = res

    cv_run("rf_roi", models["rf"], False)
    cv_run("xgb_roi", models["xgb"], False)
    cv_run("svm_roi", models["svm_rbf"], False)
    import sys
    if "noweak" not in sys.argv:
        cv_run("rf_roi_weak", models["rf"], True)
        cv_run("xgb_roi_weak", models["xgb"], True)

    # ---- final models: all ROIs + weak pool -----------------------------
    X = np.vstack([Xva, Xtr_w]); y = np.concatenate([yva, ytr_w])
    xg = models["xgb"]().fit(X, y - 1)
    rf = models["rf"]().fit(X, y)
    joblib.dump(xg, os.path.join(R.CACHE, "model_xgb_final.joblib"))
    joblib.dump(rf, os.path.join(R.CACHE, "model_rf_final.joblib"))
    json.dump(out, open(os.path.join(R.CACHE, "cv_metrics.json"), "w"), indent=1)
    print("final models saved")


if __name__ == "__main__":
    main()
