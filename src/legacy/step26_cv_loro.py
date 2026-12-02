"""step26_cv_loro.py — leave-one-ROI-out (LORO) cross validation.

Robust to the very small number of ROIs per class: every training fold keeps at
least one ROI of every class that has >=2 ROIs, and XGBoost labels are re-encoded
per fold so gaps in the class list cannot break training.
"""
import json
import os
import time
import numpy as np
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb

import rslib as R
import mosaic_io as M
import step19_models as S19

NAMES = {1: "water", 2: "tree", 3: "grass", 4: "art_turf", 5: "asphalt",
         6: "concrete", 7: "building", 8: "red_track", 9: "sparse_veg", 10: "shadow"}


def main():
    d = np.load(os.path.join(R.CACHE, "ds.npz"))
    Xva, yva, roiva = d["Xva"], d["yva"], d["roiva"]
    meta = json.load(open(os.path.join(R.CACHE, "ds_meta.json")))
    rois = [(r["id"], r["cls"]) for r in meta["rois"]]
    from collections import Counter
    cnt = Counter(c for _, c in rois)
    ids = [i for i, c in rois if cnt[c] >= 2]
    print(f"{len(ids)} ROIs in LORO CV; classes with 1 ROI excluded: "
          f"{[NAMES[c] for c, n in cnt.items() if n < 2]}", flush=True)

    def run(tag, factory, svm=False):
        cm = np.zeros((10, 10), np.int64); t0 = time.time()
        for r in ids:
            m_tr = np.isin(roiva, [x for x in ids if x != r]); m_te = roiva == r
            X, y = Xva[m_tr], yva[m_tr]
            cls = np.unique(y); idx = {int(c): i for i, c in enumerate(cls)}
            yy = np.array([idx[int(c)] for c in y])
            mdl = factory()
            if svm:
                mu, sd = X.mean(0), X.std(0) + 1e-6
                mdl.fit((X - mu) / sd, yy); p = mdl.predict((Xva[m_te] - mu) / sd)
            else:
                mdl.fit(X, yy)
                p = R.xgb_predict(mdl, Xva[m_te]) if tag == "xgb" else mdl.predict(Xva[m_te])
            pred = np.array([cls[int(k)] for k in p])
            for t, q in zip(yva[m_te], pred):
                cm[int(t) - 1, int(q) - 1] += 1
        n = cm.sum(); po = np.trace(cm) / n
        pe = float((cm.sum(0) * cm.sum(1)).sum() / n ** 2)
        kappa = (po - pe) / (1 - pe)
        per = {}
        for i, c in enumerate(range(1, 11)):
            tp = cm[i, i]; pa = tp / max(1, cm[i].sum()); ua = tp / max(1, cm[i].sum() + cm[:, i].sum() - tp)
            per[NAMES[c]] = dict(PA=round(float(pa), 3), UA=round(float(ua), 3), n=int(cm[i].sum()))
        res = dict(OA=round(float(po), 4), kappa=round(float(kappa), 4), per_class=per,
                   cm=cm.tolist(), seconds=round(time.time() - t0, 1),
                   reference="leave-one-ROI-out CV (visual ROI survey)")
        print(f"{tag:12s} OA={po*100:5.2f}% kappa={kappa:.3f} ({res['seconds']:.0f}s)", flush=True)
        for k, v in per.items():
            print(f"   {k:12s} PA={v['PA']:.3f} UA={v['UA']:.3f} n={v['n']}")
        S19.plot_cm(res, os.path.join(R.QA, f"loro_{tag}.png"))
        return res

    out = {}
    print(f"xgb device: {R.xgb_device()}", flush=True)
    out["xgb_loro"] = run("xgb", lambda: xgb.XGBClassifier(**R.xgb_params(
        n_estimators=300, max_depth=7, learning_rate=0.1, subsample=0.85,
        colsample_bytree=0.85, random_state=0, verbosity=0)))
    out["svm_loro"] = run("svm", lambda: SVC(kernel="rbf", C=100, gamma="scale", cache_size=800), svm=True)
    out["rf_loro"] = run("rf", lambda: RandomForestClassifier(
        n_estimators=300, n_jobs=-1, min_samples_leaf=1, class_weight="balanced_subsample",
        random_state=0))
    json.dump(out, open(os.path.join(R.CACHE, "loro_metrics.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
