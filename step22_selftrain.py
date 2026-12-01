"""step22_selftrain.py — confidence-based self-training (semi-supervised refinement).

Uses the baseline ensemble probabilities to harvest high-confidence pixels outside
the reference ROIs, adds them to the training pool (class-balanced), retrains
XGBoost and Random Forest, and reports the change in ROI accuracy.
Saves model_xgb_st.joblib / model_rf_st.joblib for step20_map.py.
"""
import json
import os
import time
import numpy as np
import joblib

import rslib as R
import mosaic_io as M
import step19_models as S19
import step20_map as S20

CACHE = R.CACHE


def main():
    d = np.load(os.path.join(CACHE, "ds.npz"))
    Xtr, ytr, Xva, yva = d["Xtr"], d["ytr"], d["Xva"], d["yva"]
    rva, cva = d["rva"], d["cva"]
    names, F = S20.load_feats()
    mask = M.mask()
    roi_id = np.load(os.path.join(CACHE, "roi_id.npy"))

    # ---- probability map of the baseline ensemble ------------------------
    probs = []
    for m in ("rf", "xgb"):
        p = os.path.join(CACHE, f"prob_{m}.npy")
        probs.append(np.asarray(np.load(p), dtype=np.float32))
    prob = np.mean(probs, 0)
    lab = prob.argmax(0) + 1
    maxp = prob.max(0)
    print("baseline prob loaded", prob.shape, flush=True)

    # ---- harvest high-confidence pixels ---------------------------------
    thr, per = 0.90, 8000
    rng = np.random.default_rng(11)
    add_r, add_c, add_y = [], [], []
    for c in range(1, 11):
        m = (lab == c) & (maxp > thr) & (mask > 0) & (roi_id == 0)
        rr, cc = np.nonzero(m)
        if len(rr) == 0:
            print("  class", c, "no confident pixels")
            continue
        n = min(per, len(rr))
        s = rng.choice(len(rr), n, replace=False)
        add_r.append(rr[s]); add_c.append(cc[s]); add_y.append(np.full(n, c, np.int8))
        print(f"  class {c}: harvested {n} of {len(rr)}", flush=True)
    add_r = np.concatenate(add_r); add_c = np.concatenate(add_c); add_y = np.concatenate(add_y)
    Xadd = np.stack([np.asarray(F[j, add_r, add_c]) for j in range(len(names))], 1).astype(np.float32)

    X2 = np.vstack([Xtr, Xadd]); y2 = np.concatenate([ytr, add_y])
    print("augmented training set", X2.shape, flush=True)

    res = json.load(open(os.path.join(CACHE, "metrics.json")))
    import xgboost as xgb
    from sklearn.ensemble import RandomForestClassifier
    t0 = time.time()
    xg = xgb.XGBClassifier(n_estimators=400, max_depth=8, learning_rate=0.1, subsample=0.8,
                           colsample_bytree=0.8, tree_method="hist", n_jobs=10,
                           objective="multi:softprob", num_class=10, random_state=0, verbosity=0)
    xg.fit(X2, y2 - 1)
    m = S19.metrics(yva, xg.predict(Xva) + 1)
    m["seconds"] = round(time.time() - t0, 1)
    m["reference"] = "ROI (visual survey); self-trained on 90%-confidence pseudo pixels"
    res["xgb_selftrain"] = m
    joblib.dump(xg, os.path.join(CACHE, "model_xgb_st.joblib"))
    S19.plot_cm(m, os.path.join(R.QA, "confusion_xgb_selftrain.png"))
    print(f"xgb_selftrain OA={m['OA']*100:.2f}% kappa={m['kappa']:.3f} ({m['seconds']:.0f}s)", flush=True)

    t0 = time.time()
    rf = RandomForestClassifier(n_estimators=400, n_jobs=-1, min_samples_leaf=2,
                                class_weight="balanced_subsample", random_state=0)
    rf.fit(X2, y2)
    m2 = S19.metrics(yva, rf.predict(Xva))
    m2["seconds"] = round(time.time() - t0, 1)
    m2["reference"] = "ROI (visual survey); self-trained"
    res["rf_selftrain"] = m2
    joblib.dump(rf, os.path.join(CACHE, "model_rf_st.joblib"))
    S19.plot_cm(m2, os.path.join(R.QA, "confusion_rf_selftrain.png"))
    print(f"rf_selftrain  OA={m2['OA']*100:.2f}% kappa={m2['kappa']:.3f} ({m2['seconds']:.0f}s)", flush=True)

    # ---- final ensemble of the two self-trained models -------------------
    prf = rf.predict_proba(Xva); pxg = xg.predict_proba(Xva)
    m3 = S19.metrics(yva, (prf + pxg).argmax(1) + 1)
    m3["reference"] = "ROI (visual survey); self-trained RF+XGB ensemble"
    res["ens_selftrain"] = m3
    S19.plot_cm(m3, os.path.join(R.QA, "confusion_ens_selftrain.png"))
    print(f"ens_selftrain OA={m3['OA']*100:.2f}% kappa={m3['kappa']:.3f}", flush=True)

    json.dump(res, open(os.path.join(CACHE, "metrics.json"), "w"), indent=1)
    json.dump(dict(n_added=int(len(add_y)), thr=thr),
              open(os.path.join(CACHE, "selftrain.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
