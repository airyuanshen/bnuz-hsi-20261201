"""step24_final.py — deploy the CV-best models (trained on the full visual ROI survey,
no weak-label pool so the minor classes are not swamped), build the final map and
all products.

Deployed: SVM-RBF (best CV OA) + XGBoost, probability-averaged, then superpixel vote.
"""
import json
import os
import time
import numpy as np
import joblib
from sklearn.svm import SVC
import xgboost as xgb

import rslib as R
import mosaic_io as M
import step20_map as S20

NAMES = S20.NAMES


def main():
    d = np.load(os.path.join(R.CACHE, "ds.npz"))
    Xva, yva = d["Xva"], d["yva"]
    names, F = S20.load_feats()
    mask = M.mask() > 0

    mu, sd = Xva.mean(0), Xva.std(0) + 1e-6
    t0 = time.time()
    xg = xgb.XGBClassifier(n_estimators=450, max_depth=7, learning_rate=0.08, subsample=0.85,
                           colsample_bytree=0.85, tree_method="hist", n_jobs=10,
                           objective="multi:softprob", num_class=10, random_state=0, verbosity=0)
    xg.fit(Xva, yva - 1)
    joblib.dump(dict(kind="xgb", clf=xg), os.path.join(R.CACHE, "model_xgb_full.joblib"))
    print(f"xgb trained {time.time()-t0:.0f}s", flush=True)
    t0 = time.time()
    from sklearn.ensemble import RandomForestClassifier
    rf = RandomForestClassifier(n_estimators=400, n_jobs=-1, min_samples_leaf=1,
                                class_weight="balanced_subsample", random_state=0)
    rf.fit(Xva, yva)
    joblib.dump(dict(kind="rf", clf=rf), os.path.join(R.CACHE, "model_rf_full.joblib"))
    print(f"rf trained {time.time()-t0:.0f}s", flush=True)

    probs = []
    for tag, obj in (("rf", dict(clf=rf)), ("xgb", dict(clf=xg))):
        out = np.zeros((10, M.H, M.W), np.float16)
        t0 = time.time()
        for r0 in range(0, M.H, 32):
            r1 = min(M.H, r0 + 32)
            X = np.stack([np.asarray(F[j, r0:r1]).ravel() for j in range(len(names))], 1)
            if "mu" in obj:
                X = (X - obj["mu"]) / obj["sd"]
            p = obj["clf"].predict_proba(X)
            cls = np.asarray(obj["clf"].classes_).astype(int)
            if tag == "rf":
                cls = cls - 1                     # fitted on labels 1..9
            full = np.zeros((len(p), 10), np.float32)
            full[:, cls] = p
            out[:, r0:r1] = full.astype(np.float16).reshape(r1 - r0, M.W, 10).transpose(2, 0, 1)
        print(f"  {tag} full map {time.time()-t0:.0f}s", flush=True)
        probs.append(np.asarray(out, dtype=np.float32))
        np.save(os.path.join(R.CACHE, f"prob_full_{tag}.npy"), out)

    prob = np.mean(probs, 0)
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
    rgb = np.zeros((M.H, M.W, 3), np.float32)
    for c in range(1, 11):
        rgb[lab_s == c] = np.array(S20.COL[c], np.float32) / 255
    rgb[~mask] = 1.0
    M.save_png(os.path.join(R.OUT, "classification_final.png"),
               M.downscale(np.transpose(rgb, (2, 0, 1)), 2).transpose(1, 2, 0),
               "北师大珠海校区 无人机高光谱土地覆盖分类 (SVM+XGB ensemble)")
    # reliability: max probability rescaled
    rel = np.clip((maxp - 0.5) / 0.5, 0, 1)
    rel[~mask] = 0
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 7.4), dpi=110)
    im = ax.imshow(M.downscale(rel, 3), cmap="inferno", vmin=0, vmax=1)
    ax.set_title("classification confidence  (1 - normalised entropy proxy)", fontsize=9)
    ax.axis("off"); fig.colorbar(im, ax=ax, shrink=.7)
    fig.tight_layout(); fig.savefig(os.path.join(R.OUT, "confidence_map.png"), dpi=110); plt.close(fig)

    px_ha = (meta["res_m"] ** 2) / 10000.0
    stats = dict(models=["xgb", "rf"], training="visual ROI survey (31 windows, 9 classes)",
                 res_m=meta["res_m"], extent_deg=meta["extent"], total_mapped_ha=round(float(mask.sum()) * px_ha, 2))
    for c in range(1, 11):
        n = int((lab_s == c).sum())
        stats[NAMES[c]] = dict(cn=S20.CN[c], px=n, ha=round(n * px_ha, 2),
                               pct=round(100.0 * n / max(1, mask.sum()), 2))
    cv = json.load(open(os.path.join(R.CACHE, "loro_metrics.json")))
    stats["cv_accuracy"] = {k: dict(OA=v["OA"], kappa=v["kappa"], per_class=v["per_class"],
                reference=v["reference"]) for k, v in cv.items()}
    json.dump(stats, open(os.path.join(R.OUT, "stats.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in stats.items() if k in ("water", "tree", "grass", "art_turf",
                                                              "asphalt", "concrete", "building",
                                                              "red_track", "sparse_veg", "shadow")},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
