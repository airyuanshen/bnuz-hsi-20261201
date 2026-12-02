"""step28_semisup_loro.py — Experiment E4: leakage-free semi-supervised & weak-label
fusion ablation under strict 39-ROI Leave-One-ROI-Out (LORO) CV.

Compares 4 strategies on the exact same 39-ROI LORO protocol (with 62-dim non-SP features
for XGBoost GPU and 70-dim features for calibrated RBF SVM):
  A. roi_only       : Supervised ROI pixels only (no weak labels)
  B. weak_naive     : Naive addition of high-volume weak-label pool (control)
  C. weak_v2_sel    : Selective high-confidence v2 fixed-rule pool (conf >= 170, weight 0.25)
  D. consensus_st   : Leakage-free dual-model (SVM + XGB) high-confidence consensus self-training
                      (strictly excluding the held-out test ROI + 30 px spatial buffer per fold!)
"""
import json
import os
import time
from collections import Counter
import numpy as np
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.utils.class_weight import compute_sample_weight
import xgboost as xgb

import rslib as R
import mosaic_io as M
import step27_loro_gpu_suite as S27

NAMES = S27.NAMES


def make_xgb(n_cls):
    return xgb.XGBClassifier(**R.xgb_params(
        n_estimators=250, max_depth=5, learning_rate=0.08, max_bin=128,
        subsample=0.80, colsample_bytree=0.35, colsample_bylevel=0.65,
        min_child_weight=5, reg_lambda=5.0, reg_alpha=0.5,
        objective="multi:softprob", num_class=n_cls, random_state=0, verbosity=0))


def make_svm():
    base = SVC(kernel="rbf", C=100.0, gamma="scale", class_weight="balanced",
               max_iter=3000, cache_size=800, random_state=0)
    return CalibratedClassifierCV(base, cv=3, ensemble=False)


def main():
    t_all = time.time()
    d = np.load(os.path.join(R.CACHE, "ds.npz"))
    Xva, yva, roiva = d["Xva"], d["yva"], d["roiva"]
    Xtr_w, ytr_w = d["Xtr"], d["ytr"]
    meta = json.load(open(os.path.join(R.CACHE, "ds_meta.json")))
    feat_names = meta["feat_names"]
    nosp_idx = [i for i, n in enumerate(feat_names) if not n.startswith("sp_")]

    rois = meta["rois"]
    cnt = Counter(r["cls"] for r in rois)
    ids = [r["id"] for r in rois if cnt[r["cls"]] >= 2]
    roi_by_id = {r["id"]: r for r in rois}
    eval_mask = np.isin(roiva, ids)

    F = np.memmap(os.path.join(R.CACHE, "feats.f32"), dtype=np.float32, mode="r",
                  shape=(len(feat_names), M.H, M.W))
    mask = M.mask() > 0
    roi_id_map = np.load(os.path.join(R.CACHE, "roi_id.npy"))
    rr_u, cc_u = np.nonzero(mask & (roi_id_map == 0))
    rng = np.random.default_rng(7)
    # 15k spatially uniform unlabelled candidates: fast SVM inference + ample high-conf picks
    sel_u = rng.choice(len(rr_u), min(15000, len(rr_u)), replace=False)
    rr_u, cc_u = rr_u[sel_u], cc_u[sel_u]
    Xu_all = np.stack([np.asarray(F[j, rr_u, cc_u]) for j in range(len(feat_names))], axis=1).astype(np.float32)
    print(f"E4 Semi-Supervised LORO: {len(ids)} ROIs, unlabelled pool={Xu_all.shape}", flush=True)

    # Selective high-confidence v2 weak pool (conf >= 170)
    pl_v2 = np.load(os.path.join(R.CACHE, "plabel.npy"))
    cf_v2 = np.load(os.path.join(R.CACHE, "plabel_conf.npy"))
    OLD2NEW = {1: 1, 2: 2, 3: 3, 4: 3, 5: 4, 6: 5, 7: 6, 8: 7, 9: 8, 10: 9, 11: 10}
    pl_new = np.zeros_like(pl_v2)
    for o, n in OLD2NEW.items():
        pl_new[pl_v2 == o] = n
    w_rr, w_cc, w_y = [], [], []
    for c in range(1, 9):
        mm = (pl_new == c) & (cf_v2 >= 170) & (roi_id_map == 0) & mask
        ir, ic = np.nonzero(mm)
        if len(ir) == 0:
            continue
        take = min(1000, len(ir))
        s = rng.choice(len(ir), take, replace=False)
        w_rr.append(ir[s]); w_cc.append(ic[s]); w_y.append(np.full(take, c, np.int8))
    w_rr = np.concatenate(w_rr); w_cc = np.concatenate(w_cc); w_y = np.concatenate(w_y)
    Xw_v2 = np.stack([np.asarray(F[j, w_rr, w_cc]) for j in range(len(feat_names))], axis=1).astype(np.float32)
    print(f"Selective v2 weak pool (conf>=170): {Xw_v2.shape}, counts={dict(Counter(w_y.tolist()))}", flush=True)

    results = {}

    def run_strategy(name, mode):
        t0 = time.time()
        P_xgb = np.zeros((len(yva), 10), dtype=np.float32)
        P_svm = np.zeros((len(yva), 10), dtype=np.float32)
        added_counts = Counter()

        for fi, r in enumerate(ids):
            m_tr = np.isin(roiva, [x for x in ids if x != r])
            m_te = roiva == r
            X_roi, y_roi = Xva[m_tr], yva[m_tr]
            cls = np.unique(y_roi)
            idx_map = {int(c): i for i, c in enumerate(cls)}
            yy_roi = np.array([idx_map[int(c)] for c in y_roi], dtype=np.int64)
            sw_roi = np.power(compute_sample_weight("balanced", yy_roi), 0.5)

            ro = roi_by_id[r]
            cy, cx, hh = ro["cy"], ro["cx"], ro["half"] + 30

            X_aug, y_aug, sw_aug = X_roi, yy_roi, sw_roi

            if mode == "weak_naive":
                valid_w = np.isin(ytr_w, cls)
                iw = np.where(valid_w)[0]
                sel = np.random.default_rng(fi).choice(iw, min(16000, len(iw)), replace=False)
                yw_m = np.array([idx_map[int(c)] for c in ytr_w[sel]], dtype=np.int64)
                X_aug = np.vstack([X_roi, Xtr_w[sel]])
                y_aug = np.concatenate([yy_roi, yw_m])
                sw_aug = np.concatenate([sw_roi, np.ones(len(sel), dtype=np.float64)])
            elif mode == "weak_v2_sel":
                far = (np.abs(w_rr - cy) > hh) | (np.abs(w_cc - cx) > hh)
                ok = far & np.isin(w_y, cls)
                yw_m = np.array([idx_map[int(c)] for c in w_y[ok]], dtype=np.int64)
                X_aug = np.vstack([X_roi, Xw_v2[ok]])
                y_aug = np.concatenate([yy_roi, yw_m])
                sw_aug = np.concatenate([sw_roi, np.full(ok.sum(), 0.25, dtype=np.float64)])
            elif mode == "consensus_st":
                t_xgb = make_xgb(len(cls))
                t_xgb.fit(X_roi[:, nosp_idx], yy_roi, sample_weight=sw_roi)
                sub_s = S27.balanced_cap_indices(yy_roi, cap_per_cls=700, seed=fi)
                mu0, sd0 = X_roi[sub_s].mean(0), X_roi[sub_s].std(0) + 1e-6
                t_svm = make_svm()
                t_svm.fit((X_roi[sub_s] - mu0) / sd0, yy_roi[sub_s])

                far = (np.abs(rr_u - cy) > hh) | (np.abs(cc_u - cx) > hh)
                Xu_f = Xu_all[far]
                px = R.xgb_predict_proba(t_xgb, Xu_f[:, nosp_idx])
                ps = t_svm.predict_proba((Xu_f - mu0) / sd0)
                pm = 0.5 * (px + ps)
                agree = (px.argmax(1) == ps.argmax(1)) & (pm.max(1) >= 0.92)
                p_cls = pm.argmax(1)
                pick_idx, pick_y = [], []
                for ci in range(len(cls)):
                    cand = np.where(agree & (p_cls == ci))[0]
                    if len(cand) == 0:
                        continue
                    k_take = min(600, len(cand))
                    top_k = cand[np.argsort(pm[cand, ci])[::-1][:k_take]]
                    pick_idx.append(top_k)
                    pick_y.append(np.full(len(top_k), ci, dtype=np.int64))
                    added_counts[NAMES[int(cls[ci])]] += len(top_k)
                if pick_idx:
                    pi = np.concatenate(pick_idx)
                    py = np.concatenate(pick_y)
                    X_aug = np.vstack([X_roi, Xu_f[pi]])
                    y_aug = np.concatenate([yy_roi, py])
                    sw_aug = np.concatenate([sw_roi, np.full(len(pi), 0.35, dtype=np.float64)])

            m_xgb = make_xgb(len(cls))
            m_xgb.fit(X_aug[:, nosp_idx], y_aug, sample_weight=sw_aug)
            pr_x = R.xgb_predict_proba(m_xgb, Xva[m_te][:, nosp_idx])

            sub = S27.balanced_cap_indices(y_aug, cap_per_cls=800, seed=fi)
            Xs, ys = X_aug[sub], y_aug[sub]
            mu, sd = Xs.mean(0), Xs.std(0) + 1e-6
            m_svm = make_svm()
            m_svm.fit((Xs - mu) / sd, ys)
            pr_s = m_svm.predict_proba((Xva[m_te] - mu) / sd)

            for dst, pr in ((P_xgb, pr_x), (P_svm, pr_s)):
                full = np.zeros((m_te.sum(), 10), dtype=np.float32)
                for j, c in enumerate(cls):
                    full[:, int(c) - 1] = pr[:, j]
                dst[m_te] = full

            if (fi + 1) % 13 == 0:
                print(f"  [{name}] fold {fi+1}/{len(ids)} ({time.time()-t0:.0f}s)", flush=True)

        secs = round(time.time() - t0, 1)
        P_ens = 0.55 * P_svm + 0.45 * P_xgb
        r_xgb = S27.eval_from_proba(yva, P_xgb, eval_mask)
        r_svm = S27.eval_from_proba(yva, P_svm, eval_mask)
        r_ens = S27.eval_from_proba(yva, P_ens, eval_mask)
        print(f"\n=== Strategy: {name} ({secs}s) ===", flush=True)
        S27.print_result(f"{name}/xgb", r_xgb)
        S27.print_result(f"{name}/svm", r_svm)
        S27.print_result(f"{name}/ens", r_ens)
        if added_counts:
            avg_add = {k: round(v / len(ids), 1) for k, v in added_counts.items()}
            print(f"   avg pseudo-pixels added/fold: {avg_add}", flush=True)
        results[name] = dict(seconds=secs, xgb=r_xgb, svm=r_svm, ens=r_ens,
                             avg_added={k: round(v / len(ids), 1) for k, v in added_counts.items()})

    run_strategy("A_roi_only", "roi_only")
    run_strategy("B_weak_naive", "weak_naive")
    run_strategy("C_weak_v2_sel", "weak_v2_sel")
    run_strategy("D_consensus_st", "consensus_st")

    out_path = os.path.join(R.CACHE, "experiments", "e4_semisup.json")
    json.dump(dict(total_seconds=round(time.time() - t_all, 1), results=results),
              open(out_path, "w"), indent=1)
    print(f"\nSaved {out_path} (total {time.time()-t_all:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
