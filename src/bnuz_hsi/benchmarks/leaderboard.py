"""Experiment E10: Unified 56-ROI (10-class) & 39-ROI leaderboard + cross-family ensemble search."""
import itertools
import json
import os
import time
from typing import Dict
import numpy as np

from bnuz_hsi.config import EXP_DIR
from bnuz_hsi.engine.evaluator import blend_oof_proba, eval_from_proba


OOF_FILES = [
    "e5_loro_56rois_oof.npz",
    "e7_catboost_mssrn_oof.npz",
    "e8_superpixel_gat_oof.npz",
    "e9_dino_oof.npz",
]


def load_all_oof(exp_dir: str = EXP_DIR):
    yva = roiva = eval_mask = None
    oof: Dict[str, np.ndarray] = {}
    for fname in OOF_FILES:
        p = os.path.join(exp_dir, fname)
        if not os.path.exists(p):
            print(f"[leaderboard] skipping missing OOF file: {fname}", flush=True)
            continue
        d = np.load(p)
        if yva is None:
            yva, roiva, eval_mask = d["yva"], d["roiva"], d["eval_mask"]
        else:
            assert len(d["yva"]) == len(yva) and np.array_equal(d["roiva"], roiva), f"Mismatch in {fname}"
        for k in d.files:
            if k in ("yva", "roiva", "eval_mask"):
                continue
            oof[k] = d[k].astype(np.float32)
    return yva, roiva, eval_mask, oof


def run_leaderboard(exp_dir: str = EXP_DIR) -> dict:
    t0 = time.time()
    yva, roiva, eval_mask, oof = load_all_oof(exp_dir)
    m39 = roiva <= 39

    # Audit spatial isolation: identify ROIs with no same-class neighbour within 80 px (29.1 m)
    ds_meta_p = os.path.join(os.path.dirname(exp_dir), "ds_meta.json")
    m_far = eval_mask.copy()
    close_pairs = []
    if os.path.exists(ds_meta_p):
        rois = json.load(open(ds_meta_p))["rois"]
        close_ids = set()
        for i in range(len(rois)):
            for j in range(i + 1, len(rois)):
                if rois[i]["cls"] == rois[j]["cls"]:
                    dist = float(np.hypot(rois[i]["cy"] - rois[j]["cy"], rois[i]["cx"] - rois[j]["cx"]))
                    if dist < 80.0:
                        close_pairs.append((rois[i]["id"], rois[j]["id"], rois[i]["cls"], round(dist, 1)))
                        close_ids.add(rois[i]["id"])
                        close_ids.add(rois[j]["id"])
        m_far = eval_mask & (~np.isin(roiva, list(close_ids)))
        print(f"\n[Spatial Audit] Same-class ROI pairs < 80px (29.1m): {len(close_pairs)} -> {close_pairs}", flush=True)
        print(f"[Spatial Audit] Strictly isolated (>29m) ROIs: {len(set(roiva[m_far]))} ROIs, {int(m_far.sum())} px", flush=True)

    singles = {}
    print(f"\n================ SINGLE MODELS ({len(oof)} evaluated on 56-ROI 10-class LORO) ================", flush=True)
    for name, P in oof.items():
        r56 = eval_from_proba(yva, P, eval_mask)
        r39 = eval_from_proba(yva, P, m39)
        rfar = eval_from_proba(yva, P, m_far)
        singles[name] = dict(all56=r56, orig39=r39, far29m=rfar)

    ranked_single = sorted(singles.items(), key=lambda kv: (kv[1]["all56"]["OA"], kv[1]["all56"]["macro_f1"]), reverse=True)
    for rank, (name, m) in enumerate(ranked_single, 1):
        a56, a39, afar = m["all56"], m["orig39"], m["far29m"]
        print(f"  {rank:2d}. {name:24s} | [56] {a56['OA']*100:5.2f}% k={a56['kappa']:.3f} F1={a56['macro_f1']:.3f} "
              f"| [39] {a39['OA']*100:5.2f}% | [Far>29m] {afar['OA']*100:5.2f}% F1={afar['macro_f1']:.3f}", flush=True)

    # Curated + systematic cross-family ensemble candidates
    candidates = {}

    def add_cand(label, wmap):
        if all(k in oof for k in wmap):
            candidates[label] = wmap

    # Previous E5 reference champions
    add_cand("e5_rf_xgb_cnn2d", {"rf": 0.35, "xgb_nosp_gpu": 0.20, "cnn2d_gpu": 0.45})
    add_cand("e5_rf_cnn2d", {"rf": 0.45, "cnn2d_gpu": 0.55})

    # Pure-HSI next-gen ensembles (no external VFM required)
    add_cand("hsi_mssrn_gat_rf", {"ms_ssrn_gpu": 0.40, "sp_gat_gpu": 0.30, "rf": 0.30})
    add_cand("hsi_rf_cnn2d_gat", {"rf": 0.35, "cnn2d_gpu": 0.40, "sp_gat_gpu": 0.25})
    add_cand("hsi_rf_xgb_cnn2d_gat", {"rf": 0.30, "xgb_nosp_gpu": 0.15, "cnn2d_gpu": 0.35, "sp_gat_gpu": 0.20})
    add_cand("hsi_rf_cat_mssrn_gat", {"rf": 0.25, "catboost_nosp": 0.20, "ms_ssrn_gpu": 0.35, "sp_gat_gpu": 0.20})
    add_cand("hsi_rf_cnn2d_mssrn_gat", {"rf": 0.25, "cnn2d_gpu": 0.30, "ms_ssrn_gpu": 0.25, "sp_gat_gpu": 0.20})
    add_cand("hsi_cat_mssrn", {"catboost_nosp": 0.45, "ms_ssrn_gpu": 0.55})

    # Cross-modal HSI + DINOv2 / DINOv3 SAT-493M ensembles
    add_cand("vfm_mssrn_gat_dinov2rf", {"ms_ssrn_gpu": 0.34, "sp_gat_gpu": 0.33, "hsi_dinov2_rf": 0.33})
    add_cand("vfm_mssrn_gat_dinov3mlp_45_25_30", {"ms_ssrn_gpu": 0.45, "sp_gat_gpu": 0.25, "hsi_dinov3sat_mlp": 0.30})
    add_cand("vfm_mssrn_gat_dinov3rf", {"ms_ssrn_gpu": 0.40, "sp_gat_gpu": 0.30, "hsi_dinov3sat_rf": 0.30})
    add_cand("vfm_4way_mssrn_gat_v2rf_v3mlp", {"ms_ssrn_gpu": 0.35, "sp_gat_gpu": 0.20, "hsi_dinov2_rf": 0.25, "hsi_dinov3sat_mlp": 0.20})
    add_cand("vfm_4way_cnn2d_gat_v2rf_v3mlp", {"cnn2d_gpu": 0.35, "sp_gat_gpu": 0.20, "hsi_dinov2_rf": 0.25, "hsi_dinov3sat_mlp": 0.20})
    add_cand("dino3_rf_cnn2d_gat", {"hsi_dinov3sat_rf": 0.35, "cnn2d_gpu": 0.40, "sp_gat_gpu": 0.25})
    add_cand("dino3_mlp_mssrn_gat", {"hsi_dinov3sat_mlp": 0.35, "ms_ssrn_gpu": 0.40, "sp_gat_gpu": 0.25})
    add_cand("dino3_rf_xgb_cnn2d_gat", {"hsi_dinov3sat_rf": 0.30, "hsi_dinov3sat_xgb": 0.15, "cnn2d_gpu": 0.35, "sp_gat_gpu": 0.20})
    add_cand("dino3_all_star_5way", {
        "hsi_dinov3sat_rf": 0.22, "hsi_dinov3sat_mlp": 0.18, "catboost_nosp": 0.15,
        "cnn2d_gpu": 0.25, "sp_gat_gpu": 0.20,
    })

    # Fast grid search over top-8 diverse single models (excluding pre-blended ens_*)
    pure_singles = [k for k, _ in ranked_single if not k.startswith("ens_")]
    top_pool = pure_singles[:8]
    if "sp_gat_gpu" in oof and "sp_gat_gpu" not in top_pool:
        top_pool.append("sp_gat_gpu")
    best_auto = None
    for k_sz in (2, 3, 4):
        for comb in itertools.combinations(top_pool, k_sz):
            wmap = {m: round(1.0 / k_sz, 4) for m in comb}
            P = blend_oof_proba(oof, wmap)
            r56 = eval_from_proba(yva, P, eval_mask)
            r39 = eval_from_proba(yva, P, m39)
            score = r56["OA"] + 0.5 * r56["macro_f1"] + 0.25 * r39["OA"]
            if best_auto is None or score > best_auto[0]:
                best_auto = (score, comb, wmap, r56, r39)
    if best_auto is not None:
        _, comb, wmap, _, _ = best_auto
        candidates["auto_best_equal_" + "_".join(comb)] = wmap

    ens_results = {}
    print(f"\n================ ENSEMBLE BENCHMARKS ({len(candidates)} candidates) ================", flush=True)
    for name, wmap in candidates.items():
        P = blend_oof_proba(oof, wmap)
        r56 = eval_from_proba(yva, P, eval_mask)
        r39 = eval_from_proba(yva, P, m39)
        rfar = eval_from_proba(yva, P, m_far)
        ens_results[name] = dict(weights=wmap, all56=r56, orig39=r39, far29m=rfar)

    ranked_ens = sorted(
        ens_results.items(),
        key=lambda kv: (kv[1]["all56"]["OA"] + 0.35 * kv[1]["all56"]["macro_f1"], kv[1]["far29m"]["OA"]),
        reverse=True,
    )
    for rank, (name, m) in enumerate(ranked_ens[:16], 1):
        a56, a39, afar = m["all56"], m["orig39"], m["far29m"]
        print(f"  {rank:2d}. {name:38s} | [56] {a56['OA']*100:5.2f}% k={a56['kappa']:.3f} F1={a56['macro_f1']:.3f} "
              f"| [39] {a39['OA']*100:5.2f}% | [Far>29m] {afar['OA']*100:5.2f}% F1={afar['macro_f1']:.3f}", flush=True)

    best_name, best_m = ranked_ens[0]
    print(f"\n>>> TOP ENSEMBLE: {best_name} | weights={best_m['weights']}", flush=True)
    pa_ua = "  ".join(f"{c}:{v['PA']:.2f}/{v['UA']:.2f}" for c, v in best_m["all56"]["per_class"].items())
    print(f"    [56] PA/UA: {pa_ua}", flush=True)

    out_path = os.path.join(exp_dir, "e10_full_leaderboard.json")
    payload = dict(
        seconds=round(time.time() - t0, 2),
        n_single_models=len(singles),
        close_roi_pairs_lt80px=close_pairs,
        n_far29m_px=int(m_far.sum()),
        singles=singles,
        ensembles=ens_results,
        top_single=ranked_single[0][0],
        top_ensemble=best_name,
    )
    json.dump(payload, open(out_path, "w"), indent=1)
    print(f"Saved {out_path}", flush=True)
    return payload


if __name__ == "__main__":
    run_leaderboard()
