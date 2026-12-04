"""Unified CLI for the BNU Zhuhai UAV Hyperspectral Land-Cover Mapping project."""
import argparse
import json
import os

from bnuz_hsi.config import MODEL_DIR, OUT_DIR, ROOT
from bnuz_hsi.device import get_catboost_task, get_torch_device, get_xgb_device

PRESETS = {
    # #1 Overall Champion (E10): 56-ROI OA 97.43% / k 0.969 / F1 0.963 | Far>29m OA 96.70%
    "champion_v3": [
        {"name": "ms_ssrn_gpu", "kind": "ms_ssrn", "weight": 0.40, "epochs": 16},
        {"name": "sp_gat_gpu", "kind": "sp_gat", "weight": 0.30, "epochs": 160},
        {"name": "hsi_dinov3sat_rf", "kind": "rf", "weight": 0.30, "use_nosp": False,
         "n_estimators": 350, "dino_file": "dino_v3_sat_pca40.f16", "dino_ch": 40},
    ],
    # Best Pure-HSI Preset (zero external VFM): 56-ROI OA 95.47% / k 0.945 / F1 0.946
    "champion_hsi": [
        {"name": "ms_ssrn_gpu", "kind": "ms_ssrn", "weight": 0.40, "epochs": 16},
        {"name": "sp_gat_gpu", "kind": "sp_gat", "weight": 0.30, "epochs": 160},
        {"name": "rf_70d", "kind": "rf", "weight": 0.30, "use_nosp": False, "n_estimators": 350},
    ],
    # Ultra-fast VFM Preset (~40s full-scene infer): 56-ROI OA 95.68% / k 0.947 / F1 0.936
    "fast_v3": [
        {"name": "cnn2d_gpu", "kind": "cnn2d", "weight": 0.40, "epochs": 16},
        {"name": "sp_gat_gpu", "kind": "sp_gat", "weight": 0.25, "epochs": 160},
        {"name": "hsi_dinov3sat_rf", "kind": "rf", "weight": 0.35, "use_nosp": False,
         "n_estimators": 350, "dino_file": "dino_v3_sat_pca40.f16", "dino_ch": 40},
    ],
    # Equal-weight comparison preset from E13/E14.
    "champion_v4eq": [
        {"name": "ms_ssrn_gpu", "kind": "ms_ssrn", "weight": 1.0, "epochs": 16},
        {"name": "sp_gat_gpu", "kind": "sp_gat", "weight": 1.0, "epochs": 160},
        {"name": "hsi_dinov3sat_rf", "kind": "rf", "weight": 1.0, "use_nosp": False,
         "n_estimators": 350, "dino_file": "dino_v3_sat_pca40.f16", "dino_ch": 40},
    ],
    # E5 Reference Preset (apples-to-apples speed comparison vs legacy step24_final.py 228.1s)
    "e5_legacy": [
        {"name": "rf_70d", "kind": "rf", "weight": 0.35, "use_nosp": False, "n_estimators": 400},
        {"name": "xgb_nosp_gpu", "kind": "xgb", "weight": 0.20, "use_nosp": True, "n_estimators": 300},
        {"name": "cnn2d_gpu", "kind": "cnn2d", "weight": 0.45, "epochs": 16},
    ],
}


def cmd_info(_args):
    dev = get_torch_device()
    import torch
    gpu_name = torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU"
    print(f"Project root : {ROOT}")
    print(f"PyTorch      : {torch.__version__} | device={dev} ({gpu_name})")
    print(f"XGBoost      : device={get_xgb_device()}")
    print(f"CatBoost     : task_type={get_catboost_task()}")
    bundles = [d for d in os.listdir(MODEL_DIR) if os.path.exists(os.path.join(MODEL_DIR, d, "manifest.json"))]
    print(f"Model bundles: {bundles}")
    stats_p = os.path.join(OUT_DIR, "stats.json")
    if os.path.exists(stats_p):
        with open(stats_p, encoding="utf-8") as sf:
            st = json.load(sf)
        print(f"Latest output: total_ha={st.get('total_mapped_ha')}, "
              f"infer_s={st.get('total_infer_seconds')}, models={st.get('models')}")


def main():
    parser = argparse.ArgumentParser(prog="bnuz-hsi", description="BNU Zhuhai UAV HSI Land-Cover Mapping CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("info", help="Show environment, GPU devices, cached bundles, and latest output")
    sub.add_parser("qa", help="Run per-strip radiometric QA and bad-band detection")
    sub.add_parser("mosaic", help="Build 6-strip north-up 245-band reflectance mosaic")
    sub.add_parser("features", help="Build 70-dim spectral/texture/SLIC feature stack")
    sub.add_parser("dataset", help="Build verified 56-ROI (10-class) ground-truth dataset")

    p_dino = sub.add_parser("extract-dino", help="Extract dense tiled DINOv2 / DINOv3 SAT-493M PCA cubes")
    p_dino.add_argument("--backbone", choices=["dinov2", "dinov3_sat", "all"], default="dinov3_sat")
    p_dino.add_argument("--force", action="store_true")

    p_tr = sub.add_parser("train", help="Train and persist a production model bundle")
    p_tr.add_argument("--preset", choices=list(PRESETS.keys()), default="champion_v3")
    p_tr.add_argument("--bundle", default="champion_v3")

    p_inf = sub.add_parser("infer", help="Run optimised full-scene inference from a saved bundle")
    p_inf.add_argument("--bundle", default="champion_v3")
    p_inf.add_argument("--tta", action="store_true",
                       help="8-way dihedral test-time augmentation on the CNN arm "
                            "(+0.2pt single-arm, no significant gain inside the ensemble; slower)")
    p_inf.add_argument("--out-dir", default=OUT_DIR)

    p_canopy = sub.add_parser("refine-canopy", help="Refine tree and grass labels with aligned canopy heights on CPU")
    p_canopy.add_argument("--v3-map", required=True, help="Input v3 land-cover GeoTIFF")
    p_canopy.add_argument("--canopy-grid", required=True, help="Aligned height or tagged canopy-support GeoTIFF")
    p_canopy.add_argument("--output", required=True, help="Output land-cover GeoTIFF")
    p_canopy.add_argument("--radius", type=int, default=3, help="Support radius in land-cover pixels (default: 3)")

    p_v5 = sub.add_parser("refine-v5", help="Apply the v5 canopy and red-edge rules on CPU")
    p_v5.add_argument("--v3-map", required=True, help="Input v3 land-cover GeoTIFF")
    p_v5.add_argument("--canopy-grid", required=True, help="Aligned height or canopy-support GeoTIFF")
    p_v5.add_argument("--roof-support", required=True, help="Aligned v5 VNIR roof-evidence GeoTIFF")
    p_v5.add_argument("--output", required=True, help="Output land-cover GeoTIFF")
    p_v5.add_argument("--strict-canopy", action="store_true", help="Keep v4's unanimous canopy support rule")

    sub.add_parser("benchmark", help="Run unified E10 LORO leaderboard and ensemble search")

    args = parser.parse_args()
    if args.cmd == "info":
        cmd_info(args)
    elif args.cmd == "qa":
        from bnuz_hsi.data.qa import run_radiometric_qa
        run_radiometric_qa()
    elif args.cmd == "mosaic":
        from bnuz_hsi.data.mosaic import build_mosaic
        build_mosaic()
    elif args.cmd == "features":
        from bnuz_hsi.data.features import build_features
        build_features()
    elif args.cmd == "dataset":
        from bnuz_hsi.data.dataset import build_roi_dataset
        build_roi_dataset()
    elif args.cmd == "extract-dino":
        from bnuz_hsi.data.dino import extract_vfm_cube
        keys = ["dinov2", "dinov3_sat"] if args.backbone == "all" else [args.backbone]
        for k in keys:
            extract_vfm_cube(k, force_rebuild=args.force)
    elif args.cmd == "train":
        from bnuz_hsi.engine.trainer import train_production_bundle
        train_production_bundle(PRESETS[args.preset], bundle_name=args.bundle)
    elif args.cmd == "infer":
        from bnuz_hsi.engine.predictor import run_production_inference
        run_production_inference(bundle_name=args.bundle, out_dir=args.out_dir,
                                 tta=bool(getattr(args, "tta", False)))
    elif args.cmd == "refine-canopy":
        from bnuz_hsi.data.canopy import refine_map

        print(json.dumps(refine_map(args.v3_map, args.canopy_grid, args.output, radius=args.radius), indent=2))
    elif args.cmd == "refine-v5":
        from bnuz_hsi.data.canopy import V5_TREE_SUPPORT, refine_map

        report = refine_map(args.v3_map, args.canopy_grid, args.output, roof_support=args.roof_support,
                            tree_support=1.0 if args.strict_canopy else V5_TREE_SUPPORT)
        print(json.dumps(report, indent=2))
    elif args.cmd == "benchmark":
        from bnuz_hsi.benchmarks.leaderboard import run_leaderboard
        run_leaderboard()


if __name__ == "__main__":
    main()
