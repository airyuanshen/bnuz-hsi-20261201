"""verify_hsi.py — end-to-end readiness check for the HPC deployment.

Read-only: opens every raw strip through the project's own reader, checks the
mosaic cache, the model bundles and the code tree.  ~20 s, safe on the login node.
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.environ.get("HSI_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CODE = os.environ.get("HSI_CODE") or (
    os.path.join(ROOT, "code") if os.path.exists(os.path.join(ROOT, "code", "main.py")) else ROOT
)
DATA = os.environ.get("BNUZ_HSI_DATA", os.path.join(ROOT, "data"))
sys.path.insert(0, os.path.join(CODE, "src"))
os.environ.setdefault("BNUZ_HSI_DATA", DATA)

OK, BAD, WARN = "  [OK]", "  [!!]", "  [--]"


def section(t):
    print(f"\n=== {t} ===")


def check_imports():
    section("python / packages")
    import sys as s
    print(f"  python {s.version.split()[0]}  exe={s.executable}")
    for m in ("numpy", "scipy", "sklearn", "skimage", "pandas", "tifffile", "joblib",
              "torch", "xgboost", "timm", "transformers"):
        try:
            mod = __import__(m)
            v = getattr(mod, "__version__", "?")
            extra = ""
            if m == "torch":
                extra = f" cuda_build={mod.version.cuda} available={mod.cuda.is_available()}"
            print(f"{OK} {m:14s} {v}{extra}")
        except Exception as e:
            print(f"{BAD} {m:14s} MISSING ({type(e).__name__})")


def check_code():
    section("code tree")
    must = ["main.py", "src/bnuz_hsi/cli.py", "src/bnuz_hsi/config.py",
            "src/bnuz_hsi/data/mosaic.py", "src/bnuz_hsi/engine/trainer.py",
            "src/bnuz_hsi/models/networks.py", "requirements.txt"]
    for p in must:
        f = os.path.join(CODE, p)
        print(f"{OK if os.path.exists(f) else BAD} {p}")
    try:
        from bnuz_hsi import config
        print(f"{OK} import bnuz_hsi.config  DATA_DIR={config.DATA_DIR}")
        print(f"    WORK_DIR={config.WORK_DIR}")
        print(f"    OUT_DIR={config.OUT_DIR}")
    except Exception as e:
        print(f"{BAD} import bnuz_hsi failed: {type(e).__name__}: {e}")


def check_data():
    section("raw data (via the project's own ENVI reader)")
    from bnuz_hsi.config import STRIPS
    from bnuz_hsi.data.envi import EnviStrip
    import numpy as np
    total = 0
    hsi_dir = os.path.join(DATA, "HSI")
    for stem in STRIPS:
        p = os.path.join(hsi_dir, stem)
        h = p + ".hdr"
        if not (os.path.exists(p) and os.path.exists(h)):
            print(f"{BAD} {stem}: missing data or hdr")
            continue
        try:
            strip = EnviStrip(stem, hsi_dir=hsi_dir)
            exp = strip.samples * strip.lines * strip.bands * strip.dtype.itemsize
            got = os.path.getsize(p)
            sub = np.asarray(
                strip.mm[[0, strip.bands // 2, strip.bands - 1]][:, ::97, ::101],
                dtype=np.float32,
            )
            valid = float((np.abs(sub).sum(0) > 1e-3).mean())
            total += got
            flag = OK if (exp == got and np.isfinite(sub).all()) else BAD
            print(f"{flag} {stem:22s} {strip.lines}x{strip.samples}x{strip.bands} {got/1e9:.2f} GB "
                  f"size_match={exp == got} valid={valid*100:.1f}% finite={bool(np.isfinite(sub).all())}")
        except Exception as e:
            print(f"{BAD} {stem}: {type(e).__name__}: {e}")
    print(f"  total HSI bytes: {total/1e9:.2f} GB")
    dsm_p = os.path.join(DATA, "DSM", "ZhuHai_AW3D30.TIF")
    print(f"{OK if os.path.exists(dsm_p) else BAD} DSM/ZhuHai_AW3D30.TIF")
    kml_candidates = ("KML Files/BeiShiDa_fly.kml", "KML/BeiShiDa_fly.kml")
    kml_found = next((p for p in kml_candidates if os.path.exists(os.path.join(DATA, p))), None)
    print(f"{OK if kml_found else BAD} {kml_found or kml_candidates[0]}")


def check_caches():
    section("caches / bundles")
    from bnuz_hsi.config import CACHE_DIR, MODEL_DIR, OUT_DIR
    for name in ("mosaic.f16", "mosaic_meta.json", "mosaic_mask.npy", "feats.f32",
                 "feats_meta.json", "slic.npy", "ds.npz", "dino_v3_sat_pca40.f16",
                 "sp_rag.npz"):
        f = os.path.join(CACHE_DIR, name)
        if os.path.exists(f):
            print(f"{OK} {name:26s} {os.path.getsize(f)/1e9:.2f} GB")
        else:
            print(f"{WARN} {name:26s} (not built yet)")
    bundles = [d for d in os.listdir(MODEL_DIR)
               if os.path.exists(os.path.join(MODEL_DIR, d, "manifest.json"))] if os.path.isdir(MODEL_DIR) else []
    print(f"{OK if bundles else WARN} model bundles: {bundles}")
    st = os.path.join(OUT_DIR, "stats.json")
    print(f"{OK if os.path.exists(st) else WARN} out/stats.json {'present' if os.path.exists(st) else 'not produced yet'}")


def main():
    print(f"HSI deployment verification — ROOT={ROOT}")
    check_imports()
    check_code()
    check_data()
    check_caches()
    print("\n=== next commands ===")
    print("  bash $HSI_ROOT/scripts/run_pipeline.sh qa mosaic features dataset   # CPU stages")
    print("  bash $HSI_ROOT/scripts/submit.sh qa mosaic features dataset extract-dino train infer")
    print("  bash $HSI_ROOT/scripts/sam3_probe.sh                                # SAM3 capability probe")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
