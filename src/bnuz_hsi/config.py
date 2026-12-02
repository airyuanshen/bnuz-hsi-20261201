"""Unified configuration, paths, class taxonomy, and runtime defaults for bnuz_hsi."""
import os
from dataclasses import dataclass
from typing import Dict, Tuple

# Project root: <root>/src/bnuz_hsi/config.py -> go up 3 levels
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.environ.get("BNUZ_HSI_DATA", os.path.join(ROOT, "data"))
HSI_DIR = os.path.join(DATA_DIR, "HSI")
DSM_PATH = os.path.join(DATA_DIR, "DSM", "ZhuHai_AW3D30.TIF")
KML_DIR = os.path.join(DATA_DIR, "KML Files")

WORK_DIR = os.path.join(ROOT, "work")
QA_DIR = os.path.join(WORK_DIR, "qa")
CACHE_DIR = os.path.join(WORK_DIR, "cache")
EXP_DIR = os.path.join(CACHE_DIR, "experiments")
MODEL_DIR = os.path.join(WORK_DIR, "models")
OUT_DIR = os.path.join(ROOT, "out")

os.environ.setdefault("HF_HOME", r"E:\huggingface_cache")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")

for _d in (QA_DIR, CACHE_DIR, EXP_DIR, MODEL_DIR, OUT_DIR):
    os.makedirs(_d, exist_ok=True)

STRIPS: Tuple[str, ...] = (
    "raw_1200_rd_rf_or",
    "raw_3088_rd_rf_or",
    "raw_5232_rd_rf_or",
    "raw_7216_rd_rf_or",
    "raw_8784_rd_rf_or",
    "raw_10096_rd_rf_or",
)

CLASS_NAMES: Dict[int, str] = {
    1: "water",
    2: "tree",
    3: "grass",
    4: "art_turf",
    5: "asphalt",
    6: "concrete",
    7: "building",
    8: "red_track",
    9: "sparse_veg",
    10: "shadow",
}

CLASS_NAMES_CN: Dict[int, str] = {
    1: "水体",
    2: "乔木/林地",
    3: "草坪与低矮植被",
    4: "人工草皮(运动场)",
    5: "沥青路面",
    6: "水泥铺装/广场",
    7: "建筑屋顶",
    8: "红色塑胶跑道",
    9: "稀疏/枯黄植被",
    10: "阴影",
}

CLASS_COLORS: Dict[int, Tuple[int, int, int]] = {
    1: (32, 92, 200),
    2: (22, 106, 42),
    3: (150, 215, 110),
    4: (0, 185, 185),
    5: (60, 60, 60),
    6: (188, 188, 188),
    7: (222, 64, 52),
    8: (245, 40, 150),
    9: (176, 140, 78),
    10: (20, 20, 20),
}

PATCH_LAYERS_12: Tuple[str, ...] = (
    "pc01", "pc02", "pc03", "pc04", "ndvi", "ndre",
    "bright", "redness", "r535_550", "l2_670", "canopy_shd25", "nir_std5",
)


@dataclass(frozen=True)
class GridSpec:
    res_m: float = 0.364
    lat0: float = 22.35325
    nodata_eps: float = 1e-3
    wl_min: float = 420.0
    wl_max: float = 965.0
