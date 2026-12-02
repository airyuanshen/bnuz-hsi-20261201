"""ENVI BSQ strip reader, cached mosaic accessor, and GIS raster/PNG writers."""
import json
import os
import re
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import tifffile

from bnuz_hsi.config import CACHE_DIR, CLASS_COLORS, CLASS_NAMES_CN, HSI_DIR, STRIPS

ENVI_DTYPE = {1: "u1", 2: "i2", 3: "i4", 4: "f4", 5: "f8", 12: "u2", 13: "u4"}


def parse_float_list(txt: str, key: str) -> List[float]:
    m = re.search(key + r"\s*=\s*\{(.*?)\}", txt, re.S)
    if not m:
        raise ValueError(f"Missing ENVI header key: {key}")
    return [float(x) for x in m.group(1).replace("\n", " ").split(",")
            if x.strip() and not x.strip().startswith(";")]


class EnviStrip:
    """Zero-copy memory-mapped accessor for one orthorectified ENVI BSQ strip."""

    def __init__(self, stem: str, hsi_dir: str = HSI_DIR):
        self.stem = stem
        self.hdr_path = os.path.join(hsi_dir, stem + ".hdr")
        self.data_path = os.path.join(hsi_dir, stem)
        txt = open(self.hdr_path, encoding="latin-1").read()
        self.txt = txt

        def g(key, default=None):
            m = re.search(r"^\s*" + re.escape(key) + r"\s*=\s*(.+)$", txt, re.M)
            return m.group(1).strip() if m else default

        self.samples = int(g("samples"))
        self.lines = int(g("lines"))
        self.bands = int(g("bands"))
        self.dtype = np.dtype(ENVI_DTYPE.get(int(g("data type", "4")), "f4"))
        assert g("interleave", "bsq").lower() == "bsq"
        self.wl = np.array(parse_float_list(txt, "wavelength"), dtype=np.float64)
        mi = g("map info", "")
        raw = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", mi)]
        self.ul_lon, self.ul_lat = raw[2], raw[3]
        self.dx, self.dy = raw[4], raw[5]
        self.mm = np.memmap(self.data_path, dtype=self.dtype, mode="r",
                            shape=(self.bands, self.lines, self.samples))

    @property
    def bbox(self) -> Tuple[float, float, float, float]:
        return (self.ul_lon, self.ul_lat - self.lines * self.dy,
                self.ul_lon + self.samples * self.dx, self.ul_lat)

    def band_index(self, wl: float) -> int:
        return int(np.argmin(np.abs(self.wl - wl)))

    def read_bands(self, wl_list: Sequence[float]) -> np.ndarray:
        idx = [self.band_index(w) for w in wl_list]
        return np.asarray(self.mm[idx], dtype=np.float32)


def load_all_strips(hsi_dir: str = HSI_DIR) -> Dict[str, EnviStrip]:
    return {s: EnviStrip(s, hsi_dir=hsi_dir) for s in STRIPS}


class MosaicStore:
    """Lazy accessor for cached mosaic cube, mask, feature stack, and superpixels."""

    def __init__(self, cache_dir: str = CACHE_DIR):
        self.cache_dir = cache_dir
        self._meta = None
        self._feat_meta = None

    @property
    def meta(self) -> dict:
        if self._meta is None:
            self._meta = json.load(open(os.path.join(self.cache_dir, "mosaic_meta.json")))
        return self._meta

    @property
    def H(self) -> int:
        return self.meta["H"]

    @property
    def W(self) -> int:
        return self.meta["W"]

    @property
    def B(self) -> int:
        return self.meta["B"]

    @property
    def wl(self) -> np.ndarray:
        return np.array(self.meta["wl"], dtype=np.float64)

    def bidx(self, wavelength: float) -> int:
        dd = np.abs(self.wl - wavelength)
        n = int(np.argmin(dd))
        assert dd[n] < 6.0, (wavelength, self.wl[n])
        return n

    def cube(self) -> np.memmap:
        return np.memmap(os.path.join(self.cache_dir, "mosaic.f16"),
                         dtype=np.float16, mode="r", shape=(self.B, self.H, self.W))

    def mask(self) -> np.ndarray:
        return np.load(os.path.join(self.cache_dir, "mosaic_mask.npy")) > 0

    def slic(self) -> np.ndarray:
        return np.load(os.path.join(self.cache_dir, "slic.npy"))

    def read_wavelengths(self, wls: Sequence[float]) -> np.ndarray:
        idx = [self.bidx(w) for w in wls]
        return np.asarray(self.cube()[idx], dtype=np.float32)

    def feature_stack(self) -> Tuple[List[str], np.memmap]:
        if self._feat_meta is None:
            self._feat_meta = json.load(open(os.path.join(self.cache_dir, "feats_meta.json")))
        names = self._feat_meta["names"]
        F = np.memmap(os.path.join(self.cache_dir, "feats.f32"), dtype=np.float32,
                      mode="r", shape=(len(names), self.H, self.W))
        return names, F

    def dino_cube(self, filename: str, n_ch: int) -> Optional[np.memmap]:
        p = os.path.join(self.cache_dir, filename)
        if not os.path.exists(p):
            return None
        return np.memmap(p, dtype=np.float16, mode="r", shape=(n_ch, self.H, self.W))


def write_envi_classmap(path: str, arr: np.ndarray, meta: dict):
    arr.astype(np.uint8).tofile(path)
    hdr = f"""ENVI
description = {{BNU Zhuhai UAV hyperspectral land-cover classification}}
samples = {arr.shape[1]}
lines = {arr.shape[0]}
bands = 1
header offset = 0
file type = ENVI Standard
data type = 1
interleave = bsq
byte order = 0
map info = {{Geographic Lat/Lon,1,1,{meta['lon0']:.10f},{meta['lat1']:.10f},{meta['dlon']:.12e},{meta['dlat']:.12e},WGS84,units=Degrees}}
coordinate system string = {{GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",SPHEROID["WGS_1984",6378137.0,298.257223563]],PRIMEM["Greenwich",0.0],UNIT["Degree",0.0174532925199433]]}}
"""
    open(path + ".hdr", "w").write(hdr)


def write_geotiff(path: str, arr: np.ndarray, meta: dict):
    geokeys = np.array([1, 1, 0, 3, 1024, 0, 1, 2, 1025, 0, 1, 1, 2048, 0, 1, 4326], dtype=np.uint16)
    tifffile.imwrite(
        path, arr.astype(np.uint8), compression="zlib",
        extratags=[
            (33550, "d", 3, (meta["dlon"], meta["dlat"], 0.0), False),
            (33922, "d", 6, (0.0, 0.0, 0.0, meta["lon0"], meta["lat1"], 0.0), False),
            (34735, "H", len(geokeys), tuple(geokeys), False),
        ],
    )


def downscale_mean(arr: np.ndarray, factor: int) -> np.ndarray:
    hh = (arr.shape[-2] // factor) * factor
    ww = (arr.shape[-1] // factor) * factor
    a = arr[..., :hh, :ww]
    return a.reshape(a.shape[:-2] + (hh // factor, factor, ww // factor, factor)).mean(axis=(-3, -1))


def save_classmap_png(path: str, lab: np.ndarray, mask: np.ndarray, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    rgb = np.ones((lab.shape[0], lab.shape[1], 3), dtype=np.float32)
    for c in range(1, 11):
        rgb[lab == c] = np.array(CLASS_COLORS[c], dtype=np.float32) / 255.0
    rgb[~mask] = 1.0
    ds = downscale_mean(np.transpose(rgb, (2, 0, 1)), 2).transpose(1, 2, 0)

    h, w = ds.shape[:2]
    fig, ax = plt.subplots(figsize=(12.5, 10.5 * h / w), dpi=115)
    ax.imshow(np.clip(ds, 0, 1), interpolation="nearest")
    ax.set_title(title, fontsize=11, pad=8)
    ax.axis("off")
    handles = [Patch(facecolor=np.array(CLASS_COLORS[c]) / 255.0, edgecolor="#444", label=CLASS_NAMES_CN[c])
               for c in range(1, 11)]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.075),
              ncol=5, frameon=True, fontsize=8.5, handlelength=1.2)
    fig.tight_layout(pad=0.35)
    fig.savefig(path, dpi=115, bbox_inches="tight")
    plt.close(fig)


def save_confidence_png(path: str, maxp: np.ndarray, mask: np.ndarray, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rel = np.clip((maxp - 0.5) / 0.5, 0.0, 1.0)
    ds = downscale_mean(rel, 3)
    m_ds = downscale_mean(mask.astype(np.float32), 3) > 0.5
    cmap = plt.get_cmap("inferno").copy()
    cmap.set_bad(color="white")
    fig, ax = plt.subplots(figsize=(9, 7.4), dpi=110)
    im = ax.imshow(np.ma.masked_where(~m_ds, ds), cmap=cmap, vmin=0, vmax=1)
    ax.set_title(title, fontsize=9.5)
    ax.axis("off")
    fig.colorbar(im, ax=ax, shrink=0.7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
