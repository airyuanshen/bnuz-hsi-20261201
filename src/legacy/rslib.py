"""rslib.py — minimal, dependency-light utilities for the Nano-Hyperspec UAV HSI dataset.

Only numpy / scikit-image / matplotlib are required. ENVI BSQ cubes are accessed
through np.memmap so the 11 GB of imagery never has to fit in RAM.
"""
import os
import re
import json
import logging
import warnings
import numpy as np

# Silence known harmless third-party log/deprecation noise without hiding RuntimeWarnings
logging.getLogger("tifffile").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", message="The least populated class in y has only .* members")
warnings.filterwarnings("ignore", message=".*`probability` parameter was deprecated.*")
warnings.filterwarnings("ignore", message="Solver terminated early.*")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("BNUZ_HSI_DATA", os.path.join(ROOT, "data"))
HSI = os.path.join(DATA, "HSI")
DSM = os.path.join(DATA, "DSM", "ZhuHai_AW3D30.TIF")
KML = os.path.join(DATA, "KML Files")
WORK = os.path.join(ROOT, "work")
QA = os.path.join(WORK, "qa")
CACHE = os.path.join(WORK, "cache")
OUT = os.path.join(ROOT, "out")
for _d in (QA, CACHE, OUT):
    os.makedirs(_d, exist_ok=True)

DTYPE = {1: "u1", 2: "i2", 3: "i4", 4: "f4", 5: "f8", 12: "u2", 13: "u4"}


class Cube:
    """Lazy accessor for one orthorectified ENVI strip."""

    def __init__(self, stem):
        self.stem = stem
        self.hdr_path = os.path.join(HSI, stem + ".hdr")
        self.data_path = os.path.join(HSI, stem)
        txt = open(self.hdr_path, encoding="latin-1").read()
        self.txt = txt

        def g(key, default=None):
            m = re.search(r"^\s*" + re.escape(key) + r"\s*=\s*(.+)$", txt, re.M)
            return m.group(1).strip() if m else default

        self.samples = int(g("samples"))
        self.lines = int(g("lines"))
        self.bands = int(g("bands"))
        dt = int(g("data type", "4"))
        self.dtype = np.dtype(DTYPE.get(dt, "f4"))
        il = g("interleave", "bsq").lower()
        assert il == "bsq", il
        self.wl = np.array(parse_float_list(txt, "wavelength"), dtype=np.float64)
        try:
            self.fwhm = np.array(parse_float_list(txt, "fwhm"), dtype=np.float64)
        except Exception:
            self.fwhm = None
        mi = g("map info", "")
        raw = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", mi)]
        # raw = [samples, lines, x-ul, y-ul, dx, dy, ...]
        self.mapinfo = dict(tl_x=mi)
        self.ul_lon, self.ul_lat = raw[2], raw[3]
        self.dx, self.dy = raw[4], raw[5]   # degrees per pixel
        self.crs = "EPSG:4326"
        self.mm = np.memmap(self.data_path, dtype=self.dtype, mode="r", shape=(self.bands, self.lines, self.samples))

    # ---------- geometry ----------
    @property
    def bbox(self):
        """(lon_min, lat_min, lon_max, lat_max) assuming north-up pixel-is-area."""
        return (self.ul_lon, self.ul_lat - self.lines * self.dy,
                self.ul_lon + self.samples * self.dx, self.ul_lat)

    def lonlat_of(self, col, row):
        return self.ul_lon + (col + 0.5) * self.dx, self.ul_lat - (row + 0.5) * self.dy

    def colrow_of(self, lon, lat):
        return (lon - self.ul_lon) / self.dx - 0.5, (self.ul_lat - lat) / self.dy - 0.5

    def __repr__(self):
        return (f"<Cube {self.stem} {self.lines}x{self.samples}x{self.bands} "
                f"wl {self.wl[0]:.0f}-{self.wl[-1]:.0f}nm bbox {tuple(round(v,5) for v in self.bbox)}>")

    # ---------- spectral helpers ----------
    def band_index(self, wl):
        return int(np.argmin(np.abs(self.wl - wl)))

    def read_bands(self, wl_list, rows=None):
        """Read a few bands by wavelength; rows slice optional -> (b, nrows, samples) float32."""
        idx = [self.band_index(w) for w in wl_list]
        if rows is None:
            return np.asarray(self.mm[idx], dtype=np.float32)
        r0, r1 = rows
        return np.asarray(self.mm[idx, r0:r1], dtype=np.float32)

    def read_rows(self, r0, r1, bands=None):
        """All bands for a row range -> (rows, samples, bands) float32."""
        if bands is None:
            sub = self.mm[:, r0:r1, :]
        else:
            sub = self.mm[bands, r0:r1, :]
        return np.ascontiguousarray(np.transpose(sub, (1, 2, 0)), dtype=np.float32)


def parse_float_list(txt, key):
    m = re.search(key + r"\s*=\s*\{(.*?)\}", txt, re.S)
    if not m:
        raise ValueError(key)
    return [float(x) for x in m.group(1).replace("\n", " ").split(",") if x.strip() and not x.strip().startswith(";")]


STRIPS = ["raw_1200_rd_rf_or", "raw_3088_rd_rf_or", "raw_5232_rd_rf_or",
          "raw_7216_rd_rf_or", "raw_8784_rd_rf_or", "raw_10096_rd_rf_or"]


def load_all():
    return {s: Cube(s) for s in STRIPS}


def stretch(x, lo=2, hi=98):
    a, b = np.nanpercentile(x, [lo, hi])
    if b <= a:
        b = a + 1e-6
    return np.clip((x - a) / (b - a), 0, 1)


def rgb_png(path, rgb, title="", figsize=None, dpi=110):
    """rgb: (3,H,W) float array, already stretched."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    h, w = rgb.shape[1:]
    if figsize is None:
        sc = 900.0 / max(h, w)
        figsize = (w * sc / 100, h * sc / 100)
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    ax.imshow(np.transpose(rgb, (1, 2, 0)), interpolation="nearest")
    ax.set_title(title, fontsize=9)
    ax.axis("off")
    fig.tight_layout(pad=0.2)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


# ---------- GPU / CPU device helpers ----------
_XGB_CUDA_OK = None


def requested_device():
    """Return 'auto', 'cuda', or 'cpu' from BNUZ_DEVICE env var."""
    return os.environ.get("BNUZ_DEVICE", "auto").strip().lower()


def get_torch_device(cpu_threads=10):
    """Select CUDA GPU automatically when available (override with BNUZ_DEVICE=cpu|cuda)."""
    if os.name == "nt":
        import ctypes
        sys32 = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32")
        for dll in ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll"):
            p = os.path.join(sys32, dll)
            if os.path.exists(p):
                try:
                    ctypes.WinDLL(p)
                except OSError:
                    pass
    import torch
    req = requested_device()
    if req == "cpu":
        torch.set_num_threads(cpu_threads)
        return torch.device("cpu")
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        return torch.device("cuda")
    if req == "cuda":
        raise RuntimeError("BNUZ_DEVICE=cuda requested, but torch.cuda.is_available() is False")
    torch.set_num_threads(cpu_threads)
    return torch.device("cpu")


def xgb_device():
    """Return 'cuda' only when XGBoost can genuinely execute on a visible GPU, else 'cpu'."""
    global _XGB_CUDA_OK
    req = requested_device()
    if req == "cpu":
        return "cpu"
    if _XGB_CUDA_OK is None:
        try:
            import warnings
            import xgboost as xgb
            X = np.zeros((4, 2), dtype=np.float32)
            y = np.array([0, 1, 0, 1], dtype=np.int32)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                m = xgb.XGBClassifier(n_estimators=1, max_depth=1, tree_method="hist",
                                      device="cuda", verbosity=0)
                m.fit(X, y)
                fell_back = any(
                    "No visible GPU" in str(w.message) or "changed from GPU to CPU" in str(w.message)
                    for w in caught
                )
            _XGB_CUDA_OK = not fell_back
        except Exception:
            _XGB_CUDA_OK = False
    if _XGB_CUDA_OK:
        return "cuda"
    if req == "cuda":
        raise RuntimeError("BNUZ_DEVICE=cuda requested, but XGBoost CUDA is unavailable")
    return "cpu"


def xgb_params(**kwargs):
    """Build XGBClassifier kwargs with automatic GPU/CPU device selection."""
    dev = xgb_device()
    p = dict(tree_method="hist", device=dev)
    if dev == "cpu":
        p["n_jobs"] = kwargs.pop("n_jobs", 10)
    else:
        kwargs.pop("n_jobs", None)
    p.update(kwargs)
    return p


def xgb_predict_proba(clf, X):
    """Zero-warning GPU/CPU probability prediction via DMatrix."""
    import xgboost as xgb
    dm = xgb.DMatrix(np.ascontiguousarray(X, dtype=np.float32))
    p = clf.get_booster().predict(dm)
    if p.ndim == 1:
        p = np.stack([1.0 - p, p], axis=1)
    return p


def xgb_predict(clf, X):
    """Zero-warning GPU/CPU class prediction preserving clf.classes_."""
    p = xgb_predict_proba(clf, X)
    return np.asarray(clf.classes_)[p.argmax(axis=1)]


