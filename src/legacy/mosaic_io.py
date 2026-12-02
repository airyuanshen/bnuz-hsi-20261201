"""mosaic_io.py — access helpers for the cached mosaic."""
import json
import os
import numpy as np
import rslib as R

META = json.load(open(os.path.join(R.CACHE, "mosaic_meta.json")))
H, W, B = META["H"], META["W"], META["B"]
WL = np.array(META["wl"], dtype=np.float64)
BANDS = META["bands"]


def cube():
    return np.memmap(os.path.join(R.CACHE, "mosaic.f16"), dtype=np.float16, mode="r", shape=(B, H, W))


def mask():
    return np.load(os.path.join(R.CACHE, "mosaic_mask.npy"))


def src():
    return np.load(os.path.join(R.CACHE, "mosaic_src.npy"))


def bidx(wl):
    dd = np.abs(WL - wl)
    n = int(np.argmin(dd))
    assert dd[n] < 6.0, (wl, WL[n])
    return n


def bands_at(wls):
    return np.array([bidx(w) for w in wls])


def read(wls, rows=None):
    """(k, h, W) float32 for the requested wavelengths."""
    m = cube()
    idx = bands_at(wls)
    if rows is None:
        return np.asarray(m[idx], dtype=np.float32)
    r0, r1 = rows
    return np.asarray(m[idx, r0:r1, :], dtype=np.float32)


def rowcol(lon, lat):
    c = (lon - META["lon0"]) / META["dlon"] - 0.5
    r = (META["lat1"] - lat) / META["dlat"] - 0.5
    return r, c


def lonlat(row, col):
    return META["lon0"] + (col + 0.5) * META["dlon"], META["lat1"] - (row + 0.5) * META["dlat"]


def downscale(arr, factor, how="mean"):
    """arr (..., H, W) -> (..., H//f, W//f)."""
    hh = (arr.shape[-2] // factor) * factor
    ww = (arr.shape[-1] // factor) * factor
    a = arr[..., :hh, :ww]
    if how == "mean":
        return a.reshape(a.shape[:-2] + (hh // factor, factor, ww // factor, factor)).mean(axis=(-3, -1))
    return a[..., ::factor, ::factor]


def save_png(path, rgb, title="", width=1200):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    if rgb.ndim == 3 and rgb.shape[0] in (3, 4) and rgb.shape[-1] not in (3, 4):
        rgb = np.transpose(rgb, (1, 2, 0))
    h, w = rgb.shape[0], rgb.shape[1]
    fig, ax = plt.subplots(figsize=(width / 100, width * h / w / 100), dpi=100)
    ax.imshow(rgb, interpolation="nearest")
    ax.set_title(title, fontsize=9); ax.axis("off")
    fig.tight_layout(pad=0.15)
    fig.savefig(path, dpi=100); plt.close(fig)
    return path
