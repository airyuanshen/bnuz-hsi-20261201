"""Recompute the shipped OOF comparison and optionally check a reproduced map."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import rasterio


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bnuz_hsi.data.canopy import neighborhood_heights, read_canopy_grid, refine_labels  # noqa: E402


def score(truth, prediction, mask):
    y, labels = truth[mask], prediction[mask]
    cm = np.bincount(10 * (y.astype(np.int16) - 1) + (labels - 1), minlength=100).reshape(10, 10)
    per_class = cm.sum(axis=1)
    f1 = 2 * cm.diagonal() / np.maximum(per_class + cm.sum(axis=0), 1)
    return {"n_px": int(mask.sum()), "oa": float(np.mean(y == labels)),
            "macro_f1": float(f1[per_class > 0].mean()), "grass_f1": float(f1[2])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", type=Path, help="compare a reproduced GeoTIFF to the shipped classification")
    args = parser.parse_args()
    example = ROOT / "examples" / "canopy"
    results_dir = ROOT / "results"
    with np.load(example / "e21_roi_replay.npz") as reference:
        data = dict(reference)
    with rasterio.open(example / "campus_chm_support.tif") as ds:
        grid = read_canopy_grid(ds)
    upper, lower = neighborhood_heights(grid)
    rows, cols = data["rows"], data["cols"]
    v3, truth = data["v3_pred"], data["truth"]
    v4 = refine_labels(v3, upper[rows, cols], lower[rows, cols])
    if not np.array_equal(v4, data["v4_pred"]):
        raise ValueError("Reproduced ROI predictions differ from the release")
    published = json.loads((results_dir / "e21.json").read_text(encoding="utf-8"))["models"]
    for name in ("all56", "orig39_subset", "legacy_far29m_subset"):
        mask = data[name]
        before, after = score(truth, v3, mask), score(truth, v4, mask)
        for actual, expected in ((before, published["replayed_v3"][name]),
                                 (after, published["canopy_disk_3px"][name])):
            for key in ("n_px", "oa", "macro_f1"):
                if not np.isclose(actual[key], expected[key], rtol=0, atol=1e-12):
                    raise ValueError(f"{name} does not match the recorded {key}")
        print(f"{name}: {before['oa']:.2%} -> {after['oa']:.2%}, n={after['n_px']:,}")

    shipped = results_dir / "champion_v4_chm.tif"
    with rasterio.open(example / "champion_v3.tif") as base, rasterio.open(shipped) as product:
        labels = base.read(1)
        expected = refine_labels(labels, upper, lower)
        if base.crs != product.crs or base.transform != product.transform or product.nodata != 0:
            raise ValueError("The released map has incorrect georeferencing or NoData")
        if not np.array_equal(product.read(1), expected):
            raise ValueError("The released map differs from the reproduced map")
        print(f"GeoTIFF matches the CPU rule, {(expected != labels).sum():,} pixels changed")
        if args.map:
            with rasterio.open(args.map) as check:
                if (check.crs != product.crs or check.transform != product.transform or check.nodata != product.nodata
                        or not np.array_equal(check.read(1), expected)):
                    raise ValueError("The supplied GeoTIFF differs from the released map")
            print("Supplied GeoTIFF matches the release pixel for pixel")


if __name__ == "__main__":
    main()
