"""Replay the v5 ablation winner using independent roof cutoffs for each held-out ROI."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import rasterio

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from verify_canopy_release import score  # noqa: E402
from bnuz_hsi.data.canopy import V5_TREE_SUPPORT, neighborhood_heights, read_canopy_grid, refine_labels  # noqa: E402
from bnuz_hsi.data.roof_veto import CONFIDENCE_CODE, ROOF_ENCODING, revise_roof, roof_cutoff, spectral_support  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", type=Path, help="verify a reproduced GeoTIFF against the shipped product")
    args = parser.parse_args()
    with np.load(ROOT / "examples/v5/e24_roi_replay.npz") as archive:
        d = dict(archive)
    with rasterio.open(ROOT / "examples/canopy/campus_chm_support.tif") as source:
        canopy = read_canopy_grid(source)
    rows, cols = d["rows"], d["cols"]
    root_cases = json.loads((ROOT / "results/e24.json").read_text(encoding="utf-8"))["candidates"]
    eligible = d["all56"]
    cutoff = np.full(len(eligible), np.inf)
    for rid in np.unique(d["roi"][eligible]):
        test = d["roi"] == rid
        cutoff[test] = roof_cutoff(d["features"][:, 1], d["truth"], d["roi"], eligible & ~test)
    candidate = spectral_support(d["features"], cutoff) & (d["confidence"] <= CONFIDENCE_CODE)

    for method, support, expected in (("q995_cap140", 1.0, "strict_pred"),
                                       ("relaxed_q995_cap140", V5_TREE_SUPPORT, "v5_pred")):
        upper, lower = neighborhood_heights(canopy, tree_support=support)
        canopy_pred = refine_labels(d["v3_pred"], upper[rows, cols], lower[rows, cols])
        prediction = revise_roof(canopy_pred, candidate.astype(np.uint8))
        if not np.array_equal(prediction, d[expected]):
            raise ValueError(f"Fold predictions differ from the release for {method}")
        for split in ("all56", "orig39_subset", "legacy_far29m_subset"):
            values = score(d["truth"], prediction, d[split])
            recorded = root_cases[method]["scores"][split]
            if not all(np.isclose(values[k], recorded[k], atol=1e-12, rtol=0) for k in ("n_px", "oa", "macro_f1")):
                raise ValueError(f"Metric mismatch for {method} {split}")
            print(f"{method} {split}: {values['oa']:.2%} OA, n={values['n_px']:,}")

    upper, lower = neighborhood_heights(canopy, tree_support=V5_TREE_SUPPORT)
    with rasterio.open(ROOT / "examples/canopy/champion_v3.tif") as old, \
            rasterio.open(ROOT / "examples/v5/roof_support.tif") as evidence, \
            rasterio.open(ROOT / "results/champion_v5.tif") as product:
        if evidence.tags().get("roof_encoding") != ROOF_ENCODING:
            raise ValueError("Incorrect roof support encoding")
        expected = revise_roof(refine_labels(old.read(1), upper, lower), evidence.read(1))
        if old.crs != product.crs or old.transform != product.transform or product.nodata != 0:
            raise ValueError("Incorrect v5 raster metadata")
        if not np.array_equal(expected, product.read(1)):
            raise ValueError("Shipped v5 map differs from the reproduced map")
        if args.map:
            with rasterio.open(args.map) as reproduced:
                if (reproduced.crs != product.crs or reproduced.transform != product.transform
                        or reproduced.nodata != 0 or not np.array_equal(reproduced.read(1), expected)):
                    raise ValueError("Supplied GeoTIFF differs from the released map")
        print("Campus GeoTIFF matches the v5 rule pixel for pixel")


if __name__ == "__main__":
    main()
