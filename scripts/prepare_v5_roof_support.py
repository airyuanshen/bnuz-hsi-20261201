"""Build a compact v5 evidence raster from a v3 map, its confidence and the VNIR mosaic."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import rasterio


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bnuz_hsi.data.roof_veto import (CONFIDENCE_CODE, ROOF, ROOF_ENCODING, ROOF_QUANTILE,
                                  red_edge_features, roof_cutoff, spectral_support)  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="Directory with mosaic_meta.json and mosaic.f16")
    parser.add_argument("--v3-map", type=Path, required=True)
    parser.add_argument("--confidence", type=Path, required=True, help="Matching v3 confidence_max.tif (uint8 probability × 255)")
    parser.add_argument("--reference", type=Path, default=ROOT / "examples/v5/e24_roi_replay.npz")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.suffix.lower() not in {".tif", ".tiff"}:
        parser.error("Output must have a .tif or .tiff extension")
    inputs = (args.v3_map, args.confidence, args.reference, args.cache / "mosaic_meta.json", args.cache / "mosaic.f16")
    if args.output.resolve() in {path.resolve() for path in inputs}:
        parser.error("Choose a separate output GeoTIFF")
    meta = json.loads((args.cache / "mosaic_meta.json").read_text(encoding="utf-8"))
    shape = meta["H"], meta["W"]
    mosaic_transform = rasterio.transform.from_origin(meta["lon0"], meta["lat1"], meta["dlon"], meta["dlat"])
    cube = np.memmap(args.cache / "mosaic.f16", dtype=np.float16, mode="r", shape=(meta["B"], *shape))
    wavelengths = np.asarray(meta["wl"])
    with np.load(args.reference) as ref:
        crop_features = red_edge_features(cube, wavelengths, ref["rows"], ref["cols"])
        if not np.allclose(crop_features, ref["features"], rtol=0, atol=1e-7):
            raise ValueError("Mosaic features disagree with the campus reference")
        cutoff = roof_cutoff(crop_features[:, 1], ref["truth"], ref["roi"], ref["all56"])
    if not np.isfinite(cutoff):
        raise ValueError("No eligible roof samples in the reference")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(args.v3_map) as land, rasterio.open(args.confidence) as confidence:
        if (land.crs is None or land.crs.to_epsg() != 4326 or confidence.crs != land.crs
                or land.shape != confidence.shape or land.shape != shape
                or not land.transform.almost_equals(mosaic_transform, precision=1e-12)
                or not land.transform.almost_equals(confidence.transform, precision=1e-12)):
            raise ValueError("Mosaic, v3 classes and confidence must share the campus raster grid")
        if land.count != 1 or confidence.count != 1 or land.dtypes[0] != "uint8" or confidence.dtypes[0] != "uint8":
            raise ValueError("Expected single-band uint8 GeoTIFFs")
        labels, certainty = land.read(1), confidence.read(1)
        support = np.zeros(shape, dtype=np.uint8)
        support[labels == 0] = 255
        rows, cols = np.nonzero((labels == ROOF) & (certainty <= CONFIDENCE_CODE))
        for start in range(0, len(rows), 65536):
            part = slice(start, start + 65536)
            feat = red_edge_features(cube, wavelengths, rows[part], cols[part])
            support[rows[part], cols[part]] = spectral_support(feat, cutoff)
        with TemporaryDirectory(prefix="roof-support-", dir=args.output.parent) as tmpdir:
            staged = Path(tmpdir) / args.output.name
            with rasterio.open(staged, "w", **dict(land.profile, nodata=255)) as dest:
                dest.write(support, 1)
                dest.set_band_description(1, "Confidence-gated VNIR roof evidence")
                dest.update_tags(roof_encoding=ROOF_ENCODING, red_edge_cutoff=f"{cutoff:.9f}",
                                 roof_roi_quantile=str(ROOF_QUANTILE), confidence_code_max=str(CONFIDENCE_CODE),
                                 support_classes="0=none,1=sparse-vegetation evidence,255=NoData")
            staged.replace(args.output)
    print(f"Roof red-edge cutoff {cutoff:.9f}, {np.count_nonzero(support == 1):,} candidate pixels")


if __name__ == "__main__":
    main()
