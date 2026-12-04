"""CPU refinement of v3 tree and grass labels with aligned canopy heights."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter

from bnuz_hsi.config import CLASS_COLORS


TREE, GRASS = 2, 3
TREE_TO_GRASS_MAX_M = 1.0
GRASS_TO_TREE_MIN_M = 3.0
SUPPORT_RADIUS_PIXELS = 3
SUPPORT_ENCODING = "threshold_support_v1"


def read_canopy_grid(dataset):
    """Decode metric heights or the compact, ordered support tiers in the release."""
    encoding = dataset.tags().get("canopy_encoding")
    if encoding not in (None, SUPPORT_ENCODING):
        raise ValueError(f"Unsupported canopy encoding: {encoding}")
    height = dataset.read(1, masked=True).astype(np.float32).filled(np.nan)
    if encoding == SUPPORT_ENCODING:
        valid = np.isfinite(height)
        if not np.isin(height[valid], (0, 2, 3)).all():
            raise ValueError("The support raster must use tier codes 0, 2, 3 and masked NoData")
    return height


def neighborhood_heights(grid, radius=SUPPORT_RADIUS_PIXELS):
    """Return disk-wise maximum and minimum, invalidating incomplete neighborhoods."""
    if radius < 0:
        raise ValueError("Neighborhood radius must be nonnegative")
    if radius == 0:
        return grid, grid
    rows, cols = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    disk = rows**2 + cols**2 <= radius**2
    valid = np.isfinite(grid) & (grid >= 0)
    upper = maximum_filter(np.where(valid, grid, np.inf), footprint=disk, mode="constant", cval=np.inf)
    lower = minimum_filter(np.where(valid, grid, -np.inf), footprint=disk, mode="constant", cval=-np.inf)
    return upper, lower


def refine_labels(labels, upper, lower):
    """Change labels only when the whole neighborhood supports the decision."""
    if not labels.shape == upper.shape == lower.shape:
        raise ValueError("Land-cover labels and canopy-height bounds must have the same shape")
    revised = labels.copy()
    revised[(labels == TREE) & np.isfinite(upper) & (upper >= 0) & (upper <= TREE_TO_GRASS_MAX_M)] = GRASS
    revised[(labels == GRASS) & np.isfinite(lower) & (lower >= GRASS_TO_TREE_MIN_M)] = TREE
    return revised


def refine_map(v3_map, canopy_grid, output, radius=SUPPORT_RADIUS_PIXELS):
    """Write the refined label GeoTIFF and change counts to separate output files."""
    import rasterio

    v3_map, canopy_grid, output = map(Path, (v3_map, canopy_grid, output))
    if output.suffix.lower() not in {".tif", ".tiff"}:
        raise ValueError("Output must have a .tif or .tiff extension")
    inputs = {v3_map.resolve(), canopy_grid.resolve()}
    report_path = output.with_suffix(".json")
    if output.resolve() in inputs or report_path.resolve() in inputs:
        raise ValueError("Output paths must be separate from the inputs")

    changes = np.zeros((11, 11), dtype=np.int64)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="canopy-", dir=output.parent) as tmpdir:
        staged_map = Path(tmpdir) / output.name
        with rasterio.open(v3_map) as base, rasterio.open(canopy_grid) as canopy:
            if (base.crs is None or base.crs != canopy.crs or base.shape != canopy.shape
                    or not base.transform.almost_equals(canopy.transform, precision=1e-12)):
                raise ValueError("Canopy height and v3 land cover must share the same raster grid and CRS")
            if base.count != 1 or canopy.count != 1 or base.dtypes[0] != "uint8" or base.nodata not in (None, 0):
                raise ValueError("Expected a single uint8 v3 class band with NoData=0 and a single height band")
            height = read_canopy_grid(canopy)
            upper, lower = neighborhood_heights(height, radius)
            with rasterio.open(staged_map, "w", **dict(base.profile, nodata=0)) as dest:
                for _, window in base.block_windows(1):
                    labels = base.read(1, window=window)
                    if np.any(labels > 10):
                        raise ValueError("Expected class codes 1–10 and NoData code 0")
                    rows, cols = window.toslices()
                    refined = refine_labels(labels, upper[rows, cols], lower[rows, cols])
                    pairs = 11 * labels.astype(np.int16).ravel() + refined.ravel()
                    changes += np.bincount(pairs, minlength=121).reshape(11, 11)
                    dest.write(refined, 1, window=window)
                dest.update_tags(**base.tags())
                dest.update_tags(model="champion_v3 + CHMv2 canopy prior", support_radius_pixels=str(radius),
                                 tree_to_grass_max_height_m=str(TREE_TO_GRASS_MAX_M),
                                 grass_to_tree_min_height_m=str(GRASS_TO_TREE_MIN_M),
                                 canopy_source=canopy.tags().get("source", ""))
                colormap = {label: (*rgb, 255) for label, rgb in CLASS_COLORS.items()}
                colormap[0] = (0, 0, 0, 0)
                dest.write_colormap(1, colormap)
        report = {
            "source_map": v3_map.name,
            "output_map": output.name,
            "support_radius_pixels": radius,
            "tree_to_grass": int(changes[TREE, GRASS]),
            "grass_to_tree": int(changes[GRASS, TREE]),
            "pixels_by_original_class": changes.sum(axis=1).tolist(),
            "pixels_by_revised_class": changes.sum(axis=0).tolist(),
        }
        staged_report = Path(tmpdir) / report_path.name
        staged_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        staged_map.replace(output)
        staged_report.replace(report_path)
    return report
