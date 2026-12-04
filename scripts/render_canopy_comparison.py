"""Render the README comparison directly from the published GeoTIFFs."""

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from PIL import Image
import rasterio


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bnuz_hsi.config import CLASS_COLORS  # noqa: E402


BACKGROUND = "#EDF3F1"
PANEL = "#F9FBFA"
INK = "#173C34"
MUTED = "#506B64"
TO_GRASS = (225, 105, 55)
TO_TREE = (45, 108, 201)
NAMES = ("Water", "Tree", "Grass", "Artificial turf", "Asphalt", "Concrete", "Building", "Running track", "Sparse vegetation", "Shadow")


def position_map(ax, rgb):
    ax.imshow(rgb, interpolation="nearest")
    ax.set_axis_off()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v5", action="store_true", help="render the v4-to-v5 comparison")
    args = parser.parse_args()
    baseline_file = "results/champion_v4_chm.tif" if args.v5 else "examples/canopy/champion_v3.tif"
    result_file = "results/champion_v5.tif" if args.v5 else "results/champion_v4_chm.tif"
    with rasterio.open(ROOT / baseline_file) as source:
        before = source.read(1)
    with rasterio.open(ROOT / result_file) as source:
        after = source.read(1)
    palette = np.array([(249, 251, 250), *CLASS_COLORS.values()], dtype=np.uint8)
    changed = np.full((*before.shape, 3), [249, 251, 250], dtype=np.uint8)
    changed[before > 0] = (213, 224, 220)
    transitions = ((2, 3, TO_GRASS, "Tree to grass"),
                   (7, 9, TO_TREE, "Roof to sparse vegetation") if args.v5 else (3, 2, TO_TREE, "Grass to tree"))
    for old, new, rgb, _ in transitions:
        changed[(before == old) & (after == new)] = rgb

    fig = plt.figure(figsize=(15, 6.5), dpi=106, facecolor=BACKGROUND)
    headline = "Campus land cover with canopy and red-edge evidence" if args.v5 else "Campus land cover, before and after canopy refinement"
    fig.text(.032, .930, headline, fontsize=22,
             fontweight="bold", color=INK)
    fig.text(.033, .888, "BNU Zhuhai  •  0.364 m grid  •  published full-scene GeoTIFFs", fontsize=11, color=MUTED)
    axes = [fig.add_axes((x, .223, .297, .589), facecolor=PANEL) for x in (.034, .3515, .669)]
    headings = (("v4 baseline", "Canopy height refinement"),
                ("v5 campus map", "Canopy + VNIR red-edge refinement")) if args.v5 else (
                ("v3 baseline", "Tri-paradigm land-cover ensemble"), ("v4 + canopy height", "3-pixel support neighborhood"))
    headings += (("Where labels changed", f"{np.count_nonzero(before != after):,} pixels on the campus grid"),)
    for ax, rgb, (title, subtitle) in zip(axes, (palette[before], palette[after], changed), headings):
        position_map(ax, rgb)
        ax.text(0, 1.068, title, transform=ax.transAxes, va="bottom", fontsize=14, fontweight="bold", color=INK)
        ax.text(0, 1.024, subtitle, transform=ax.transAxes, va="bottom", fontsize=9, color=MUTED)
    x, y = 120, 2150
    axes[0].plot([x, x + 150 / .364], [y, y], color=INK, lw=2.1)
    axes[0].text(x, y - 52, "150 m", color=INK, fontsize=9)

    land = [Patch(facecolor=np.array(CLASS_COLORS[i]) / 255, label=name) for i, name in enumerate(NAMES, 1)]
    directions = [Patch(facecolor=np.array(rgb) / 255, label=label) for _, _, rgb, label in transitions]
    fig.legend(handles=land, loc="lower left", bbox_to_anchor=(.027, .052), ncol=5, frameon=False,
               labelcolor=INK, fontsize=9, columnspacing=1.5, handlelength=1.1)
    fig.legend(handles=directions, loc="lower left", bbox_to_anchor=(.662, .057), ncol=1, frameon=False,
               labelcolor=INK, fontsize=9, handlelength=1.1)
    fig.text(.033, .027, "Height prior  •  Meta/WRI CHMv2  •  campus source image: 2019-09-23", fontsize=8, color=MUTED)

    name = "v5_comparison" if args.v5 else "v4_canopy_comparison"
    temp = ROOT / "figures" / f"{name}.tmp.png"
    fig.savefig(temp, facecolor=BACKGROUND, dpi=106)
    plt.close(fig)
    with Image.open(temp) as image:
        image.convert("RGB").save(ROOT / "figures" / f"{name}.webp", quality=88, method=6)
    temp.unlink()


if __name__ == "__main__":
    main()
