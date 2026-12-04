"""Render the README comparison directly from the published GeoTIFFs."""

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
    with rasterio.open(ROOT / "examples" / "canopy" / "champion_v3.tif") as source:
        v3 = source.read(1)
    with rasterio.open(ROOT / "results" / "champion_v4_chm.tif") as source:
        v4 = source.read(1)
    palette = np.array([(249, 251, 250), *CLASS_COLORS.values()], dtype=np.uint8)
    changed = np.full((*v3.shape, 3), [249, 251, 250], dtype=np.uint8)
    changed[v3 > 0] = (213, 224, 220)
    changed[(v3 == 2) & (v4 == 3)] = TO_GRASS
    changed[(v3 == 3) & (v4 == 2)] = TO_TREE

    fig = plt.figure(figsize=(15, 6.5), dpi=106, facecolor=BACKGROUND)
    fig.text(.032, .930, "Campus land cover, before and after canopy refinement", fontsize=22,
             fontweight="bold", color=INK)
    fig.text(.033, .888, "BNU Zhuhai  •  0.364 m grid  •  published full-scene GeoTIFFs", fontsize=11, color=MUTED)
    axes = [fig.add_axes((x, .223, .297, .589), facecolor=PANEL) for x in (.034, .3515, .669)]
    headings = (("v3 baseline", "Tri-paradigm land-cover ensemble"),
                ("v4 + canopy height", "3-pixel support neighborhood"),
                ("Where labels changed", "446,730 pixels on the campus grid"))
    for ax, rgb, (title, subtitle) in zip(axes, (palette[v3], palette[v4], changed), headings):
        position_map(ax, rgb)
        ax.text(0, 1.068, title, transform=ax.transAxes, va="bottom", fontsize=14, fontweight="bold", color=INK)
        ax.text(0, 1.024, subtitle, transform=ax.transAxes, va="bottom", fontsize=9, color=MUTED)
    x, y = 120, 2150
    axes[0].plot([x, x + 150 / .364], [y, y], color=INK, lw=2.1)
    axes[0].text(x, y - 52, "150 m", color=INK, fontsize=9)

    land = [Patch(facecolor=np.array(CLASS_COLORS[i]) / 255, label=name) for i, name in enumerate(NAMES, 1)]
    directions = [Patch(facecolor=np.array(rgb) / 255, label=label)
                  for rgb, label in ((TO_GRASS, "Tree to grass"), (TO_TREE, "Grass to tree"))]
    fig.legend(handles=land, loc="lower left", bbox_to_anchor=(.027, .052), ncol=5, frameon=False,
               labelcolor=INK, fontsize=9, columnspacing=1.5, handlelength=1.1)
    fig.legend(handles=directions, loc="lower left", bbox_to_anchor=(.662, .057), ncol=1, frameon=False,
               labelcolor=INK, fontsize=9, handlelength=1.1)
    fig.text(.033, .027, "Height prior  •  Meta/WRI CHMv2  •  campus source image: 2019-09-23", fontsize=8, color=MUTED)

    temp = ROOT / "figures" / "v4_canopy_comparison.tmp.png"
    fig.savefig(temp, facecolor=BACKGROUND, dpi=106)
    plt.close(fig)
    with Image.open(temp) as image:
        image.convert("RGB").save(ROOT / "figures" / "v4_canopy_comparison.webp", quality=88, method=6)
    temp.unlink()


if __name__ == "__main__":
    main()
