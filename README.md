<div align="center">

# 🛰️ BNU Zhuhai Hyperspectral Land-Cover Mapping

**v4 · Canopy-aware campus mapping on a 0.364 m grid**

English · [简体中文](README_zh.md)

[![Release v4](https://img.shields.io/badge/release-v4--20261204-087F73?style=flat-square)](VERSION)
[![56-ROI OA 98.72%](https://img.shields.io/badge/56--ROI%20OA-98.72%25-16865C?style=flat-square)](#paired-benchmark)
[![Far OA 98.47%](https://img.shields.io/badge/Far%20%3E%2029%20m-98.47%25-266B9C?style=flat-square)](#paired-benchmark)
[![CPU replay](https://img.shields.io/badge/demo-CPU%20%2B%20offline-405A70?style=flat-square)](#quick-start)
[![MIT code](https://img.shields.io/badge/code-MIT-5F6473?style=flat-square)](LICENSE)

[Quick start](#quick-start) · [Benchmark](#paired-benchmark) · [Full pipeline](#mapping-pipeline) · [Release notes](docs/V4_RELEASE_20261204.md)

<img src="figures/v4_canopy_comparison.webp" width="100%" alt="Three measured maps comparing v3, v4, and the campus pixels relabelled between tree and grass">

</div>

Six UAV hyperspectral flight strips produce a ten-class map of the BNU Zhuhai campus. v4 adds a canopy-height decision rule to the v3 spectral, spatial, and vision ensemble. It revises a tree or grass label only when the entire 3-pixel-radius neighborhood supports the change. The released campus example runs locally on CPU.

## Paired benchmark

**25,956 annotated pixels · 56 leave-one-ROI-out folds · 10 land-cover classes**

| Method | 56-ROI OA | Macro-F1 | Grass F1 | Far > 29 m OA |
| :-- | --: | --: | --: | --: |
| `champion_v3` on the replayed folds | 97.04% | 0.956 | 0.824 | 96.21% |
| **v4 with 3-pixel canopy support** | **98.72%** | **0.975** | **0.971** | **98.47%** |
| Change | **+1.68 pp** | +0.018 | +0.147 | **+2.26 pp** |

The 3-pixel rule corrected **435** held-out pixels and added **0** errors on these folds. The 95% paired bootstrap interval across 44 spatial groups is **[0.00, +5.11] percentage points**. Most corrections are concentrated in two grass ROIs. The original v3 release reported 97.43% OA. This table uses the v3 predictions paired with exactly the same evaluation pixels. `Far > 29 m` is a subset of those fold predictions. [Complete results](results/e21.json) · [Evaluation notes](docs/V4_RELEASE_20261204.md#evaluation)

## Quick start

Run from the repository root. The inputs and validation snapshot are included.

```bash
python -m pip install -r requirements-canopy.txt
python main.py refine-canopy --v3-map examples/canopy/champion_v3.tif --canopy-grid examples/canopy/campus_chm_support.tif --output out/champion_v4_chm.tif
python scripts/verify_canopy_release.py --map out/champion_v4_chm.tif
```

The verifier reproduces all three ROI scores and checks the generated GeoTIFF pixel for pixel. The pictured maps and the technical inputs are available here.

| Artifact | Contents |
| :-- | :-- |
| [v4 campus GeoTIFF](results/champion_v4_chm.tif) | 2,836 × 2,318 labelled pixels, WGS84 and GIS palette |
| [v3 baseline GeoTIFF](examples/canopy/champion_v3.tif) | Campus product from the `champion_v3` bundle |
| [Canopy support grid](examples/canopy/campus_chm_support.tif) | CHMv2 crop aligned to the campus grid and encoded into three height tiers |
| [Pixel change counts](results/champion_v4_chm.json) | 266,750 tree → grass and 179,980 grass → tree changes |

## Mapping pipeline

```mermaid
flowchart LR
    A[Six orthorectified ENVI strips] --> B[245-band reflectance mosaic]
    B --> C[70 HSI features and DINOv3-SAT features]
    C --> D["MS-SSRN-SE · Superpixel-GAT · Random forest"]
    D --> E[champion_v3 class map]
    F[Meta/WRI CHMv2 canopy height] --> G[Local height support]
    E --> H[v4 tree and grass refinement]
    G --> H
    H --> I[GeoTIFF and change counts]
```

<details>
<summary><strong>Build the v3 base map from raw UAV imagery</strong></summary>

Install the [full requirements](requirements.txt), or use the [GPU environment](requirements-gpu.txt) documented in the [project guide](PROJECT_GUIDE.md). Place the six ENVI strips and headers in `data/HSI/`, or set `BNUZ_HSI_DATA` to the data directory.

```bash
python main.py qa
python main.py mosaic
python main.py features
python main.py dataset
python main.py extract-dino --backbone dinov3_sat
python main.py train --preset champion_v3 --bundle champion_v3
python main.py infer --bundle champion_v3
```

Apply `refine-canopy` to `out/classification_final.tif` using a canopy raster aligned to the output grid. The command accepts metric heights or the tagged support grid shipped here.

</details>

<details>
<summary><strong>Explore the hyperspectral inputs and historical experiments</strong></summary>

| Visible reflectance mosaic | Near-infrared false colour |
| :--: | :--: |
| ![Visible light mosaic](figures/01_mosaic_truecolor.png) | ![Near-infrared false-colour mosaic](figures/02_mosaic_falsecolor.png) |

The [E0–E14 experiment log](docs/EXPERIMENTS_LOG.md) covers the original baselines, spectral and texture features, DINO embeddings and fusion. The [December 3 v4 changelog](docs/V4_CHANGELOG.md) retains TTA and equal-weight comparisons. The [December 4 release notes](docs/V4_RELEASE_20261204.md) cover the E14 precision correction and E15–E21 experiments.

</details>

## Data and scope

CHMv2 is a satellite-image estimate of canopy height. The source imagery over these ROIs dates to **2019-09-23**. The full-scene candidate revises **10.34%** of valid mapped pixels, all between tree and grass. The reported validation covers the existing annotated ROIs. [CHMv2 source, attribution and terms](examples/canopy/ATTRIBUTION.md)

Project code is under the [MIT license](LICENSE). The original UAV imagery is supplied separately by its data provider.
