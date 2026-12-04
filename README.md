<div align="center">

# 🛰️ BNU Zhuhai Hyperspectral Land-Cover Mapping

**v5 · Canopy height and VNIR red-edge evidence on a 0.364 m grid**

English · [简体中文](README_zh.md)

[![Release v5](https://img.shields.io/badge/release-v5.0.0-087F73?style=flat-square)](VERSION)
[![56-ROI OA 99.38%](https://img.shields.io/badge/56--ROI%20OA-99.38%25-16865C?style=flat-square)](#paired-benchmark)
[![Far OA 99.36%](https://img.shields.io/badge/Far%20%3E%2029%20m-99.36%25-266B9C?style=flat-square)](#paired-benchmark)
[![CPU replay](https://img.shields.io/badge/demo-CPU%20%2B%20offline-405A70?style=flat-square)](#quick-start)
[![MIT code](https://img.shields.io/badge/code-MIT-5F6473?style=flat-square)](LICENSE)

[Quick start](#quick-start) · [Benchmark](#paired-benchmark) · [Full pipeline](#mapping-pipeline) · [Release notes](docs/V5_RELEASE.md)

<img src="figures/v5_comparison.webp" width="100%" alt="Three campus maps comparing v4, v5, and the pixels relabelled between tree, grass, roofs, and sparse vegetation">

</div>

Six UAV hyperspectral flight strips produce a ten-class map of the BNU Zhuhai campus. v5 combines canopy height with visible and near-infrared reflectance to refine grass and low-confidence roof predictions. The campus example and fold replay run locally on CPU.

## Paired benchmark

**25,956 annotated pixels · 56 leave-one-ROI-out folds · 10 land-cover classes**

| Method | 56-ROI OA | Macro-F1 | Sparse vegetation F1 | Far > 29 m OA |
| :-- | --: | --: | --: | --: |
| `champion_v3` on the replayed folds | 97.04% | 0.956 | 0.845 | 96.21% |
| v4 canopy height refinement | 98.72% | 0.975 | 0.845 | 98.47% |
| **v5 canopy height + red edge** | **99.38%** | **0.988** | **0.946** | **99.36%** |

Relative to v4, v5 corrected **186** held-out pixels and added **14** errors. The 95% paired bootstrap interval across 44 spatial groups is **[−0.09, +2.35] percentage points**. The sparse-vegetation recovery is concentrated in one ROI, and the variants were explored on this benchmark. The conservative `--strict-canopy` mode scored **99.33% OA**, with 161 corrections and 3 added errors. `Far > 29 m` is a subset of the original fold predictions. [Ablation results](results/e24.json) · [Evaluation notes](docs/V5_RELEASE.md)

## Quick start

Run from the repository root. The inputs and validation snapshot are included.

```bash
python -m pip install -r requirements-canopy.txt
python main.py refine-v5 --v3-map examples/canopy/champion_v3.tif --canopy-grid examples/canopy/campus_chm_support.tif --roof-support examples/v5/roof_support.tif --output out/champion_v5.tif
python scripts/verify_v5_release.py --map out/champion_v5.tif
```

The verifier reproduces all three ROI scores and checks the generated GeoTIFF pixel for pixel. The pictured maps and the technical inputs are available here.

| Artifact | Contents |
| :-- | :-- |
| [v5 campus GeoTIFF](results/champion_v5.tif) | 2,836 × 2,318 labelled pixels, WGS84 and GIS palette |
| [v4 canopy map](results/champion_v4_chm.tif) | Prior release map for comparison |
| [v3 baseline GeoTIFF](examples/canopy/champion_v3.tif) | Campus product from the `champion_v3` bundle |
| [Canopy support grid](examples/canopy/campus_chm_support.tif) | CHMv2 crop aligned to the campus grid and encoded into three height tiers |
| [VNIR roof support](examples/v5/roof_support.tif) | Compact evidence grid built from the mosaic and v3 confidence |
| [Pixel change counts](results/champion_v5.json) | Full-scene counts by class and transition |

## Mapping pipeline

```mermaid
flowchart LR
    A[Six orthorectified ENVI strips] --> B[245-band reflectance mosaic]
    B --> C[70 HSI features and DINOv3-SAT features]
    C --> D["MS-SSRN-SE · Superpixel-GAT · Random forest"]
    D --> E[champion_v3 class map]
    F[Meta/WRI CHMv2 canopy height] --> G[Local height support]
    E --> H[v5 vegetation refinement]
    G --> H
    B --> J[VNIR red-edge evidence]
    J --> H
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

For the campus mosaic, `scripts/prepare_v5_roof_support.py` rebuilds the roof evidence from `work/cache`, `out/classification_final.tif` and `out/confidence_max.tif`. Apply `refine-v5` with the rebuilt support and the aligned canopy grid. [Rebuild notes](docs/V5_RELEASE.md)

</details>

<details>
<summary><strong>Explore the hyperspectral inputs and historical experiments</strong></summary>

| Visible reflectance mosaic | Near-infrared false colour |
| :--: | :--: |
| ![Visible light mosaic](figures/01_mosaic_truecolor.png) | ![Near-infrared false-colour mosaic](figures/02_mosaic_falsecolor.png) |

The [E0–E14 experiment log](docs/EXPERIMENTS_LOG.md) covers the original baselines, spectral and texture features, DINO embeddings and fusion. The [December 3 v4 changelog](docs/V4_CHANGELOG.md) retains TTA and equal-weight comparisons. The [December 4 release notes](docs/V4_RELEASE_20261204.md) cover the E14 precision correction and E15–E21 experiments.

</details>

## Data and scope

CHMv2 is a satellite-image estimate of canopy height. The source imagery over these ROIs dates to **2019-09-23**. v5 changes **70,021** mapped pixels relative to v4, including 24,133 roof-to-sparse-vegetation changes. The reported accuracy covers the existing annotated ROIs. [CHMv2 source, attribution and terms](examples/canopy/ATTRIBUTION.md)

Project code is under the [MIT license](LICENSE). The original UAV imagery is supplied separately by its data provider.
