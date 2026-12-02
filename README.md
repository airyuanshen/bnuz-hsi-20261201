<div align="center">

# Tri-Paradigm UAV Hyperspectral Campus Land-Cover Mapping

**English** | [简体中文](README_zh.md)

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white" height="22" alt="Python"/></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.14%20(CUDA%2012.6)-EE4C2C?logo=pytorch&logoColor=white" height="22" alt="PyTorch"/></a>
  <a href="#main-benchmark-results"><img src="https://img.shields.io/badge/56--ROI%20LORO%20OA-97.43%25-2EA44F" height="22" alt="56-ROI LORO OA"/></a>
  <a href="#main-benchmark-results"><img src="https://img.shields.io/badge/39--ROI%20LORO%20OA-98.01%25-1F6FEB" height="22" alt="39-ROI LORO OA"/></a>
  <a href="#main-benchmark-results"><img src="https://img.shields.io/badge/Far%3E29m%20Audit-96.70%25-8957E5" height="22" alt="Far>29m Spatial Audit"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" height="22" alt="MIT License"/></a>
</p>

[**✨ Highlights**](#-overview--highlights) •
[**🏗️ Architecture**](#-framework-architecture) •
[**📊 Benchmarks**](#-quantitative-results) •
[**🖼️ Gallery**](#%EF%B8%8F-visual-gallery) •
[**🚀 Quick Start**](#-quick-start) •
[**📚 Docs**](#-documentation--resources) •
[**📝 Citation**](#-citation--references)

<br/>

<table>
  <tr>
    <td align="center" width="50%">
      <img src="figures/01_mosaic_truecolor.png" alt="UAV Hyperspectral True-Color Mosaic" width="100%"/>
      <br/>
      <sub><b>(a) 0.364 m UAV Hyperspectral Mosaic (True-Color Composite)</b><br/>Headwall Nano-Hyperspec · 245 Clean Bands (422–964 nm) · 57.25 ha</sub>
    </td>
    <td align="center" width="50%">
      <img src="figures/09_classification_map.png" alt="Champion-v3 10-Class Land-Cover Map" width="100%"/>
      <br/>
      <sub><b>(b) <code>champion_v3</code> 10-Class Land-Cover Map (97.43% LORO OA)</b><br/>MS-SSRN-SE + Superpixel-GAT (38 ms) + HSI &amp; DINOv3 SAT-493M RF</sub>
    </td>
  </tr>
</table>

</div>

---

## 🔥 News & Milestones

- **`[2026-12-02] v3.0 — Modular Engineering & Tri-Paradigm Champion (97.43% OA)`**:
  - Refactored legacy `step1_...step32_...` research scripts into a clean, decoupled Python package [`src/bnuz_hsi/`](src/bnuz_hsi/) with a unified CLI [`main.py`](main.py) and live `tqdm` progress bars.
  - Benchmarked **19 distinct models** spanning CNNs, GNNs, GBDTs, and Visual Foundation Models (`MS-SSRN-SE`, `Superpixel-GAT`, `CatBoost-GPU`, `DINOv2`, `DINOv3 SAT-493M`).
  - Deployed **`champion_v3`**, achieving **97.43% OA (κ = 0.969, Macro-F1 = 0.963)** on strict 56-ROI 10-class LORO, **98.01% OA (+9.72% over baseline)** on the original 39-ROI split, and **96.70% OA** on the strictly spatially isolated `Far > 29m` audit, while completing full-scene 6.57 M-pixel inference in **173.65 s** on a single laptop RTX 4060 GPU.
- **`[2026-12-02] v2.0 — 70-Dim Physics-Aware Features & Full 10-Class 56-ROI LORO (92.41% OA)`**:
  - Upgraded the feature stack from 40 to 70 dimensions (L2-invariant spectral shape, continuum removal, narrowband derivatives, canopy self-shadow density, and SLIC context) and expanded visually + spectrally verified ROIs to full 10-class coverage (unlocking `sparse_veg` and `shadow`).
- **`[2026-12-01] v1.0 — Initial Baseline & Self-Contained Report (88.29% OA)`**:
  - Completed 6-strip ENVI integrity QA, nearest-neighbour distance-priority mosaicking, 40-dim baseline LORO, and the standalone interactive report [`index.html`](index.html).

---

## ✨ Overview & Highlights

Sub-meter UAV hyperspectral imagery (HSI) captures both material-level spectral fingerprints (400–1000 nm, 272 bands) and fine urban geometry (0.364 m GSD). However, operational campus-scale land-cover mapping without ground-truth field campaigns remains challenging due to **spatial autocorrelation leakage**, **illumination and cast-shadow variability**, **evergreen tree-vs-lawn spectral overlap**, and **terracotta roof vs. red rubber track confusion**.

This repository provides a reproducible, end-to-end research and engineering framework for **10-class land-cover mapping** over **Beijing Normal University, Zhuhai (57.25 ha, 6.57 M pixels)** using Headwall **Nano-Hyperspec** imagery:

1. **Tri-Paradigm Cross-Modal Synergy (`champion_v3`)**: Integrates three architecturally orthogonal learners—a **Dual-Scale Spectral-Spatial Residual SE Network (`MS-SSRN-SE`, 9×9 + 29×29)**, a **Pure-PyTorch 81,270-Node Superpixel Graph Attention Network (`Superpixel-GAT`, 38.4 ms full-scene forward)**, and a **Cross-Modal Random Forest fusing 70-dim HSI + 40-dim aerial-pretrained `DINOv3 SAT-493M`**—producing large, consistent gains over every standalone paradigm.
2. **Zero-Leakage Evaluation & Strict `Far > 29m` Spatial Audit**: All models are evaluated strictly out-of-fold under **56-fold Leave-One-ROI-Out (LORO)** cross-validation, simultaneously reporting original 39-ROI apples-to-apples scores and an extra **strictly spatially isolated subset (`Far > 29m`)** excluding all 14 same-class ROI pairs closer than 80 px (29.1 m).
3. **Honest Negative Ablations Preserved**: Reports both successful designs and rigorously falsified hypotheses—including **off-nadir BRDF amplification** in global PIF cross-strip radiometric normalisation (E1) and **minority-class collapse** from rule-based weak-label mixing (E4).
4. **Decoupled High-Throughput GPU Engine**: Eliminates runtime overhead via **persisted model bundles** (`work/models/`), **valid-pixel masking** (skipping 34.3% NoData background), **fused single-pass streaming tabular I/O**, **zero-copy GPU `Tensor.unfold` + AMP**, **zero intermediate probability disk writes**, and low-overhead **`tqdm` progress bars**.

---

## 🏗️ Framework Architecture

```mermaid
flowchart LR
    subgraph S1["1. Data & Physics Layer (bnuz_hsi/data)"]
        A["6x ENVI BSQ Strips\n272 bands · 11 GB"] --> B["Distance-Priority Mosaic\n245 bands (422-964 nm)\n2318x2836 @ 0.364 m"]
        B --> C["70-Dim Feature Stack\nIndices · PCA · L2 Shape\nCanopy Shadow · SLIC"]
        B --> D["DINOv3 SAT-493M (timm)\nRGB + CIR Sliding Window\n40-Dim Dense PCA Cube"]
        C --> E["Superpixel RAG (graph.py)\n81,270 Nodes · 214,402 Edges"]
    end

    subgraph S2["2. Tri-Paradigm Learners (bnuz_hsi/models)"]
        C --> M1["MS-SSRN-SE (GPU, w=0.40)\n9x9 Fine + 29x29 Canopy\nSE Residual Attention"]
        E --> M2["Superpixel-GAT (GPU, w=0.30)\n3-Hop Edge-Weighted GAT\n38.4 ms Full-Scene Forward"]
        C --> M3["Cross-Modal RF (w=0.30)\n70-Dim HSI + 40-Dim DINOv3\nAerial Foundation Semantics"]
        D --> M3
    end

    subgraph S3["3. Streaming Inference & GIS Export (bnuz_hsi/engine)"]
        M1 --> F["In-Memory Probability Fusion\nValid-Only Masking (Skip 34.3% NoData)\nZero Intermediate Disk I/O"]
        M2 --> F
        M3 --> F
        F --> G["Confidence-Weighted\nSuperpixel Voting"]
        G --> H["Products (out/)\nENVI · GeoTIFF · PNG · stats.json"]
    end
```

---

## 📊 Quantitative Results

### Main Benchmark Results

All 19 single models and multi-family ensembles were evaluated strictly out-of-fold under identical splits (**Bold** = best in group). Complete metrics are archived in [`results/e10_leaderboard.json`](results/e10_leaderboard.json).

| Category | Model / Ensemble | 56-ROI (10-Class) OA / κ / F1 | Orig 39-ROI OA / κ | **Strict `Far > 29m` OA / F1** | Notes |
|---|---|---:|---:|---:|---|
| *Baseline* | `RBF SVM` (E0, 40-dim) | — | 88.29% / 0.852 | — | Initial baseline best |
| *Traditional ML* | `XGBoost-GPU` (62-dim no-SP) | 88.64% / 0.862 / 0.827 | 89.61% / 0.869 | 86.62% / 0.776 | Dropping `sp_*` prevents tree overfit |
| *Traditional ML* | `CatBoost-GPU` (70-dim / 62-dim) | 87.27% / 0.845 / 0.775 | 90.34% / 0.878 | 84.06% / 0.712 | Strong on 39-ROI; oblivious trees |
| *Traditional ML* | `Random Forest` (70-dim) | 90.88% / 0.889 / 0.876 | 90.83% / 0.884 | 90.33% / 0.865 | Best classical tabular model |
| *Deep HSI* | `1D-CNN` (245-band + Δλ) | 86.32% / 0.835 / 0.797 | 87.74% / 0.847 | 84.77% / 0.756 | Spectral-only neural baseline |
| *Deep HSI* | `Hybrid-CNN` (1D + 2D) | 90.53% / 0.885 / 0.868 | 91.46% / 0.892 | 87.96% / 0.822 | Dual-branch spectral-spatial fusion |
| *Deep HSI* | `2D-CNN` (15×15×12ch) | 91.57% / 0.897 / 0.884 | 92.15% / 0.901 | 89.07% / 0.872 | Compact patch-level CNN |
| *Deep HSI* | **`MS-SSRN-SE` (9×9 + 29×29)** | **92.97%** / **0.915** / **0.911** | 93.02% / 0.912 | **90.78%** / **0.895** | **#1 Single Model (56-ROI & Far)** |
| *Graph NN* | **`Superpixel-GAT` (81k nodes)** | 90.66% / 0.886 / 0.803 | **94.34%** / **0.928** | 88.09% / 0.725 | **#1 Single Model (39-ROI) · 38 ms** |
| *VFM (Vision-Only)* | `DINOv2` (RGB+CIR, 0 HSI bands) | 87.43% / 0.848 / 0.784 | 90.61% / 0.882 | 83.14% / 0.715 | Natural-image ViT-B/14 |
| *VFM (Vision-Only)* | `DINOv3 SAT-493M` (RGB+CIR, 0 HSI) | 88.82% / 0.865 / 0.802 | 92.08% / 0.901 | 85.05% / 0.739 | **+1.47% over DINOv2** (aerial prior) |
| *Cross-Modal* | `HSI + DINOv3-SAT MLP` | 89.23% / 0.870 / 0.813 | 91.98% / 0.900 | 85.99% / 0.750 | Building `0.98/0.99`, Concrete `0.94/0.96` |
| *Cross-Modal* | `HSI + DINOv2 RF` | 90.35% / 0.882 / 0.813 | 93.00% / 0.911 | 87.66% / 0.787 | Red-track UA `1.00`, Tree `0.92/0.88` |
| *Ensemble (E5)* | `e5_legacy` (`RF+XGB+2D-CNN`) | 92.41% / 0.908 / 0.904 | 92.49% / 0.905 | 90.42% / 0.890 | Prior generation champion |
| *Ensemble (Pure HSI)* | `champion_hsi` (`MS-SSRN+GAT+RF`) | 95.47% / 0.945 / 0.946 | 95.80% / 0.947 | 94.18% / 0.935 | **Best zero-VFM pure-HSI suite** |
| *Ensemble (Fast)* | `fast_v3` (`2D-CNN+GAT+DINOv3-RF`) | 95.68% / 0.947 / 0.936 | 96.41% / 0.954 | 94.46% / 0.923 | Faster 15×15 CNN + VFM preset |
| ***★ Champion (v3)*** | **`champion_v3` (`MS-SSRN+GAT+DINOv3-RF`)** | **97.43% / 0.969 / 0.963** | **98.01% / 0.975** | **96.70% / 0.955** | **★ Production Default (+9.72% vs E0)** |

### Per-Class Performance & Physical Campus Area Evolution (57.25 ha)

| Land-Cover Class | PA | UA | F1 | E0 Area (ha) | E6 Area (ha) | **`champion_v3` Area (ha / %)** | Physical Verification |
|---|---:|---:|---:|---:|---:|---:|---|
| 1. Water (`water`) | **1.000** | **1.000** | **1.000** | 4.97 | 4.21 | **4.18 (7.30%)** | Shadow false positives stripped cleanly |
| 2. Forest / Trees (`tree`) | **0.997** | 0.935 | 0.965 | 28.81 | 30.27 | **26.08 (45.55%)** | 29×29 scale cleanly separates understory lawns |
| 3. Grass / Low Veg (`grass`) | **0.762** | **0.988** | **0.860** | 5.68 | 5.45 | **9.48 (16.56%)** | Major leap: PA 0.41 → 0.76, UA 0.99 |
| 4. Artificial Turf (`art_turf`) | **1.000** | **0.997** | **0.999** | 1.53 | 0.65 | **0.75 (1.30%)** | Matches one regulation football pitch (~0.71 ha) |
| 5. Asphalt Road (`asphalt`) | **1.000** | **1.000** | **1.000** | 2.62 | 3.55 | **4.04 (7.05%)** | Continuous campus carriageway network restored |
| 6. Concrete / Plaza (`concrete`) | 0.987 | **0.995** | **0.991** | 5.15 | 4.22 | **3.49 (6.09%)** | Warm-orange plaza paving separated from tracks |
| 7. Building Roof (`building`) | **0.997** | 0.927 | 0.961 | 2.55 | 3.89 | **4.44 (7.75%)** | Terracotta & dark flat roofs recovered (+74%) |
| 8. Red Rubber Track (`red_track`) | **0.991** | **0.990** | **0.990** | 5.64 | 2.68 | **2.17 (3.78%)** | **-61.5% false-positive reduction** vs. baseline |
| 9. Sparse / Dry Veg (`sparse_veg`) | 0.775 | **0.983** | 0.867 | 0.31 | 0.90 | **0.90 (1.57%)** | Preserved by fine-scale 9×9 HSI branch |
| 10. Cast Shadow (`shadow`) | **1.000** | **1.000** | **1.000** | 0.00 | 1.43 | **1.74 (3.04%)** | Full 10th-class mapping unlocked |

### Training & Inference Engineering Benchmark (RTX 4060 Laptop GPU, 6.57 M px)

| Pipeline | Decoupled? | Train Time | Full-Scene Infer Time | Intermediate Disk I/O | 56-ROI OA |
|---|---|---:|---:|---:|---:|
| Legacy `step24_final.py` (`RF+XGB+2D-CNN`) | No (retrains every run) | coupled | 228.1 s | ~500 MB (`prob_full_*.npy`) | 92.41% |
| New `bnuz_hsi` (`e5_legacy`, identical models) | **Yes** (`work/models/`) | **45.61 s** | **157.25 s (1.45× faster)** | **0 MB** | 92.41% |
| **New `bnuz_hsi` (`champion_v3`, 29² CNN + GAT + DINOv3-RF)** | **Yes** (`work/models/`) | **141.03 s** | **173.65 s (-54.5 s vs. old!)** | **0 MB** | **97.43%** |

<details>
<summary><b>🔬 Summary of Key Ablation Studies & Honest Negative Findings (E1–E9)</b></summary>

- **E1 (Cross-Strip Radiometric Normalisation — Negative Ablation)**: Overlap PIF gain scaling reduced inter-strip overlap RMSE by up to **-30.6%**, yet degraded LORO OA by **-2.66% to -5.23%**. Physical cause: 40% side-lap overlaps fall strictly along ±15–20° off-nadir swath edges under opposing pushbroom flight headings; applying edge BRDF gain constants globally across calibrated nadir interiors biases central pixels. Disabled by default (`BNUZ_RAD_NORM=0`).
- **E2 (40 → 70 Features)**: Adding L2-normalised spectral shapes, continuum removal, narrowband derivatives, canopy self-shadow densities (`canopy_shd25/51`), and SLIC context lifted SVM `+1.46%` and RF `+3.98%`; discovered that boosting trees overfit ROI-constant `sp_*` columns (dropping `sp_*` raises XGBoost from `84.83%` to `89.47%`).
- **E4 (Weak-Label & Semi-Supervised Trap)**: Mixing physics-rule weak labels into clean ROI training collapses minority `asphalt` PA (`0.694 → 0.013`), demonstrating that curated ROI expansion (E5) dominates noisy pseudo-label pooling.
- **E9 (DINOv2 vs. DINOv3 SAT-493M)**: Aerial-pretrained DINOv3 SAT-493M beats natural-image DINOv2 by `+1.47%` (vision-only) and hits `0.98/0.99` on buildings; however, 14–16 px ViT patches smooth small `sparse_veg` patches (`0.00`), making fusion with sub-meter `MS-SSRN-SE` essential.

</details>

---

## 🖼️ Visual Gallery

<table>
  <tr>
    <td align="center" width="50%">
      <img src="figures/02_mosaic_falsecolor.png" alt="CIR False-Color Mosaic" width="100%"/>
      <br/><sub><b>False-Color CIR Composite (NIR–R–G)</b> · Input View #2 for DINOv3</sub>
    </td>
    <td align="center" width="50%">
      <img src="figures/10_confidence_map.png" alt="Ensemble Confidence Map" width="100%"/>
      <br/><sub><b><code>champion_v3</code> Prediction Confidence</b> · Calibrated Boundary Uncertainty</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="figures/03_spectral_indices.png" alt="Physical Spectral Indices" width="100%"/>
      <br/><sub><b>Diagnostic Spectral Indices</b> · NDVI / NDWI / Redness / Brightness</sub>
    </td>
    <td align="center" width="50%">
      <img src="figures/05_rubber_vs_tile.png" alt="Rubber Track vs Red-Tile Roof Spectra" width="100%"/>
      <br/><sub><b>Physical Separability</b> · Red Rubber Track vs. Terracotta Roof (JM = 1.41)</sub>
    </td>
  </tr>
</table>

---

## 🚀 Quick Start

### 1. Installation

This project uses [`uv`](https://github.com/astral-sh/uv) and targets **Python 3.12+** with **NVIDIA CUDA 12.6** (compatible with Driver ≥ 560; verified on RTX 4060 Laptop GPU, Driver 565.90).

```powershell
# Clone repository
git clone https://github.com/airyuanshen/bnuz-hsi-20261201.git
cd bnuz-hsi-20261201

# Install GPU runtime (PyTorch cu126 + XGBoost 3.0.5 CUDA 12.5 + CatBoost + timm + tqdm)
uv venv --python 3.12
uv pip install -r requirements-gpu.txt

# Verify GPU devices, model bundles, and environment (zero warnings)
uv run python main.py info
```

> **CPU-only fallback**: Install `requirements.txt` or set `BNUZ_DEVICE=cpu` before running any command.

### 2. Data Preparation (First Run Only)

Place the 6 orthorectified Headwall ENVI BSQ strips (`raw_*_rd_rf_or` + `.hdr`) in `data/HSI/` (or point `BNUZ_HSI_DATA` to your data directory), then run the preprocessing stages:

```powershell
uv run python main.py qa                                  # Per-strip radiometric & bad-band QA
uv run python main.py mosaic                              # 6-strip distance-priority 245-band mosaic
uv run python main.py features                            # 70-dim spectral/texture/SLIC feature stack
uv run python main.py dataset                             # Verified 56-ROI (10-class) dataset
uv run python main.py extract-dino --backbone dinov3_sat  # Dense DINOv3 SAT-493M PCA cube (~17s GPU)
```

### 3. Decoupled Training, High-Throughput Inference & Benchmarking

```powershell
# Train once and persist a reusable model bundle (live tqdm epoch/loss bars)
uv run python main.py train --preset champion_v3 --bundle champion_v3

# Run optimised full-scene inference directly from the bundle (live Mpx/s ETA bar -> out/)
uv run python main.py infer --bundle champion_v3

# Reproduce the full 19-model & 18-ensemble LORO leaderboard + Far>29m spatial audit
uv run python main.py benchmark
```

**Available Model Presets (`--preset`)**:

| Preset | Ensemble Members | External VFM Needed? | 56-ROI OA / F1 | Use Case |
|---|---|---:|---:|---|
| **`champion_v3`** *(default)* | `MS-SSRN-SE` + `Superpixel-GAT` + `HSI+DINOv3-SAT RF` | Yes (`dinov3_sat`) | **97.43% / 0.963** | Highest accuracy across all splits |
| **`champion_hsi`** | `MS-SSRN-SE` + `Superpixel-GAT` + `RF-70d` | **No** | **95.47% / 0.946** | Pure hyperspectral, zero external weights |
| **`fast_v3`** | `2D-CNN` + `Superpixel-GAT` + `HSI+DINOv3-SAT RF` | Yes (`dinov3_sat`) | **95.68% / 0.936** | Faster 15×15 CNN inference |
| **`e5_legacy`** | `RF-70d` + `XGB-noSP-GPU` + `2D-CNN` | **No** | 92.41% / 0.904 | Reference baseline for speed benchmarking |

---

## 📁 Repository Structure

```text
bnuz-hsi-20261201/
├── main.py                       # Unified CLI entrypoint
├── README.md                     # English documentation (this file)
├── README_zh.md                  # Simplified Chinese documentation
├── src/
│   ├── bnuz_hsi/                 # Modular production package
│   │   ├── config.py             # Paths, 10-class ontology, colour palette, grid spec
│   │   ├── device.py             # Auto GPU/CPU management, Windows VC++ preload, zero-warning guards
│   │   ├── progress.py           # Low-overhead tqdm progress bars with graceful fallback
│   │   ├── cli.py                # Subcommands & champion ensemble presets
│   │   ├── data/                 # envi.py, qa.py, mosaic.py, features.py, dataset.py, graph.py, dino.py
│   │   ├── models/               # networks.py (CNN1D/2D, MS-SSRN-SE, ResMLP, Superpixel-GAT), tabular.py, ensemble.py
│   │   ├── engine/               # trainer.py (bundle persistence), predictor.py (streaming GPU engine), evaluator.py
│   │   └── benchmarks/           # leaderboard.py (unified E10 LORO + Far>29m spatial audit)
│   └── legacy/                   # Archived step1_*.py ~ step32_*.py exploration scripts
├── docs/
│   ├── EXPERIMENTS_LOG.md        # Complete E0–E10 ablation tables & physical analysis
│   └── briefing_hsi_campus.md    # Hyperspectral background & spectral physics notes
├── figures/                      # Publication figures & confusion matrices
├── results/                      # Archived JSON metrics (incl. e10_leaderboard.json & stats.json)
├── PROJECT_GUIDE.md              # Beginner-friendly handbook with Mermaid diagrams (Chinese)
├── PROJECT_STATUS.md             # Engineering architecture, GPU setup & profiling report (Chinese)
├── requirements.txt              # General dependencies
└── requirements-gpu.txt          # Pinned NVIDIA CUDA 12.6 GPU stack
```

---

## 📚 Documentation & Resources

- **Chinese README**: [`README_zh.md`](README_zh.md)
- **Beginner-Friendly Handbook (Chinese)**: [`PROJECT_GUIDE.md`](PROJECT_GUIDE.md)
- **Full E0–E10 Experimental Log (Chinese)**: [`docs/EXPERIMENTS_LOG.md`](docs/EXPERIMENTS_LOG.md)
- **Engineering, GPU Adaptation & Profiling Report (Chinese)**: [`PROJECT_STATUS.md`](PROJECT_STATUS.md)
- **Legacy Exploration Scripts Guide**: [`src/legacy/README.md`](src/legacy/README.md)
- **Original Self-Contained Interactive Report**: [`index.html`](index.html)

---

## ⚠️ Limitations & Future Directions

1. **Visual Reference Ground Truth**: No field spectrometer or ground-quadrat survey was available; all accuracies are evaluated against 56 visually and spectrally verified ROIs (strengthened by our `Far > 29m` spatial isolation audit).
2. **Residual Terracotta Roof Ambiguity**: Although `red_track` over-mapping dropped by **-61.5%** (`5.64 → 2.17 ha`), independent visual QA shows minor residual track patches on a few weathered red-tile roofs in the northeast and mid-west building complexes. Integrating sub-meter **UAV LiDAR / photogrammetric DSM** elevation would cleanly separate elevated roofs from ground-level tracks and further lift `grass` vs. `tree` recall.
3. **Cross-Track BRDF Correction**: Future radiometric harmonisation across opposing pushbroom flight lines should model view-zenith-angle dependent across-track BRDF curves rather than strip-wide scalar gains.

---

## 📝 Citation & References

If you find this codebase, evaluation protocol, or tri-paradigm UAV HSI architecture useful in your research or coursework, please consider citing:

```bibtex
@misc{bnuz_hsi_2026,
  title        = {Tri-Paradigm UAV Hyperspectral Land-Cover Mapping: Multi-Scale Residual Attention, Superpixel Graph Attention, and DINOv3 SAT-493M Cross-Modal Fusion},
  author       = {BNU Zhuhai UAV Hyperspectral Mapping Project},
  year         = {2026},
  howpublished = {\url{https://github.com/airyuanshen/bnuz-hsi-20261201}}
}
```

### Key References
- **Spectral Indices & Physics**: Guyot & Baret (1988) *REIP*; Gitelson & Merzlyak (1994) *NDRE*; McFeeters (1996) *NDWI*; Merzlyak et al. (1999) *PSRI*.
- **Hyperspectral & Tabular Baselines**: Melgani & Bruzzone (2004) *Spectral SVM (TGRS)*; Hu et al. (2015) *Deep 1D-CNN for HSI*; Jiang et al. (2018) *SuperPCA (TGRS)*; Chen & Guestrin (2016) *XGBoost*; Prokhorenkova et al. (2018) *CatBoost*.
- **Graph & Visual Foundation Models**: Veličković et al. (2018) *Graph Attention Networks (ICLR)*; Hu et al. (2018) *Squeeze-and-Excitation Networks (CVPR)*; Oquab et al. (2024) *DINOv2 (TMLR)*; Siméoni et al. (2025) *DINOv3 & SAT-493M*.

---

## 📄 License

This codebase is released under the [MIT License](LICENSE). Raw UAV hyperspectral strips belong to the original course/data provider and are not redistributed in this repository.
