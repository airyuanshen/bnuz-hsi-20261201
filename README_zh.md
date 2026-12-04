<div align="center">

# 🛰️ 北师大珠海校园无人机高光谱地物分类

**v5 · 0.364 m 校园制图、冠层高度与高光谱红边融合**

[English](README.md) · 简体中文

[![发布版本 v5](https://img.shields.io/badge/release-v5.0.0-087F73?style=flat-square)](VERSION)
[![56-ROI OA 99.38%](https://img.shields.io/badge/56--ROI%20OA-99.38%25-16865C?style=flat-square)](#配对评测)
[![Far OA 99.36%](https://img.shields.io/badge/Far%20%3E%2029%20m-99.36%25-266B9C?style=flat-square)](#配对评测)
[![本地 CPU 复现](https://img.shields.io/badge/demo-CPU%20%2B%20offline-405A70?style=flat-square)](#快速开始)
[![MIT 代码许可](https://img.shields.io/badge/code-MIT-5F6473?style=flat-square)](LICENSE)

[快速开始](#快速开始) · [配对评测](#配对评测) · [制图流程](#制图流程) · [发布说明](docs/V5_RELEASE.md)

<img src="figures/v5_comparison.webp" width="100%" alt="北师大珠海校园 v4 分类图、v5 分类图及乔木改草坪和屋顶改稀疏植被的实测对照">

</div>

六条无人机高光谱航带覆盖北师大珠海校区，生成十类校园地物图。v5 将冠层高度与可见光至近红外红边特征结合，修正草坪与低置信度屋顶预测。包内校园示例和折外回放可用本地 CPU 复现。

## 配对评测

**25,956 个标注像元 · 56 个留一 ROI 折 · 10 类地物**

| 方案 | 56-ROI OA | Macro-F1 | 稀疏植被 F1 | Far > 29 m OA |
| :-- | --: | --: | --: | --: |
| `champion_v3` 同批复算 | 97.04% | 0.956 | 0.845 | 96.21% |
| v4 冠层高度融合 | 98.72% | 0.975 | 0.845 | 98.47% |
| **v5 冠层高度与红边融合** | **99.38%** | **0.988** | **0.946** | **99.36%** |

相对 v4，v5 纠正 **186** 个像元，新增误分 **14** 个。44 个空间组的增益 95% 配对区间为 **[−0.09, +2.35] 个百分点**。稀疏植被收益集中在一个 ROI，方案筛选使用了这批评测数据。更保守的 `--strict-canopy` 为 **99.33% OA**，纠正 161 个、增加 3 个误分。`Far > 29 m` 是原折外评测的空间审计子集。[完整消融](results/e24.json) · [评测口径](docs/V5_RELEASE.md)

## 快速开始

在项目根目录运行。示例栅格和评测快照已随项目提供。

```bash
python -m pip install -r requirements-canopy.txt
python main.py refine-v5 --v3-map examples/canopy/champion_v3.tif --canopy-grid examples/canopy/campus_chm_support.tif --roof-support examples/v5/roof_support.tif --output out/champion_v5.tif
python scripts/verify_v5_release.py --map out/champion_v5.tif
```

校验脚本复算三组 ROI 指标，并逐像元核对生成图与发布图。

| 文件 | 内容 |
| :-- | :-- |
| [v5 校园 GeoTIFF](results/champion_v5.tif) | 2,836 × 2,318 像元，WGS84，内置 GIS 色表 |
| [v4 冠层融合图](results/champion_v4_chm.tif) | 上一发布版，可用于对照 |
| [v3 基线 GeoTIFF](examples/canopy/champion_v3.tif) | 超算 `champion_v3` 模型包的整景输出 |
| [冠层支持栅格](examples/canopy/campus_chm_support.tif) | CHMv2 校园裁片，按 v3 网格对齐并编码为三个高度区间 |
| [VNIR 屋顶支持栅格](examples/v5/roof_support.tif) | 来自高光谱镶嵌和 v3 置信度的证据层 |
| [整景变化统计](results/champion_v5.json) | 记录整景逐类像元和改判数量 |

## 制图流程

```mermaid
flowchart LR
    A[6 条正射 ENVI 航带] --> B[245 波段反射率镶嵌]
    B --> C[70 维高光谱特征与 DINOv3-SAT 特征]
    C --> D["MS-SSRN-SE · Superpixel-GAT · 随机森林"]
    D --> E[champion_v3 分类结果]
    F[Meta/WRI CHMv2 高度] --> G[局部高度支持]
    E --> H[v5 植被修订]
    G --> H
    B --> J[VNIR 红边证据]
    J --> H
    H --> I[GeoTIFF 与变化统计]
```

<details>
<summary><strong>从原始航带构建 v3 基础分类图</strong></summary>

安装[完整依赖](requirements.txt)或按[项目指南](PROJECT_GUIDE.md)配置[原 GPU 环境](requirements-gpu.txt)。将 6 条 ENVI 航带及头文件放入 `data/HSI/`，或用 `BNUZ_HSI_DATA` 指定数据根目录。

```bash
python main.py qa
python main.py mosaic
python main.py features
python main.py dataset
python main.py extract-dino --backbone dinov3_sat
python main.py train --preset champion_v3 --bundle champion_v3
python main.py infer --bundle champion_v3
```

校园项目可以用 `scripts/prepare_v5_roof_support.py` 从 `work/cache`、`out/classification_final.tif` 和 `out/confidence_max.tif` 重建屋顶证据。随后将证据和对齐的冠层支持栅格传给 `refine-v5`。[重建说明](docs/V5_RELEASE.md)

</details>

<details>
<summary><strong>查看光谱图件与历次实验</strong></summary>

| 可见光镶嵌 | 近红外假彩色 |
| :--: | :--: |
| ![可见光镶嵌](figures/01_mosaic_truecolor.png) | ![近红外假彩色](figures/02_mosaic_falsecolor.png) |

[实验总日志](docs/EXPERIMENTS_LOG.md)记录原始基线、空谱特征、DINO 特征和集成。12 月 3 日的 [v4 变更记录](docs/V4_CHANGELOG.md)保留等权、TTA 等实验。12 月 4 日的[发布说明](docs/V4_RELEASE_20261204.md)汇总 E14 指标修正和 E15–E21 新实验。

</details>

## 数据与适用范围

CHMv2 是卫星影像估计的离地冠层高度，评测 ROI 对应源影像日期为 **2019-09-23**。整景 v5 相对 v4 改判 **70,021** 个像元，其中屋顶改稀疏植被 **24,133** 个。精度结果覆盖现有标注 ROI，整景仍需要独立核验。[数据来源与署名](examples/canopy/ATTRIBUTION.md)

项目代码使用 [MIT 许可](LICENSE)。原始无人机影像由数据提供方另行提供。
