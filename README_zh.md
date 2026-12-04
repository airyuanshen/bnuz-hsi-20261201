<div align="center">

# 🛰️ 北师大珠海校园无人机高光谱地物分类

**v4 · 0.364 m 校园制图与冠层高度融合**

[English](README.md) · 简体中文

[![发布版本 v4](https://img.shields.io/badge/release-v4--20261204-087F73?style=flat-square)](VERSION)
[![56-ROI OA 98.72%](https://img.shields.io/badge/56--ROI%20OA-98.72%25-16865C?style=flat-square)](#配对评测)
[![Far OA 98.47%](https://img.shields.io/badge/Far%20%3E%2029%20m-98.47%25-266B9C?style=flat-square)](#配对评测)
[![本地 CPU 复现](https://img.shields.io/badge/demo-CPU%20%2B%20offline-405A70?style=flat-square)](#快速开始)
[![MIT 代码许可](https://img.shields.io/badge/code-MIT-5F6473?style=flat-square)](LICENSE)

[快速开始](#快速开始) · [配对评测](#配对评测) · [制图流程](#制图流程) · [发布说明](docs/V4_RELEASE_20261204.md)

<img src="figures/v4_canopy_comparison.webp" width="100%" alt="北师大珠海校园 v3 分类图、v4 分类图和乔木与草坪改判区域的实测对照">

</div>

六条无人机高光谱航带覆盖北师大珠海校区，生成十类校园地物图。v4 在原有光谱、空间与视觉集成上加入冠层高度先验。只有半径 3 个像元的邻域都支持同一判断时，才在乔木和草坪之间改判。包内校园示例可用本地 CPU 复现。

## 配对评测

**25,956 个标注像元 · 56 个留一 ROI 折 · 10 类地物**

| 方案 | 56-ROI OA | Macro-F1 | 草坪 F1 | Far > 29 m OA |
| :-- | --: | --: | --: | --: |
| `champion_v3` 同批复算 | 97.04% | 0.956 | 0.824 | 96.21% |
| **v4 冠层融合，3 像元邻域** | **98.72%** | **0.975** | **0.971** | **98.47%** |
| 变化 | **+1.68 个百分点** | +0.018 | +0.147 | **+2.26 个百分点** |

配对评测中纠正了 **435** 个像元，新增误分为 **0**。44 个空间组的 OA 增益 95% 配对区间为 **[0.00, +5.11] 个百分点**，收益主要集中在两个草坪 ROI。v3 原发布榜为 97.43%，表中采用相同像元上的折外复算值。`Far > 29 m` 是原折外评测的空间审计子集。[完整指标](results/e21.json) · [评测口径](docs/V4_RELEASE_20261204.md#评测口径)

## 快速开始

在项目根目录运行。示例栅格和评测快照已随项目提供。

```bash
python -m pip install -r requirements-canopy.txt
python main.py refine-canopy --v3-map examples/canopy/champion_v3.tif --canopy-grid examples/canopy/campus_chm_support.tif --output out/champion_v4_chm.tif
python scripts/verify_canopy_release.py --map out/champion_v4_chm.tif
```

校验脚本复算三组 ROI 指标，并逐像元核对生成图与发布图。

| 文件 | 内容 |
| :-- | :-- |
| [v4 校园 GeoTIFF](results/champion_v4_chm.tif) | 2,836 × 2,318 像元，WGS84，内置 GIS 色表 |
| [v3 基线 GeoTIFF](examples/canopy/champion_v3.tif) | 超算 `champion_v3` 模型包的整景输出 |
| [冠层支持栅格](examples/canopy/campus_chm_support.tif) | CHMv2 校园裁片，按 v3 网格对齐并编码为三个高度区间 |
| [整景变化统计](results/champion_v4_chm.json) | 266,750 个乔木像元改为草坪，179,980 个草坪像元改为乔木 |

## 制图流程

```mermaid
flowchart LR
    A[6 条正射 ENVI 航带] --> B[245 波段反射率镶嵌]
    B --> C[70 维高光谱特征与 DINOv3-SAT 特征]
    C --> D["MS-SSRN-SE · Superpixel-GAT · 随机森林"]
    D --> E[champion_v3 分类结果]
    F[Meta/WRI CHMv2 高度] --> G[局部高度支持]
    E --> H[v4 乔木与草坪修订]
    G --> H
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

随后以 `out/classification_final.tif` 为输入执行 `refine-canopy`，高度图须对齐至同一坐标系和栅格。该命令接受米制冠层高度图，也接受随包提供的高度区间编码栅格。

</details>

<details>
<summary><strong>查看光谱图件与历次实验</strong></summary>

| 可见光镶嵌 | 近红外假彩色 |
| :--: | :--: |
| ![可见光镶嵌](figures/01_mosaic_truecolor.png) | ![近红外假彩色](figures/02_mosaic_falsecolor.png) |

[实验总日志](docs/EXPERIMENTS_LOG.md)记录原始基线、空谱特征、DINO 特征和集成。12 月 3 日的 [v4 变更记录](docs/V4_CHANGELOG.md)保留等权、TTA 等实验。12 月 4 日的[发布说明](docs/V4_RELEASE_20261204.md)汇总 E14 指标修正和 E15–E21 新实验。

</details>

## 数据与适用范围

CHMv2 是卫星影像估计的离地冠层高度，评测 ROI 对应源影像日期为 **2019-09-23**。整景候选图有 **10.34%** 的有效像元在乔木和草坪之间改判。精度结果覆盖现有标注 ROI，整幅校园图可作为后续核验的候选成果。[数据来源与署名](examples/canopy/ATTRIBUTION.md)

项目代码使用 [MIT 许可](LICENSE)。原始无人机影像由数据提供方另行提供。
