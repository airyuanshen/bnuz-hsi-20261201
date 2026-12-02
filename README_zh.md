<div align="center">

# 三范式无人机高光谱校园地物分类与高吞吐制图框架
### 北师大珠海校区 · 亚米级高光谱多尺度注意力、超像素图网络与 DINOv3 航拍大模型跨模态融合

[English](README.md) | **简体中文**

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white" height="22" alt="Python"/></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.14%20(CUDA%2012.6)-EE4C2C?logo=pytorch&logoColor=white" height="22" alt="PyTorch"/></a>
  <a href="#核心评测榜单"><img src="https://img.shields.io/badge/56--ROI%20LORO%20OA-97.43%25-2EA44F" height="22" alt="56-ROI LORO OA"/></a>
  <a href="#核心评测榜单"><img src="https://img.shields.io/badge/39--ROI%20LORO%20OA-98.01%25-1F6FEB" height="22" alt="39-ROI LORO OA"/></a>
  <a href="#核心评测榜单"><img src="https://img.shields.io/badge/Far%3E29m%20%E5%AE%A1%E8%AE%A1-96.70%25-8957E5" height="22" alt="空间隔离审计"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" height="22" alt="MIT 许可证"/></a>
</p>

[**✨ 核心亮点**](#-项目简介与核心亮点) •
[**🏗️ 架构设计**](#-整体框架架构) •
[**📊 实验结果**](#-定量实验结果) •
[**🖼️ 视觉图廊**](#%EF%B8%8F-可视化图廊) •
[**🚀 快速开始**](#-快速开始) •
[**📚 文档导航**](#-文档与延伸资源) •
[**📝 引用文献**](#-引用与参考文献)

<br/>

<table>
  <tr>
    <td align="center" width="50%">
      <img src="figures/01_mosaic_truecolor.png" alt="无人机高光谱真彩色镶嵌影像" width="100%"/>
      <br/>
      <sub><b>(a) 0.364 m 无人机高光谱全校园真彩色镶嵌图</b><br/>Headwall Nano-Hyperspec · 245 有效波段（422–964 nm）· 57.25 公顷</sub>
    </td>
    <td align="center" width="50%">
      <img src="figures/09_classification_map.png" alt="champion_v3 10 类土地覆盖分类图" width="100%"/>
      <br/>
      <sub><b>(b) <code>champion_v3</code> 10 类土地覆盖分类成品图（LORO OA 97.43%）</b><br/>MS-SSRN-SE + Superpixel-GAT（38 ms）+ HSI &amp; DINOv3 SAT-493M 随机森林</sub>
    </td>
  </tr>
</table>

</div>

---

## 🔥 最新动态与里程碑

- **`[2026-12-02] v3.0 — 模块化工程重构与三范式总冠军（OA 97.43%）`**：
  - 彻底告别扁平杂乱的 `step1_...step32_...` 命名，重构为规范、训练与推理解耦的 Python 工程包 [`src/bnuz_hsi/`](src/bnuz_hsi/)，配备统一命令行入口 [`main.py`](main.py) 与低开销 `tqdm` 实时进度条。
  - 在严格零泄漏评测下横向基准测试了 **19 个主流与前沿单模型**（涵盖多尺度残差注意力网络 `MS-SSRN-SE`、81,270 节点超像素图注意力网络 `Superpixel-GAT`、`CatBoost-GPU`、`DINOv2` 与航拍预训练大模型 `DINOv3 SAT-493M`）。
  - 正式部署 **`champion_v3`** 总冠军集成，将 56-ROI 全 10 类 LORO 精度推至 **97.43%（κ = 0.969, Macro-F1 = 0.963）**、原 39-ROI 基准推至 **98.01%（较初始基线 +9.72%）**、严格空间隔离 `Far > 29m` 审计集达 **96.70%**；同时单卡笔记本 RTX 4060 全图 657 万像元推理压缩至 **173.65 秒**。
- **`[2026-12-02] v2.0 — 70 维物理感知特征与全 10 类 56-ROI 评测（OA 92.41%）`**：
  - 将特征体系由 40 维升级至 70 维（L2 亮度不变谱形、连续统去除、窄带一阶导数、冠层自阴影密度与 SLIC 超像素上下文），并通过视觉+光谱双重核验将 ROI 扩充至 56 块，首次实现全部 10 类完整覆盖（补齐 `sparse_veg` 与 `shadow`）。
- **`[2026-12-01] v1.0 — 初始基线与自包含汇报页（OA 88.29%）`**：
  - 完成 6 条 ENVI 航带完整性核验、距离优先最近邻去接缝镶嵌、40 维基线 LORO 评测及单文件自包含交互汇报页 [`index.html`](index.html)。

---

## ✨ 项目简介与核心亮点

亚米级无人机高光谱遥感影像（HSI）同时具备材质级精细光谱分辨能力（400–1000 nm，272 波段）与亚米级空间几何细节（0.364 m GSD）。但在**缺乏地面实测样方真值**的复杂校园/城市环境下，逐像元精准制图面临四大核心挑战：**空间自相关泄漏**、**光照与建筑阴影干扰**、**常绿乔木与强灌溉草坪光谱高度重叠**，以及**红瓦屋顶/暖橙广场砖与红色塑胶跑道严重混淆**。

本仓库面向**北京师范大学珠海校区（有效制图面积 57.25 公顷，657 万像元）** Headwall **Nano-Hyperspec** 航拍数据，提供一套完整可复现的 **10 类地物精细分类科研与工程框架**：

1. **三范式跨模态正交互补（`champion_v3`）**：融合三大完全不同技术路线的模型——**双尺度光谱-空间残差注意力网络（`MS-SSRN-SE`，9×9 + 29×29）**、**纯 PyTorch 81,270 节点超像素图注意力网络（`Superpixel-GAT`，全图前向 38.4 ms）**，以及**融合 70 维高光谱与 40 维 0.6 m 航拍预训练大模型 `DINOv3 SAT-493M` 的跨模态随机森林**，在精度与稳健性上全面碾压任何单一范式。
2. **零泄漏评测与严格 `Far > 29m` 空间隔离审计**：全部模型均在严格**56 折留一 ROI 交叉验证（LORO）**下完成折外评估，同步汇报与 E0 同分母的原 39-ROI 成绩，并额外剔除全部 14 对间距小于 80 像元（29.1 m）的同类近邻 ROI，在完全孤立的 `Far > 29m` 子集上再次验证泛化真实性。
3. **完整保留并物理剖析负面消融实验**：不仅展示提分方案，更如实记录并物理解构了被实验证伪的假设——包括跨航带全局 PIF 归一化引发的**大视场角边缘 BRDF 外推畸变（E1）**，以及物理规则弱标注混入导致的**少数类 `asphalt` 召回崩盘（E4）**。
4. **训练/推理解耦的高吞吐 GPU 引擎**：通过**持久化模型包（`work/models/`）**、**有效像元掩码（跳过 34.3% NoData 空背景）**、**单次共享流式表格读盘**、**GPU 零拷贝 `Tensor.unfold` + AMP 混合精度**、**零中间概率落盘**以及低开销 **`tqdm` 实时进度条**，大幅削减计算与磁盘开销。

---

## 🏗️ 整体框架架构

```mermaid
flowchart LR
    subgraph S1["1. 数据与物理特征层 (bnuz_hsi/data)"]
        A["6 条 ENVI BSQ 航带\n272 波段 · 11 GB"] --> B["距离优先镶嵌拼接\n245 有效波段 (422–964 nm)\n2318×2836 @ 0.364 m"]
        B --> C["70 维物理与空间特征栈\n光谱指数 · PCA · L2 谱形\n冠层自阴影 · SLIC 上下文"]
        B --> D["DINOv3 SAT-493M 视觉大模型\nRGB + CIR 双视角重叠滑窗\n40 维密集 PCA 特征立方体"]
        C --> E["全图超像素邻接图 (graph.py)\n81,270 节点 · 214,402 有向边"]
    end

    subgraph S2["2. 三范式互补学习器 (bnuz_hsi/models)"]
        C --> M1["MS-SSRN-SE (GPU, 权重 0.40)\n9×9 精细细节 + 29×29 冠层宏观\nSE 通道注意力残差网络"]
        E --> M2["Superpixel-GAT (GPU, 权重 0.30)\n3 跳光谱亲和加权图注意力\n全图单次前向仅 38.4 ms"]
        C --> M3["跨模态随机森林 (权重 0.30)\n70 维高光谱 + 40 维 DINOv3\n航拍预训练语义融合"]
        D --> M3
    end

    subgraph S3["3. 高吞吐流式推理与制图导出 (bnuz_hsi/engine)"]
        M1 --> F["内存流式加权概率融合\n跳过 34.3% NoData 无效背景\n零中间概率磁盘落盘"]
        M2 --> F
        M3 --> F
        F --> G["超像素置信度加权\n空间一致性平滑"]
        G --> H["标准遥感成品 (out/)\nENVI · GeoTIFF · PNG · stats.json"]
    end
```

---

## 📊 定量实验结果

### 核心评测榜单

全部 19 个单模型与多家族集成均在完全一致的零泄漏划分下进行折外评估（**加粗**为同组最优）。完整逐模型 JSON 指标归档于 [`results/e10_leaderboard.json`](results/e10_leaderboard.json)。

| 模型类别 | 模型 / 集成方案 | 56-ROI（10 类）OA / κ / F1 | 原 39-ROI OA / κ | **严格隔离 `Far > 29m` OA / F1** | 核心点评 |
|---|---|---:|---:|---:|---|
| *原始基线* | `RBF SVM`（E0，40 维） | — | 88.29% / 0.852 | — | 初始基线最高 |
| *传统机器学习* | `XGBoost-GPU`（去 SP 62 维） | 88.64% / 0.862 / 0.827 | 89.61% / 0.869 | 86.62% / 0.776 | 去掉 `sp_*` 解除树模型过拟合 |
| *传统机器学习* | `CatBoost-GPU`（70 维 / 62 维） | 87.27% / 0.845 / 0.775 | 90.34% / 0.878 | 84.06% / 0.712 | 原 39-ROI 优于 XGBoost；对称树架构 |
| *传统机器学习* | `Random Forest`（70 维） | 90.88% / 0.889 / 0.876 | 90.83% / 0.884 | 90.33% / 0.865 | 最强传统表格模型 |
| *深度高光谱* | `1D-CNN`（245 波段 + 一阶导） | 86.32% / 0.835 / 0.797 | 87.74% / 0.847 | 84.77% / 0.756 | 纯光谱深度学习基线 |
| *深度高光谱* | `Hybrid-CNN`（1D + 2D） | 90.53% / 0.885 / 0.868 | 91.46% / 0.892 | 87.96% / 0.822 | 光谱-空间双分支融合 |
| *深度高光谱* | `2D-CNN`（15×15×12 通道） | 91.57% / 0.897 / 0.884 | 92.15% / 0.901 | 89.07% / 0.872 | 轻量高效空间块网络 |
| *深度高光谱* | **`MS-SSRN-SE`（9×9 + 29×29）** | **92.97%** / **0.915** / **0.911** | 93.02% / 0.912 | **90.78%** / **0.895** | **全榜单模型第一（56-ROI 与隔离集）** |
| *图神经网络* | **`Superpixel-GAT`（8.1 万节点）** | 90.66% / 0.886 / 0.803 | **94.34%** / **0.928** | 88.09% / 0.725 | **原 39-ROI 单模型第一 · 全图 38 ms** |
| *纯视觉大模型* | `DINOv2`（RGB+CIR，零高光谱） | 87.43% / 0.848 / 0.784 | 90.61% / 0.882 | 83.14% / 0.715 | 自然图像预训练 ViT-B/14 |
| *纯视觉大模型* | `DINOv3 SAT-493M`（RGB+CIR，零高光谱） | 88.82% / 0.865 / 0.802 | 92.08% / 0.901 | 85.05% / 0.739 | **航拍预训练领先 DINOv2 +1.47%** |
| *跨模态融合* | `HSI + DINOv3-SAT MLP` | 89.23% / 0.870 / 0.813 | 91.98% / 0.900 | 85.99% / 0.750 | 建筑屋顶 `0.98/0.99`，水泥 `0.94/0.96` |
| *跨模态融合* | `HSI + DINOv2 RF` | 90.35% / 0.882 / 0.813 | 93.00% / 0.911 | 87.66% / 0.787 | 红跑道 UA `1.00`，乔木 `0.92/0.88` |
| *历史集成（E5）* | `e5_legacy`（`RF+XGB+2D-CNN`） | 92.41% / 0.908 / 0.904 | 92.49% / 0.905 | 90.42% / 0.890 | 上一代部署冠军 |
| *纯高光谱冠军* | `champion_hsi`（`MS-SSRN+GAT+RF`） | 95.47% / 0.945 / 0.946 | 95.80% / 0.947 | 94.18% / 0.935 | **零外部模型依赖的最强纯高光谱方案** |
| *轻量极速版* | `fast_v3`（`2D-CNN+GAT+DINOv3-RF`） | 95.68% / 0.947 / 0.936 | 96.41% / 0.954 | 94.46% / 0.923 | 15×15 轻量 CNN + 航拍大模型 |
| ***★ 总冠军（v3）*** | **`champion_v3`（`MS-SSRN+GAT+DINOv3-RF`）** | **97.43% / 0.969 / 0.963** | **98.01% / 0.975** | **96.70% / 0.955** | **★ 默认生产部署（较 E0 +9.72%）** |

### 全 10 类逐类精度与校园物理面积演进（总有效面积 57.25 公顷）

| 地物类别 | PA（召回率） | UA（精确率） | F1 | E0 基线面积 (ha) | E6 面积 (ha) | **`champion_v3` 面积 (ha / 占比)** | 物理常识体检 |
|---|---:|---:|---:|---:|---:|---:|---|
| 1. 水体（`water`） | **1.000** | **1.000** | **1.000** | 4.97 | 4.21 | **4.18 (7.30%)** | 彻底剥离原先混入水体的建筑深阴影 |
| 2. 乔木/林地（`tree`） | **0.997** | 0.935 | 0.965 | 28.81 | 30.27 | **26.08 (45.55%)** | 29×29 冠层尺度更清晰剥离林缘与开阔草坪 |
| 3. 草坪与低矮植被（`grass`） | **0.762** | **0.988** | **0.860** | 5.68 | 5.45 | **9.48 (16.56%)** | 最大突破之一：PA 0.41 → 0.76，精确率飙至 98.8% |
| 4. 人工草皮（`art_turf`） | **1.000** | **0.997** | **0.999** | 1.53 | 0.65 | **0.75 (1.30%)** | 严丝合缝匹配 1 块标准 11 人制足球场（~0.71 ha） |
| 5. 沥青路面（`asphalt`） | **1.000** | **1.000** | **1.000** | 2.62 | 3.55 | **4.04 (7.05%)** | 校园主干道路网连续性完整恢复 |
| 6. 水泥铺装/广场（`concrete`） | 0.987 | **0.995** | **0.991** | 5.15 | 4.22 | **3.49 (6.09%)** | 图书馆前暖橙广场砖精准归位 |
| 7. 建筑屋顶（`building`） | **0.997** | 0.927 | 0.961 | 2.55 | 3.89 | **4.44 (7.75%)** | 找回大量红瓦坡屋顶与褐灰平屋顶（+74%） |
| 8. 红色塑胶跑道（`red_track`） | **0.991** | **0.990** | **0.990** | 5.64 | 2.68 | **2.17 (3.78%)** | **较基线虚高面积狂降 -61.5%** |
| 9. 稀疏/枯黄植被（`sparse_veg`） | 0.775 | **0.983** | 0.867 | 0.31 | 0.90 | **0.90 (1.57%)** | 由 9×9 亚米高光谱分支精准保住 |
| 10. 阴影（`shadow`） | **1.000** | **1.000** | **1.000** | 0.00 | 1.43 | **1.74 (3.04%)** | 完整解锁第 10 类独立制图 |

### 训练与推理工程加速实测（单卡 RTX 4060 Laptop GPU，全图 657 万像元）

| 流水线版本 | 训练/推理解耦 | 单次训练耗时 | 全图纯推理耗时 | 中间概率磁盘写入 | 56-ROI OA |
|---|---|---:|---:|---:|---:|
| 旧版耦合脚本 `step24_final.py`（`RF+XGB+2D-CNN`） | 否（每次重训） | 耦合在内 | 228.1 s | ~500 MB（`prob_full_*.npy`） | 92.41% |
| 新版 `bnuz_hsi`（`e5_legacy`，同模型对照） | **是**（`work/models/`） | **45.61 s** | **157.25 s（提速 1.45×）** | **0 MB** | 92.41% |
| **新版 `bnuz_hsi`（`champion_v3`，29² CNN + GAT + DINOv3-RF）** | **是**（`work/models/`） | **141.03 s** | **173.65 s（比旧弱模型还快 54.5 s！）** | **0 MB** | **97.43%** |

<details>
<summary><b>🔬 关键消融实验与诚实负面发现摘要（E1–E9）</b></summary>

- **E1（跨航带辐射归一化 — 重要负面消融）**：40% 旁向重叠区 PIF 纯增益对齐虽使重叠区 RMSE 最高骤降 **-30.6%**，却导致 LORO 精度反降 **-2.66% 至 -5.23%**。物理归因：推扫航带的重叠区全部落在往返蛇形飞行的 ±15°–20° 大视场角边缘，前/后向散射 BRDF 差异测出的增益若作为全局常数外推至定标正常的航带中央近天底区，会人为拉偏主画面。默认关闭（`BNUZ_RAD_NORM=0`）。
- **E2（40 维 → 70 维特征升级）**：引入 L2 归一化谱形、连续统去除、窄带导数、冠层自阴影密度（`canopy_shd25/51`）与 SLIC 上下文后，SVM 提升 `+1.46%`、RF 提升 `+3.98%`；同时诊断出梯度提升树易对 ROI 常量化的 `sp_*` 列过拟合（剔除 `sp_*` 后 XGBoost 由 `84.83%` 跃升至 `89.47%`）。
- **E4（弱标注与半监督陷阱）**：向高纯度 ROI 混入物理规则伪标签会因规则边界与人工语义错位导致少数类 `asphalt` 召回崩塌（`0.694 → 0.013`），证明视觉+光谱双重核验 ROI 扩充（E5）才是正途。
- **E9（DINOv2 vs DINOv3 SAT-493M）**：0.6 m 航拍预训练的 DINOv3 SAT-493M 纯视觉即领先自然图像 DINOv2 `+1.47%`，建筑屋顶达 `0.98/0.99`；但 14–16 像元 Patch 会平滑极细碎的 `sparse_veg`（0.00），因此与亚米级多尺度 `MS-SSRN-SE` 互补融合至关重要。

</details>

---

## 🖼️ 可视化图廊

<table>
  <tr>
    <td align="center" width="50%">
      <img src="figures/02_mosaic_falsecolor.png" alt="近红外假彩色镶嵌图" width="100%"/>
      <br/><sub><b>近红外标准假彩色合成（CIR：NIR–R–G）</b> · DINOv3 双视角输入之二</sub>
    </td>
    <td align="center" width="50%">
      <img src="figures/10_confidence_map.png" alt="三范式集成置信度热图" width="100%"/>
      <br/><sub><b><code>champion_v3</code> 全图置信度热图</b> · 清晰刻画地物边界不确定性</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="figures/03_spectral_indices.png" alt="核心物理光谱指数图" width="100%"/>
      <br/><sub><b>核心诊断光谱指数</b> · NDVI / NDWI / 红度 / 亮度空间分布</sub>
    </td>
    <td align="center" width="50%">
      <img src="figures/05_rubber_vs_tile.png" alt="红色塑胶跑道与红瓦屋顶光谱对比" width="100%"/>
      <br/><sub><b>物理可分性专题</b> · 红色塑胶跑道 vs 红瓦屋顶谱形对比（JM = 1.41）</sub>
    </td>
  </tr>
</table>

---

## 🚀 快速开始

### 1. 环境安装

本项目采用 [`uv`](https://github.com/astral-sh/uv) 管理依赖，面向 **Python 3.12+** 与 **NVIDIA CUDA 12.6**（适配驱动 ≥ 560，已在 RTX 4060 Laptop GPU / 驱动 565.90 实测零警告通过）。

```powershell
# 克隆仓库
git clone https://github.com/airyuanshen/bnuz-hsi-20261201.git
cd bnuz-hsi-20261201

# 安装 GPU 运行时（PyTorch cu126 + XGBoost 3.0.5 CUDA 12.5 + CatBoost + timm + tqdm）
uv venv --python 3.12
uv pip install -r requirements-gpu.txt

# 核查 GPU 设备、持久化模型包与环境状态（零警告输出）
uv run python main.py info
```

> **纯 CPU 运行**：安装 `requirements.txt`，或在运行前设置环境变量 `$env:BNUZ_DEVICE = "cpu"` 即可无缝回退 CPU。

### 2. 数据准备与预处理（首次运行执行一次）

将 6 条正射校正后的 Headwall ENVI BSQ 航带（`raw_*_rd_rf_or` 及 `.hdr`）放入 `data/HSI/`（或通过 `BNUZ_HSI_DATA` 指定路径），依次运行预处理流水线：

```powershell
uv run python main.py qa                                  # 逐航带辐射质检与坏波段扫描
uv run python main.py mosaic                              # 6 航带距离优先 245 波段全校镶嵌
uv run python main.py features                            # 构建 70 维光谱/纹理/SLIC 特征栈
uv run python main.py dataset                             # 构建视觉+光谱核验 56-ROI（10 类）数据集
uv run python main.py extract-dino --backbone dinov3_sat  # 提取 DINOv3 SAT-493M 密集 PCA 立方体（GPU ~17s）
```

### 3. 解耦训练、高速全图推理与榜单复现

```powershell
# 训练一次并打包持久化模型包（实时显示 Epoch / loss / lr 进度条）
uv run python main.py train --preset champion_v3 --bundle champion_v3

# 直接热加载模型包执行全图推理与 GIS 制图（实时显示有效 Mpx/s 与 ETA -> out/）
uv run python main.py infer --bundle champion_v3

# 复现 19 单模型 + 18 集成完整 LORO 排行榜及 Far>29m 空间隔离审计
uv run python main.py benchmark
```

**内置模型预设选型（`--preset`）**：

| 预设名 | 集成成员 | 是否需要外部大模型 | 56-ROI OA / F1 | 适用场景 |
|---|---|---:|---:|---|
| **`champion_v3`** *(默认)* | `MS-SSRN-SE` + `Superpixel-GAT` + `HSI+DINOv3-SAT RF` | 需要（`dinov3_sat`） | **97.43% / 0.963** | 全部基准最高精度 |
| **`champion_hsi`** | `MS-SSRN-SE` + `Superpixel-GAT` + `RF-70d` | **不需要** | **95.47% / 0.946** | 纯高光谱部署，零外部权重依赖 |
| **`fast_v3`** | `2D-CNN` + `Superpixel-GAT` + `HSI+DINOv3-SAT RF` | 需要（`dinov3_sat`） | **95.68% / 0.936** | 更快的 15×15 轻量 CNN 推理 |
| **`e5_legacy`** | `RF-70d` + `XGB-noSP-GPU` + `2D-CNN` | **不需要** | 92.41% / 0.904 | 与旧脚本同口径速度对照基准 |

---

## 📁 仓库目录结构

```text
bnuz-hsi-20261201/
├── main.py                       # 统一命令行入口
├── README.md                     # 全英文说明文档
├── README_zh.md                  # 全中文说明文档（本文件）
├── src/
│   ├── bnuz_hsi/                 # 重构后的模块化生产工程包
│   │   ├── config.py             # 路径、10 类地物体系、色表与网格规范
│   │   ├── device.py             # 自动 GPU/CPU 管理、Windows VC++ 预加载、零警告封装
│   │   ├── progress.py           # 低开销 tqdm 进度条封装（支持无依赖降级）
│   │   ├── cli.py                # 子命令解析与冠军模型预设
│   │   ├── data/                 # envi.py, qa.py, mosaic.py, features.py, dataset.py, graph.py, dino.py
│   │   ├── models/               # networks.py (CNN1D/2D, MS-SSRN-SE, ResMLP, Superpixel-GAT), tabular.py, ensemble.py
│   │   ├── engine/               # trainer.py (训练打包), predictor.py (高吞吐流式推理引擎), evaluator.py
│   │   └── benchmarks/           # leaderboard.py (E10 统一总榜与 Far>29m 空间审计)
│   └── legacy/                   # 归档的历史探索脚本（step1_*.py ~ step32_*.py）
├── docs/
│   ├── EXPERIMENTS_LOG.md        # E0–E10 完整科研级消融实验报告与物理剖析
│   └── briefing_hsi_campus.md    # 高光谱遥感背景文献与物理指数简报
├── figures/                      # 论文级分析图件、分类成图与混淆矩阵
├── results/                      # 归档 JSON 指标（含 e10_leaderboard.json 与 stats.json）
├── PROJECT_GUIDE.md              # 零基础小白完全指南（含 Mermaid 架构图）
├── PROJECT_STATUS.md             # 工程架构、GPU 适配与加速实测报告
├── requirements.txt              # 通用依赖清单
└── requirements-gpu.txt          # 锁定版本的 NVIDIA CUDA 12.6 GPU 依赖清单
```

---

## 📚 文档与延伸资源

- **全英文 README**：[`README.md`](README.md)
- **零基础小白完全指南**：[`PROJECT_GUIDE.md`](PROJECT_GUIDE.md)
- **E0–E10 完整科研级实验记录**：[`docs/EXPERIMENTS_LOG.md`](docs/EXPERIMENTS_LOG.md)
- **工程重构、GPU 适配与加速剖析**：[`PROJECT_STATUS.md`](PROJECT_STATUS.md)
- **历史探索脚本归档说明**：[`src/legacy/README.md`](src/legacy/README.md)
- **第一版单文件自包含交互汇报页**：[`index.html`](index.html)

---

## ⚠️ 局限性与未来方向

1. **目视参考真值边界**：本项目无地面实测光谱仪/样方调查数据，所有精度均以 56 块视觉+光谱双重核验 ROI 为基准（并附加了剔除 <29 m 近邻的 `Far > 29m` 空间隔离审计）。
2. **局部老化红瓦残余渗漏**：尽管红色塑胶跑道虚高面积已较基线大幅压降 **-61.5%**（`5.64 → 2.17 ha`），独立视觉审图显示东北与中西部少数老化红瓦屋顶仍存在零星跑道误判斑块；后续融合亚米级 **无人机 LiDAR / 摄影测量 DSM 高程信息** 即可从物理高度上彻底隔离离地屋顶与地面跑道，并进一步拉升草坪与乔木区分度。
3. **跨轨视角 BRDF 精细校正**：未来若需彻底消除往返推扫航带间的轻微接缝，应建立随观测天顶角连续变化的逐列跨轨 BRDF 校正模型，而非整条航带常系数缩放。

---

## 📝 引用与参考文献

如果本项目的代码框架、严格 LORO 评测协议或三范式无人机高光谱架构对您的研究或课程作业有所帮助，欢迎按如下格式引用：

```bibtex
@misc{bnuz_hsi_2026,
  title        = {Tri-Paradigm UAV Hyperspectral Land-Cover Mapping: Multi-Scale Residual Attention, Superpixel Graph Attention, and DINOv3 SAT-493M Cross-Modal Fusion},
  author       = {BNU Zhuhai UAV Hyperspectral Mapping Project},
  year         = {2026},
  howpublished = {\url{https://github.com/airyuanshen/bnuz-hsi-20261201}}
}
```

### 核心参考文献
- **光谱指数与遥感物理**：Guyot & Baret (1988) *REIP*；Gitelson & Merzlyak (1994) *NDRE*；McFeeters (1996) *NDWI*；Merzlyak et al. (1999) *PSRI*。
- **高光谱与表格基线模型**：Melgani & Bruzzone (2004) *Spectral SVM (TGRS)*；Hu et al. (2015) *Deep 1D-CNN for HSI*；Jiang et al. (2018) *SuperPCA (TGRS)*；Chen & Guestrin (2016) *XGBoost*；Prokhorenkova et al. (2018) *CatBoost*。
- **图神经网络与视觉大模型**：Veličković et al. (2018) *Graph Attention Networks (ICLR)*；Hu et al. (2018) *Squeeze-and-Excitation Networks (CVPR)*；Oquab et al. (2024) *DINOv2 (TMLR)*；Siméoni et al. (2025) *DINOv3 & SAT-493M*。

---

## 📄 开源许可

本仓库代码基于 [MIT License](LICENSE) 开源发布。原始无人机高光谱航带数据版权归属原课程与数据提供方，不在本仓库内分发。
