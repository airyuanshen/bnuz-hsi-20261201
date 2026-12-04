# 北师大珠海校区 UAV 高光谱项目 · 工程架构、GPU 适配与实测性能报告

> 更新时间：2026-12-02  
> 项目路径：`E:\bnuz-hsi-20261201`  
> 上游仓库：`https://github.com/airyuanshen/bnuz-hsi-20261201`（commit `ec98473`）  
> 运行环境：Windows 11 · Python 3.12.4 (`uv`) · NVIDIA GeForce RTX 4060 Laptop GPU (8 GB, Driver 565.90 / CUDA 12.7)

---

## 一、当前总体进度

1. **目录重构与模块化工程化：✅ 已完成**
   - 彻底告别扁平杂乱的 `step1_... ~ step32_...` 命名，所有生产级代码按职责重构为规范 Python 包 **`src/bnuz_hsi/`** 与统一 CLI 入口 **`main.py`**；全部历史探索与消融脚本干净归档至 **`src/legacy/`**。
   - 24.61 GiB 原始遥感数据已完整迁移至 `data/` 并通过 100% 校验，D 盘旧备份已清理（释放 24.61 GiB）。
2. **RTX 4060 GPU 全栈适配与零警告治理：✅ 已完成**
   - PyTorch `2.14.1+cu126` + torchvision `0.29.1+cu126`、XGBoost `3.0.5` (CUDA 12.5)、CatBoost `1.2.10` (GPU)、`timm 1.0.31`（DINOv2 & DINOv3 SAT-493M）全部稳定运行在 RTX 4060 上。
   - 自动预加载 System32 VC++ DLL 根治 Windows `c10.dll [WinError 1114]`；彻底静音全部第三方无害警告（XGBoost DMatrix、Sklearn、HuggingFace Hub、Matplotlib 中文字体、CatBoost 零临时目录）。
3. **E0–E10 全系列 19 个前沿模型评测与总冠军部署：✅ 已完成**（详见 [`docs/EXPERIMENTS_LOG.md`](docs/EXPERIMENTS_LOG.md)）
   - 完整评测了 `MS-SSRN-SE`（9×9+29×29 残差注意力）、`Superpixel-GAT`（81,270 节点超像素图网络，全图推理 38.4 ms）、`CatBoost-GPU`、`DINOv2`、`DINOv3 SAT-493M`（4.93 亿张 0.6 m 航拍预训练视觉大模型）等全部前沿方向；
   - **最新总冠军 `champion_v3`（`MS-SSRN-SE + Superpixel-GAT + HSI+DINOv3-SAT RF`）**：
     - 全 10 类 56-ROI LORO：**OA = 97.43% · κ = 0.969 · Macro-F1 = 0.963**；
     - 严格原 39-ROI 基准：**OA = 98.01% · κ = 0.975**（较 E0 基线 88.29% 提升 **+9.72%**）；
     - 严格空间隔离审查（剔除全部间距 <29 m 的 14 对近邻 ROI）：**OA = 96.70% · Macro-F1 = 0.955**（较 E5 提升 **+6.28%**）。
4. **训练/推理工程解耦、性能优化与实时进度条：✅ 已完成并实测验证**
   - 同模型组合（`e5_legacy` vs 旧 `step24_final.py` 228.1 s）：一次训练仅 **45.61 s**，纯推理降至 **157.25 s**（**提速 1.45× / -31.1%**），零中间概率磁盘写入；
   - 新总冠军 `champion_v3`（含 29×29 深度网络 + DINOv3 跨模态特征 + 图网络）全图 657 万像元推理仅 **173.65 s**（比旧版弱模型快 **54.5 s**），全链路支持低开销 `tqdm` 进度条。

---

## 二、全新模块化目录结构

```text
E:\bnuz-hsi-20261201\
├── main.py                      # 统一 CLI 入口（info/qa/mosaic/features/dataset/extract-dino/train/infer/benchmark）
├── README.md                    # 项目总览与快速开始
├── PROJECT_GUIDE.md             # 零基础小白完全指南
├── PROJECT_STATUS.md            # 本文件：工程架构、GPU 适配与实测性能报告
├── requirements.txt             # 通用依赖清单
├── requirements-gpu.txt         # 本机 CUDA 12.6 GPU 专用依赖清单
├── uv.toml / .gitignore         # uv exFAT copy 配置与 Git 忽略规则
├── index.html                   # 原始第一版自包含成果汇报页
├── src\
│   ├── bnuz_hsi\                # ★ 重构后的核心生产级工程包
│   │   ├── config.py            # 路径、10 类标签/色表、网格规格、HF 缓存配置
│   │   ├── device.py            # 统一 GPU/CPU 管理、Windows VC++ 预加载、零警告封装
│   │   ├── progress.py          # 低开销 tqdm 实时进度条封装（支持无依赖降级）
│   │   ├── cli.py               # 子命令解析与冠军模型预设（champion_v3/champion_hsi/fast_v3/e5_legacy）
│   │   ├── data\                # 数据层：envi.py, qa.py, mosaic.py, features.py, dataset.py, graph.py, dino.py
│   │   ├── models\              # 模型层：networks.py (CNN1D/2D, MS-SSRN-SE, ResMLP, Superpixel-GAT), tabular.py, ensemble.py
│   │   ├── engine\              # 引擎层：trainer.py (解耦训练+模型包持久化), predictor.py (高速推理), evaluator.py
│   │   └── benchmarks\          # 评测层：leaderboard.py (全模型 LORO 总榜 + Far>29m 空间隔离审查)
│   └── legacy\                  # 历史探索脚本归档（step1_*.py ~ step32_*.py, rslib.py, mosaic_io.py, README.md）
├── docs\
│   ├── EXPERIMENTS_LOG.md       # E0–E10 完整科研级消融实验报告
│   └── briefing_hsi_campus.md   # 高光谱遥感背景调研简报
├── figures\ & results\          # 已同步最新 champion_v3 的关键图件与 JSON 榜单
├── data\                        # 原始 24.61 GiB 遥感数据（已 gitignore）
├── work\
│   ├── cache\                   # 镶嵌立方体、70 维特征、SLIC、超像素 RAG、DINOv2/v3 缓存、实验 JSON
│   ├── models\                  # 持久化模型包（champion_v3/, e5_legacy/，训练与推理完全解耦）
│   └── qa\                      # 质检快视图与 ROI 审核拼图
├── out\                         # 最新 champion_v3 全校园 10 类 GIS 与图像成品
└── .venv\                       # uv 管理的 Python 3.12.4 GPU 独立虚拟环境
```

---

## 三、核心工程优化点（训练 & 推理双向减负）

| 优化环节 | 旧版 `step24_final.py` 痛点 | 新版 `bnuz_hsi/engine/` 工程方案 | 实测收益 |
|---|---|---|---|
| **训练/推理耦合** | 每次推理都被迫从零重训所有模型 | 训练产物统一打包到 `work/models/<bundle>/`（`manifest.json` + `.pt`/`.joblib`），推理直接热加载 | 复现/重绘出图免去 45–141 s 重复训练 |
| **NoData 无效计算** | 对全部 657 万网格像元无差别推理 | 先取有效掩码 `mask`，**跳过 34.3%（225 万）背景像元** | 表格与深度网络计算量直降 1/3 |
| **磁盘重复读取** | 每个表格模型各自反复扫 1.8 GB `feats.f32` | **单次共享流式读取（192 行块）**：多个表格/MLP 模型共享同一块热内存矩阵 | exFAT 磁盘 I/O 降至 ~10 s |
| **CNN 滑窗瓶颈** | CPU 逐行拷贝/转置 patch，饿死 GPU | **GPU 零拷贝 `Tensor.unfold` + `inference_mode()` + AMP**，仅抽取有效像元 patch | 29×29 `MS-SSRN-SE` 压进 99.2 s（43.7 kpx/s） |
| **超像素图推理** | 无图模型支持 | 缓存 81,270 节点 `sp_rag.npz`，全图单次 GPU 前向 **38.4 ms** | 全流程仅 **1.33 s** 即可提供顶级空间拓扑精度 |
| **中间磁盘落盘** | 写 ~500 MB `prob_full_*.npy` 到 exFAT | 内存流式加权累加，彻底消除中间概率落盘 | 节省 500 MB I/O，导出后处理仅 **3.89 s** |
| **可观测性** | 长时间运行黑盒等待 | 统一 `tqdm` 进度条（训练显 `loss/lr`，推理显 `Mpx/s` 与 ETA） | 实时掌控训练收敛与推理剩余时间 |

---

## 四、实测基准汇总（本机 E 盘 + RTX 4060）

### 1. GPU 软件栈匹配（驱动 565.90 → CUDA 12.7 上限）

| 组件 | 实测稳定版本 | 说明 |
|---|---|---|
| PyTorch / torchvision | `2.14.1+cu126` / `0.29.1+cu126` | CUDA 12.6 ≤ 驱动上限 12.7，AMP 稳定加速 |
| XGBoost | `3.0.5`（CUDA 12.5） | 避开 3.4+ 的 CUDA 13.3 驱动门槛；DMatrix 零警告 |
| CatBoost | `1.2.10`（GPU） | 配置 `gpu_ram_part=0.5` 与 `allow_writing_files=False` |
| timm / huggingface-hub | `1.0.31` / `2.5.0` | DINOv2 & DINOv3 SAT-493M 权重统一缓存于 `E:\huggingface_cache` |

### 2. 端到端推理速度对比与 `champion_v3` 最新面积统计

- **`e5_legacy`（与旧 `step24_final.py` 同三模型）**：训练 **45.61 s** · 推理 **157.25 s**（对比旧版 228.1 s 提速 **1.45×**）。
- **`champion_v3`（97.43% 总冠军）**：训练 **141.03 s**（MS-SSRN 104.4s + GAT 26.2s + DINOv3-RF 10.2s）· 推理 **173.65 s**（共享 I/O 9.9s + DINOv3-RF 58.7s + MS-SSRN 99.2s + **GAT 1.33s** + 导出 3.9s）。

| 类别 | 像元数 | 最新面积 (ha) | 占比 | 较 E0 基线变化 |
|---|---:|---:|---:|---|
| 乔木/林地 (`tree`) | 1,968,327 | **26.08** | 45.55% | -2.73 ha（与草坪边界显著清晰） |
| 草坪与低矮植被 (`grass`) | 715,621 | **9.48** | 16.56% | +3.80 ha（LORO PA 0.41→0.76, UA 0.99） |
| 建筑屋顶 (`building`) | 334,935 | **4.44** | 7.75% | **+1.89 ha**（找回大量教学楼与红瓦屋顶） |
| 水体 (`water`) | 315,534 | **4.18** | 7.30% | -0.79 ha（剥离阴影误判） |
| 沥青路面 (`asphalt`) | 304,744 | **4.04** | 7.05% | **+1.42 ha**（道路网连贯，LORO 1.00/1.00） |
| 水泥铺装/广场 (`concrete`) | 263,210 | **3.49** | 6.09% | 边界锐利（LORO 0.99/1.00） |
| 红色塑胶跑道 (`red_track`) | 163,431 | **2.17** | 3.78% | **-3.47 ha (-61.5%)**（核心纠偏达成） |
| 阴影 (`shadow`) | 131,412 | **1.74** | 3.04% | 从 0 恢复（LORO 1.00/1.00） |
| 稀疏/枯黄植被 (`sparse_veg`) | 67,753 | **0.90** | 1.57% | 稳定（LORO 0.78/0.98） |
| 人工草皮 (`art_turf`) | 56,274 | **0.75** | 1.30% | 严丝合缝匹配标准足球场（~0.71 ha） |

---

## 五、常用运行命令（新 CLI 一键搞定）

```powershell
cd E:\bnuz-hsi-20261201

# 查看 GPU 设备、模型包与最新成图统计
uv run python main.py info

# 训练模型包（可选预设：champion_v3 / champion_hsi / fast_v3 / e5_legacy）
uv run python main.py train --preset champion_v3 --bundle champion_v3

# 直接加载已训练模型包执行全图推理与出图（含实时进度条）
uv run python main.py infer --bundle champion_v3

# 重新统计 E10 全模型榜单与 Far>29m 空间隔离审查
uv run python main.py benchmark

# 如需强制回退 CPU 对照
$env:BNUZ_DEVICE = "cpu"; uv run python main.py infer --bundle champion_v3; Remove-Item Env:BNUZ_DEVICE
```

---

## v4 状态（2026-12-03）

* 生产源码改动：`cli.py`（+`champion_v4eq` 预设、+`infer --tta` 默认关）、`engine/predictor.py`（+`_dihedral_tta_forward`、`run_production_inference(..., tta=False)`）——均为增量、向后兼容。
* 实验：E11（分层/类平衡/LOSO）、E12（TTA 单臂）、E13（三臂融合方案）、**E14（同口径复核，决定性）**。
* **结论**：等权与冠军权重在同口径下统计打平（McNemar p=0.150），默认保持 `champion_v3`；DINOv3-SAT 臂贡献最大。
* **性能**：A800 上全图推理 61.2 s（`champion_v4eq`）/ 103 s（三臂+TTA）/ 157.7 s（v3 基线）；显存峰值 2.33 GiB。
* **未完成/待办**：草坪（F1 0.732）与稀疏植被（0.636）两个类的改进；SAM3 仅完成能力探测脚本，未接入主链。
