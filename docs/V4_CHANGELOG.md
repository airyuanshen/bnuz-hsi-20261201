# V4 变更记录（相对 v3 `ec98473`）

本页记录 2026-12-03 的实验。2026-12-04 的冠层融合、离线复现和指标口径见 [v4 发布说明](V4_RELEASE_20261204.md)。E14 的用户精度和 F1 已按标准公式复算。

> 版本：`v4-20261203`　基准：`bnuz-hsi-20261201`（commit `ec98473`）
> 本版只做「可验证的最小改动」：2 个生产源文件 + 4 个实验脚本 + 1 套超算运维脚本 + 结果/文档。
> **所有结论都给了协议、样本量和显著性检验；与本版冲突的旧结论已在本文件里显式作废。**

---

## 1. 生产代码改动（2 个文件，均向后兼容）

### 1.1 `src/bnuz_hsi/cli.py`

* 新增预设 **`champion_v4eq`**（三臂等权 1.0 / 1.0 / 1.0：`ms_ssrn_gpu` + `sp_gat_gpu` + `hsi_dinov3sat_rf`）
* `infer` 新增开关 **`--tta`**（默认关闭）：
  `usage: bnuz-hsi infer [-h] [--bundle BUNDLE] [--tta] [--out-dir OUT_DIR]`
  help 文本已写明「单臂 +0.2 pt，集成内无显著收益，更慢」

### 1.2 `src/bnuz_hsi/engine/predictor.py`

* 新增 `_dihedral_tta_forward(net_cls)`：把 `MultiScaleSSRN.forward` 包成 8 向二面体平均（`rot90` × 2 次翻转）
* `run_production_inference(..., tta: bool = False)`，**默认 False**，其余路径一行未改

> 默认行为与 v3 完全一致：`main.py infer` 仍默认 `champion_v3`、不启用 TTA。

---

## 2. 实验脚本（`src/legacy/`，沿用 stepNN 编号）

| 脚本 | 内容 | 产物 |
|---|---|---|
| `step33_e11_improve.py` | 56-ROI 上 5 个分类臂（含两级分层、类平衡、`sparse_veg` 合并）+ ROI 簇 bootstrap CI + 配对 McNemar + **LOSO 留一航带** | `logs/e11_improve.json` |
| `step34_e12_tta.py` | `ms_ssrn` 单臂 ROI 分组 5 折：plain vs 8 向 TTA；并出 TTA 全图 | `logs/e12_results.json`、`out_tta/` |
| `step35_e13_tta_classfusion.py` | 三臂 OOF + 4 种融合方案（冠军权重 / 等权 / 嵌套类尺度）+ 全图 | `logs/e13_results.json`、`out_e13/` |
| `step36_e14_equal_vs_champ.py` | **与 97.43% 同口径**（e10 的 e5/e7/e8/e9 OOF）比较冠军权重 vs 等权，all56/orig39/far29m 三协议 | `logs/e14_equal_vs_champ.json` |

## 3. 运维脚本（`scripts/`）

`env.sh`（独立 venv + `HF_ENDPOINT=hf-mirror`）、`setup_env2.sh`（全 wheel 安装，登录节点 gcc 4.8.5 无法编译）、
`run_pipeline.sh` / `hsi_job.sh` / `submit.sh`（`afterany` 依赖，绝不抢卡）、`run_shared.sh` + `run_capped.py` + `vram_guard.py`
（共享同一张卡时的硬配额 + 看门狗：余量 < 5.5 GiB 或大模型进驻且余量不足则**我们自己的进程先退**，退出码 97）、
`verify_hsi.py`（只读体检）、`probe_vram.py`（逐阶段显存实测）、`probe_sam3.py` + `sam3_probe.sh`（SAM 家族能力探测）、
`prefetch_weights.sh`、`README_HPC.md`（超算运行手册）。

---

## 4. 结论汇总（全部含协议与显著性）

### 4.1 显存实测（A800-80GB，与另一作业共享时测得）

| 阶段 | peak allocated | reserved |
|---|---|---|
| train cnn2d 9×9 bs256 | 0.03 GiB | 0.05 |
| train ms_ssrn 29×29 bs256 | 0.08 GiB | 0.09 |
| train resmlp 70d bs512 | 0.03 GiB | 0.05 |
| **train sp_gat（81 270 节点图）** | **2.33 GiB** | 2.62 |
| infer DINOv3-SAT 512² bs8 | 2.02 GiB | 2.09 |

→ 全链路峰值 **2.33 GiB**。一台 16 GB 卡足够；80 GB 卡上可与大模型共存。

### 4.2 E12：TTA（单臂，ROI 分组 5 折，n=25 956）

| 变体 | OA | κ | macro-F1 |
|---|---|---|---|
| plain | 92.83%* | 0.913 | 0.883 |
| 8 向 TTA | 92.85%* | 0.913 | 0.884 |

*E12 单臂表与 E13 的集成表不可混读*；单臂诊断结论：TTA **小幅正收益（+0.18 pt，预测一致率 99.7%）**，不值部署成本。

### 4.3 E13：融合方案（三臂，ROI 分组 5 折，n=25 956）

| 方案 | OA | κ | macro-F1 | McNemar vs 冠军权重 |
|---|---|---|---|---|
| 冠军权重 0.4/0.3/0.3（无 TTA） | 92.83% | 0.913 | 0.883 | — |
| 冠军权重 + TTA | 92.85% | 0.913 | 0.884 | b=11,c=5, p=0.21（不显著） |
| 等权 1/3 + TTA | 93.32% | 0.919 | 0.888 | b=137,c=9, p<0.001 |
| TTA + 每类尺度（嵌套调参） | 90.13% | 0.880 | 0.825 | p<0.001（**有害**） |

### 4.4 E14：**同口径**复核（e10 的 e5/e7/e8/e9 OOF，56-ROI LORO）—— 与 97.43% 同一分母

| 方案 | all56 OA | κ | macro-F1 | orig39 OA | far29m OA |
|---|---|---|---|---|---|
| **champion_v3**（0.4/0.3/0.3） | **97.04%** | **0.964** | **0.956** | 97.68% | 96.21% |
| champion_v4eq（1/1/1） | 96.97% | 0.963 | 0.950 | 97.98% | 96.15% |
| ms_ssrn + GAT（0.5/0.5，去掉 DINO 臂） | 95.15% | 0.941 | 0.937 | 96.02% | 93.70% |

配对 McNemar（等权 vs 冠军）：all56 `p=0.150`、far29m `p=0.353` → **统计打平**；orig39 上等权更好（b=77,c=7）。

> ⚠️ **作废声明**：E13 里「等权显著优于冠军（+0.49 pt）」是我自建 5 折重训口径的结论，
> E14 的同批复核中等权 OA 96.97%，原权重 OA 97.04%。修正后的冠军 Macro-F1 高 0.67 个百分点。
> 因此**默认仍用 `champion_v3`**；`champion_v4eq` 仅作为等价备选保留。

### 4.5 E14 的附带发现

* **DINOv3-SAT 跨模态特征是冠军的主要增益来源**：删掉该臂 = all56 −1.89 pt、far29m −2.51 pt。
* 等权方案逐类（all56）：水体 / 沥青 / 阴影 / 人工草皮 **F1 = 1.000**；混凝土 0.983、红跑道 0.966、乔木 0.965、建筑 0.965；
  **草坪 0.829（PA 0.756 / UA 0.918）**、**稀疏植被 0.775** 是两处主要短板。

### 4.6 E11：其它已排除的路线

* 两级分层（先粗后细）：−1.08 pt（p<0.001）→ **负收益**；
* `sparse_veg` 并入 `grass`：−2.72 pt、macro-F1 −14 pt（p<0.001）→ **不能合并**；
  `sparse_veg` 在纯表格 RF 上是 0.764/0.742，在 e10 榜单上却只有 0.007/0.02 → 崩塌来自 CNN 臂而非数据；
* **LOSO 留一航带**（新协议）：strip1/4/5 = 99.8/95.9/98.5%，strip0/2/3 = **83.9/64.9/73.4%** → 跨航带泛化极不均匀，池化 LORO 对最差航带偏乐观 10–25 pt。

---

## 5. 与 v3 的关系 / 合并建议

* **可以直接合并**：`cli.py`、`predictor.py` 两处改动是纯增量（新预设 + 默认关闭的开关），
  不影响 v3 的任何默认行为与既有结果。
* **`src/legacy/step33~36`** 为新增，不改动既有 step1~32。
* `scripts/` 是新增目录，与训练/推理主链无关。
* `results/v4_summary.json` 汇总了 E11–E14 与 e10 榜单 Top-10 的数字；完整原始产物在超算
  `/path/to/hsi/logs/` 与 `work/cache/experiments/`。
