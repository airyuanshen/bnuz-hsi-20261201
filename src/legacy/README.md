# Legacy Exploration & Research Scripts (`step1_*.py` ~ `step32_*.py`)

本目录归档了项目前期探索与消融实验阶段按时间编号的脚本（`step1_*.py` 至 `step32_*.py`、`rslib.py`、`mosaic_io.py`、`qa_*.py`）。

**日常训练、推理、预处理与评测请统一使用重构后的模块化工程入口：**

```powershell
# 查看环境、GPU 与已保存模型包
uv run python main.py info

# 数据预处理（质检 / 镶嵌 / 70维特征栈 / 56-ROI数据集 / DINOv3-SAT 特征提取）
uv run python main.py qa
uv run python main.py mosaic
uv run python main.py features
uv run python main.py dataset
uv run python main.py extract-dino --backbone dinov3_sat

# 训练并持久化模型包（与推理完全解耦）
uv run python main.py train --preset <preset_name> --bundle <bundle_name>

# 高吞吐优化全图推理（有效像素掩码 + 单次共享流式I/O + GPU零拷贝 unfold + 38ms GAT）
uv run python main.py infer --bundle <bundle_name>

# 统一 LORO 排行榜与集成搜索
uv run python main.py benchmark
```

如需复现某个历史消融脚本，可在仓库根目录执行（需把 `src/legacy` 加入 `PYTHONPATH`）：

```powershell
$env:PYTHONPATH = "src/legacy"
uv run python src/legacy/step30_e7_catboost_mssrn.py
```
