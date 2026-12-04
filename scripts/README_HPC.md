# /path/to/hsi —— 无人机高光谱项目上超算（自包含 · 只读隔离 · 已就位）

只新增了 `hsi/` 这一个目录：**没有改动 `zzy-finalpaper/`、没有动任何 conda 环境、没有提交任何 Slurm 作业**
（队列里仍只有你自己的作业）。所有作业都要你下令才会排。

```
/path/to/hsi/
├── code/           合作者工程（main.py + src/bnuz_hsi + src/legacy + docs + results），含 6 条航带代码全链路
│   ├── work -> ../work        （软链：缓存统一落在 hsi/work/cache）
│   └── out  -> ../out         （软链：成品统一落在 hsi/out）
├── data/
│   ├── HSI/        6 条 ENVI 航带 + .hdr（11.05 GB，逐文件 sha256 校验）
│   ├── DSM/        ZhuHai_AW3D30.TIF(+tfw/xml/ovr)
│   ├── KML/        BeiShiDa_*.kml / line.kml / *.dxf（`KML Files -> KML` 软链，匹配 config.py）
│   └── _stage/     分片暂存（校验通过后可 `rm -rf`，占 0 字节——分片已 cat 后清理）
├── env/venv       独立 venv（python 3.13.5，6.5 GB，torch 2.6.0+cu124）
├── env/hf_cache   HF 镜像缓存的 timm/DINO 权重
├── scripts/       env.sh · setup_env2.sh · run_pipeline.sh · hsi_job.sh · submit.sh
│                  verify_hsi.py · probe_sam3.py · sam3_probe.sh · prefetch_weights.sh
├── work/          （空）缓存将生成在此：mosaic.f16 / feats.f32 / ds.npz / dino_v3_sat_pca40.f16 …
├── out/           （空）成品：classification_*.dat/.tif/.png + stats.json
└── logs/          安装日志、作业日志、SUBMIT_LEDGER.txt
```

## 1. 已就位并验证过的东西

| 项 | 状态 |
|---|---|
| Python 环境 | `hsi/env/venv` python 3.13.5；`torch 2.6.0+cu124`、`torchvision 0.21.0+cu124`、`timm 1.0.31`、`transformers 5.25.0`、`xgboost 3.0.5`、`scikit-learn / scikit-image / tifffile / opencv / matplotlib` 全部可 import |
| 代码 | `python main.py info` 已跑通（识别到项目根、缓存目录、输出目录） |
| 路径 | `BNUZ_HSI_DATA=/path/to/hsi/data`（`env.sh` 已导出），缓存/成品经软链落到 `hsi/work`、`hsi/out` |
| 数据 | 6 条航带 + hdr + DSM + KML，上传后逐文件 `sha256` 校验 |
| DINO 权重 | 已在后台预热到 `env/hf_cache`（`hf.co` 被墙，全走 `hf-mirror.com`） |
| 数据验证 | `python scripts/verify_hsi.py` —— 用工程自带 ENVI reader 逐带打开、核对字节数/有效像元 |

## 2. 一条命令就能跑

```bash
source /path/to/hsi/scripts/env.sh
cd $HSI_CODE
python main.py info                     # 环境 / GPU / 模型包 / 最新成图
python scripts/../scripts/verify_hsi.py # 只读体检（20 秒）

# ① CPU 段（约 15 分钟，登录节点可跑，也可排作业）
bash $HSI_ROOT/scripts/run_pipeline.sh qa mosaic features dataset

# ② 全链路（含 DINOv3 特征 + 冠军模型训练 + 出图）—— 排作业，自动 afterany 等你现有实验结束
bash $HSI_ROOT/scripts/submit.sh qa mosaic features dataset extract-dino train infer

# ③ 只要重出图（已有模型包）
bash $HSI_ROOT/scripts/submit.sh infer

# ④ 合作者想试的 SAM3 / SAM2
bash $HSI_ROOT/scripts/sam3_probe.sh        # 1 小时作业，只做能力+显存+耗时探测并出 quicklook
```

`submit.sh` / `sam3_probe.sh` 默认 `--dependency=afterany:<你正在跑的作业>`，**绝不抢跑**；
想立刻排队加 `NODEPS=1`；想指定前置作业用 `DEP=<jobid>`。
分区 `gpu-smx`、`--gres=gpu:a800:1`、8 核、4 小时、`--requeue`，日志 `hsi/logs/`。

## 3. 已知坑（都已绕开或标注）

| 事项 | 说明 |
|---|---|
| `hf.co` 不可达 | `env.sh` 固定 `HF_ENDPOINT=https://hf-mirror.com`；timm 的 `vit_large_patch16_dinov3.sat493m`、`facebook/sam3`、`facebook/sam2.1-hiera-large` 在镜像上都可解析（已验证 302/200） |
| 登录节点 gcc 4.8.5 | 只能装 wheel；`setup_env2.sh` 全部 `--only-binary=:all:`，源码构建一律失败 |
| glibc 2.17 | xgboost 只能装 manylinux2014 变体 → **XGBoost 无 GPU**；且 `get_xgb_device()` 在无卡节点上可能误判成 cuda（仅影响 xgb 相关消融，冠军模型 `champion_v3` 不用 xgb） |
| pip 索引是快照 | torch 可装到的最新是 2.6.0（cu124），更晚版本在该索引上不存在 |
| 组限额 1 GPU | 用 `submit.sh` 的 afterany 串行，不要并发提交 |
| `benchmark` | 需要 `work/cache/experiments/*_oof.npz`（E5/E7/E8/E9 折外概率），未随仓库上传；要跑得先重跑对应实验脚本 |
| OOD 单次命令 ~90 s | 长任务一律 `sbatch`；`run_pipeline.sh` 在前台跑只适合 CPU 段 |

## 4. SAM3 接法（显存不再是问题）

A800 是 **80 GB**，ViT-H 级 SAM 单瓦片 < 2 GB，不会爆显存。已备好 `scripts/probe_sam3.py`：
自动检测 `transformers.Sam3Model/Sam2Model/SamModel` 能力矩阵 → 用工程自带的全局拉伸伪彩图切瓦片 →
跑自动 mask 生成 → 打印 mask 数 / 单瓦片耗时 / 峰值显存，并存 `logs/sam3_quicklook.png`。

拿到结果后两条 A/B 路线（都按 E10 三协议 `all56 / orig39 / far29m` 报）：
* **A 特征增强**：SAM 每像元 mask 嵌入 → PCA 16/24 维 → `work/cache/sam3_pcaXX.f16`，与 `dino_*` 同位置拼进 RF/MLP；
* **B 结构先验**：用 SAM mask 替代 SLIC 作为图节点，重训 `sp_gat`（现 81 270 节点）。
判据：`all56` 与 `far29m` 同时高于 champion_v3（97.43 / 96.70）才算有效，并做与 champion_v3 的配对 McNemar。

## 5. 安全边界（本次操作严格遵守）

* 只创建/写入 `/path/to/hsi/**`；
* 未 `pip install` 到系统或既有 env（全在 `hsi/env/venv`）；
* 未提交、未取消、未修改任何 Slurm 作业；未动 `zzy-finalpaper/**`；
* 后台进程只有两个短命的安装/下载（`setup_env2.sh`、`prefetch_weights.sh`），均落日志在 `hsi/logs/`。
