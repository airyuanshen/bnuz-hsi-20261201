# v5.0.0 发布说明

v5 在相同的 56 个 ROI 和 25,956 个标注像元上，将 OA 从 v4 的 **98.72%** 提高到 **99.38%**。发布包包含双语 README、校园 GeoTIFF、折外回放、消融指标，以及用于 CPU 重算的冠层和 VNIR 证据栅格。

## 配对结果

| 方案 | 56-ROI OA | Macro-F1 | 稀疏植被 F1 | 原 Far > 29 m OA |
| :-- | --: | --: | --: | --: |
| v3 同批复算 | 97.04% | 0.9564 | 0.8452 | 96.21% |
| v4 冠层融合 | 98.72% | 0.9747 | 0.8452 | 98.47% |
| v5 严格冠层 `--strict-canopy` | 99.33% | 0.9878 | 0.9456 | 99.29% |
| **v5 默认** | **99.38%** | **0.9884** | **0.9456** | **99.36%** |

v5 默认版相对 v4 净增 172 个正确像元，OA 增加 0.66 个百分点。186 个误分得到纠正，新增误分 14 个，剩余误分 160 个。44 个空间组的 95% 配对重采样区间为 [−0.09, +2.35] 个百分点。严格冠层版纠正 161 个像元，新增误分 3 个。默认版与严格版只差 14 个净正确像元，变体在同一批 ROI 上比较，结果用于校园消融和实测复现。v3 原发布榜 97.43% 来自另一轮运行。[E23 屋顶对照](../results/e23.json) · [E24 完整结果](../results/e24.json)

原 Far > 29 m 是 LORO 预测的子集。真正排除 29 m 内所有训练 ROI 后，独立的 HSI+DINO ExtraTrees 对照加 v5 规则，OA 从 82.44% 升到 83.05%。留一来源航带时，同一对照从 79.90% 升到 80.63%。两组空间测试使用 ExtraTrees 的拆分与预测。

## v5 的两个规则

1. **冠层高度。** 输入分类为乔木时，中心像元高度不高于 1 m、半径 3 像元圆内高度都有效且至少 75% 的像元不高于 1 m，才改判为草坪。严格模式要求邻域全部不高于 1 m。草坪改判乔木仍要求整个邻域达到 3 m。
2. **屋顶光谱复核。** 屋顶预测的八位置信度不高于 140，NDVI 落在 0.20–0.50 且红光吸收谷深度为正时，再比较 705–750 nm 红边与训练屋顶 ROI 的等权 99.5 分位数。红边超过阈值才改判稀疏植被。每个折的屋顶阈值都排除当前测试 ROI。整景采用所有屋顶训练 ROI 得到的阈值 0.091769397。[高光谱红边与植被提取](https://pmc.ncbi.nlm.nih.gov/articles/PMC13126020/)

## 整景与复现

v5 相对 v4 整景改判 70,021 个有效像元，占 1.62%。其中 45,888 个乔木像元改为草坪，24,133 个屋顶像元改为稀疏植被。GeoTIFF 沿用 2,836 × 2,318 的 WGS84 格网、0 为 NoData，带分类色表。整体图面的准确性仍须参考独立标注和影像时相。[v5 校园图](../results/champion_v5.tif) · [图面统计](../results/champion_v5.json) · [v4 数据来源](../examples/canopy/ATTRIBUTION.md)

在项目目录执行。依赖安装后，示例和验证可以离线运行。

```bash
python -m pip install -r requirements-canopy.txt
python main.py refine-v5 --v3-map examples/canopy/champion_v3.tif --canopy-grid examples/canopy/campus_chm_support.tif --roof-support examples/v5/roof_support.tif --output out/champion_v5.tif
python scripts/verify_v5_release.py --map out/champion_v5.tif
```

`examples/v5/e24_roi_replay.npz` 保存标注、折外类别、八位置信度、4 个 VNIR 指标和评测掩膜。脚本对每个 ROI 重新计算训练屋顶阈值并验证每个类别结果，同时核对发布图和用户生成的 GeoTIFF。原始无人机航带和原始冠层瓦片由各数据方提供，随包示例使用派生栅格。

从校园原始镶嵌重建证据时，`out/classification_final.tif` 和 `out/confidence_max.tif` 应来自同一次 v3 推理。

```bash
python scripts/prepare_v5_roof_support.py --cache work/cache --v3-map out/classification_final.tif --confidence out/confidence_max.tif --output out/roof_support.tif
```

该脚本读取 `.f16` 镶嵌并核对参考光谱指纹，输出只含证据代码的 GeoTIFF。若需迁移到其他校区，应重新标注屋顶与植被，对照当地反射率和独立测试数据。
