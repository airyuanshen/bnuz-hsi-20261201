# E11 结果（LORO 56-ROI，25,956 px，10 类）— 2026-12-03

协议与 E10 `all56` 完全同分母：留一 ROI，池化混淆矩阵。

| 臂 | OA | κ | macro-F1 | 配对 McNemar vs rf70 | OA 95%CI(ROI-bootstrap) |
|---|---|---|---|---|---|
| rf70（基线） | 90.33% | 0.882 | 0.804 | — | 0.837–0.957 |
| **rf70_bal（类平衡权重）** | **90.68%** | **0.886** | **0.828** | b=402,c=313, **p=0.001 ✔** | 0.837–0.957 |
| hier_rf（两级分层） | 89.25% | 0.869 | 0.794 | b=291,c=573, p<0.001 ✘ | 0.824–0.948 |
| hier_bal | 89.15% | 0.868 | 0.798 | b=352,c=659, p<0.001 ✘ | 0.825–0.949 |
| rf70_merged（sparse_veg→grass） | 87.61% | — | 0.661 | b=216,c=924, p<0.001 ✘ | 0.796–0.938 |

## 结论
1. **类平衡权重是稳的正收益**：OA +0.35 pt、**macro-F1 +2.4 pt**、显著（p=0.001）。建议 champion 的 RF 头改用 `class_weight="balanced_subsample"`，MS-SSRN 用 class-balanced/focal loss。
2. **两级分层（先粗后细）在这套特征上是负收益**（−1.1 pt，显著），误差传播大于解耦收益 —— 不要走这条路。
3. **sparse_veg 不能合并进 grass**（−2.7 pt，F1 −14 pt）。更重要的是：E10 榜单里 sparse_veg 只有 0.007/0.02，而**纯表格 RF 上是 0.764/0.742** → 该类的崩塌是 CNN 臂（MS-SSRN/GAT/DINO）造成的，不是数据问题。修法：给集成里保留一个表格头，或对 sparse_veg 单独加权/后处理。
4. 主要剩余误差（rf70_bal）：**grass→tree 902、tree→grass 461、art_turf→asphalt 277**。前两者全部来自 12 月正午 45° 太阳高度角 + 草坪强灌溉，是数据本身的物理限制。
5. **LOSO（留一条航带）**：strip1/4/5 = 99.8/95.9/98.5%，但 **strip0/2/3 = 83.9/64.9/73.4%** → 跨航带泛化极不均匀，池化 LORO 数字对最差航带偏乐观。建议 E12 起把 LOSO 作为标准协议之一。

## 附：显存实测（A800-80GB，与 owner 作业共享）
| 阶段 | 峰值 allocated | reserved |
|---|---|---|
| train cnn2d 9×9 bs256 | 0.03 GiB | 0.05 |
| train ms_ssrn 29×29 bs256 | 0.08 GiB | 0.09 |
| train resmlp 70d bs512 | 0.03 GiB | 0.05 |
| train sp_gat 81,270 节点 | **2.33 GiB** | 2.62 |
| infer DINOV3-SAT 512² bs8 | 2.02 GiB | 2.09 |
→ 全链路峰值 **2.33 GiB**；与 27B（≈61 GiB）共存余量 ~16 GiB，安全。

## ⚠️ 更正（读代码后确认）
`models/tabular.py` 的 `fit_rf` **本来就用了 `class_weight="balanced_subsample"`**，
`engine/trainer.py` 的 `train_patch_cnn` **本来就做了**类平衡子采样（cap 2200）+ 加权 CE
（`sqrt(count_max/count)`）+ `label_smoothing=0.03` + 翻转/旋转/乘性抖动增强。

所以 E11 里 "平衡权重 +0.35 pt" 是相对**我自己那个未加权的 rf70 基线**得出的，
**champion_v3 早已包含这项收益**，不能重复计入。E11 仍有效的结论是：
两级分层是负收益、sparse_veg 不能合并、LOSO 跨航带极不均匀。

## 由此推出的 E12（已提交作业 294393）
训练端已经用翻转/旋转做增强 → 模型对二面体群近似不变 →
**测试端 8 向 TTA 是"免费"的方差缩减**（不重训、不改数据）。E12 做两件事：
* A：ROI 分组 5 折，ms_ssrn 单臂 plain vs 8 向 TTA 的诚实对比；
* B：用 champion_v3 权重 + TTA 出全图（`hsi/out_tta/`），与无 TTA 版本对比面积/置信度。
