# 北师大珠海校区 · 无人机高光谱校园地物分类

> 用 Headwall **Nano-Hyperspec**（400–1000 nm / 272 波段 / 0.364 m GSD，6 条推扫航带，共 10.2 M 像元）
> 对**北京师范大学珠海校区**做逐像元地物分类与制图。
> 本仓库只包含**代码、结果统计与图片**，不含原始数据与中间缓存。

**直接看结果 → [`index.html`](index.html)**（单文件自包含，图片以 base64 内嵌，双击即可打开；也可开启 GitHub Pages 浏览）

---

## 结果速览

| 指标 | 数值 |
|---|---|
| 总体精度 OA（留一 ROI 交叉验证，40 个 ROI） | **88.29 %**（RBF SVM）/ 87.86 %（XGBoost） |
| Kappa | **0.852** / 0.846 |
| 有效制图面积 | 57.25 ha（2318 × 2836 px @ 0.364 m） |
| 类别数 | 10 类（水体、乔木、草坪、人工草皮、沥青、铺装、屋顶、塑胶跑道、稀疏植被、阴影） |
| 水体 / 人工草皮 / 建筑 逐类 PA | 1.00 / 0.94 / 0.95 |

| 类别 | 面积 (ha) | 占比 |
|---|---:|---:|
| 乔木/林地 | 28.92 | 50.52 % |
| 草坪与低矮植被 | 5.75 | 10.05 % |
| 红色塑胶跑道 | 5.53 | 9.66 % |
| 水泥铺装/广场 | 5.12 | 8.95 % |
| 水体 | 5.02 | 8.77 % |
| 建筑屋顶 | 2.59 | 4.53 % |
| 沥青路面 | 2.40 | 4.19 % |
| 人工草皮（运动场） | 1.60 | 2.80 % |
| 稀疏/枯黄植被 | 0.31 | 0.54 % |

---

## 数据完整性

断点续传**没有损坏任何数据**：

* 6 条航带 ENVI 文件字节数与 `.hdr` 精确吻合（如 `raw_1200` = 2 005 723 648 B），抽样无 NaN/Inf/负值
* 6 个 GeoTIFF 副本、30 m DSM（3300 × 5187）、KML 航线均正常
* 唯一损坏项：`history/…/ENVI.5.6.2.zip.baiduyun.p.downloading`（内容全为 `0x00` 的续传残骸），正式安装包完整，无影响

---

## 方法

```text
6 条 ENVI 航带 (11 GB)
 ├─① 逐带 QA：剔除 400–420 nm / >965 nm 低信噪比波段        → 272 → 245 波段
 ├─② 按 hdr 的 map info 反算行列，最近邻重采样到统一网格
 │     EPSG:4326 / 0.364 m / 2318x2836 px；重叠区用「到无效区距离」优先消接缝
 ├─③ 40 维/像元特征：8 诊断波段 + 14 光谱指数 + 12 主成分 + 6 纹理
 ├─④ 非监督 k-means(k=25) 分割 + 逐簇物理诊断
 ├─⑤ 物理规则弱标注 → SLIC(81270 超像素) 置信度加权共识
 ├─⑥ 人工调查 40 个 ROI（逐块目视核验）
 ├─⑦ 留一 ROI 交叉验证对比 最小距离 / SVM / RF / XGB / 1D-CNN
 └─⑧ XGB+RF 概率集成 → 超像素投票 → ENVI / GeoTIFF / PNG / 面积统计
```

**专为无地面真值场景设计的三个做法**

1. **弱监督 + 超像素共识**：物理指数规则给出候选，超像素内按置信度投票，压掉椒盐噪声。
2. **留一 ROI 交叉验证（LORO）**：ROI 是空间窗口，绝不跨折拆分，避免空间自相关导致的精度虚高。
3. **物理可解释判别**：每个类别都给出可核验的谱形判据（如人工草皮无红边、红瓦与塑胶跑道在 660 nm 吸收上的差异）。

---

## 目录结构

```text
├── index.html                 # 自包含成果汇报（图片以 base64 内嵌）
├── figures/                   # 图件（镶嵌、指数、ROI 核验、混淆矩阵…）
├── results/
│   ├── stats.json             # 分类面积统计 + 交叉验证精度
│   ├── loro_metrics.json      # 留一 ROI 交叉验证结果
│   ├── weaklabel_metrics.json # 弱标注池训练的方法对比
│   ├── rubber_tile.json       # 跑道 vs 红瓦专题实验
│   ├── rois_final.json        # ROI 调查表（像元坐标）
│   └── integrity.json         # 完整性核查原始结果
├── src/                       # 全流程可复现脚本
└── requirements.txt
```

### 关键脚本

| 脚本 | 作用 |
|---|---|
| `src/rslib.py` | ENVI BSQ 懒加载、波段/几何信息解析、快速出图 |
| `src/mosaic_io.py` | 镶嵌立方体访问（波段到波长映射、行列与经纬度互换） |
| `src/step1_qa.py` | 逐带 QA（均值/方差/极值/负值/NaN）与 quicklook |
| `src/step2_mosaic.py` | 统一网格重采样、接缝优先权、镶嵌写入 |
| `src/step4_features.py` | 40 维特征（PCA 在 23 万像元样本上拟合） |
| `src/step12_labels.py` | 物理规则弱标注 + SLIC 超像素共识 |
| `src/step17_rois_final.py` | ROI 调查表与核验 montage |
| `src/step18_dataset.py` | 训练/验证样本集构建（ROI 与训练池互斥） |
| `src/step19_models.py` | 弱标注池上的 6 种模型对比 |
| `src/step26_cv_loro.py` | 留一 ROI 交叉验证（主结果） |
| `src/step24_final.py` | 最终集成出图与产品写出（ENVI/GeoTIFF/PNG） |
| `src/step21_rubber_tile.py` | 「红塑胶跑道 vs 红瓦屋顶」专题实验 |

---

## 快速开始

```bash
pip install -r requirements.txt

# 把 6 条 ENVI 航带（raw_*_rd_rf_or + .hdr）放到 data/HSI/
python src/step1_qa.py
python src/step2_mosaic.py
python src/step4_features.py
python src/step12_labels.py
python src/step17_rois_final.py
python src/step18_dataset.py
python src/step26_cv_loro.py
python src/step24_final.py          # 产出 out/classification_final.{dat,tif,png}
```

无 GPU（i7-1360P / 16 GB）也可完整跑通；全流程约 1 小时。

---

## 局限（请连同结果一起看）

1. 无地面实测光谱/样方，精度是相对**目视参考**的精度。
2. 草坪与乔木仍有混淆（PA 0.41 / 0.87）：12 月正午太阳高度角仅 45 度、草坪强灌溉常绿。
3. 沥青与混凝土本质是亮度连续体（UA 0.41–0.70）。
4. 地图中「红色跑道」5.53 ha 大于实际（约 1.5–2 ha），部分红瓦屋顶被误判；专用二分类实验证明信息量充足，缺的是标注覆盖。
5. 阴影类无 ROI，最终图不输出该类。
6. 30 m DSM 与 0.36 m 正射相差 80 倍尺度，未参与分类特征。

---

## 引用与许可

* 代码：MIT License（见 `LICENSE`）
* 数据：课程提供，不在本仓库内；如需复用请遵循原始提供方要求

参考方法：Melgani & Bruzzone (2004) spectral SVM；Hu et al. (2015) 1D-CNN；
SuperPCA (TGRS 2018)；Chen & Guestrin (2016) XGBoost；Guyot & Baret (1988) 红边位置；
Gitelson & Merzlyak (1994) NDVI705；McFeeters (1996) NDWI；Merzlyak et al. (1999) PSRI。
