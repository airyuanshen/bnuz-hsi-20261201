"""step20_map.py — full-scene inference, spatial regularisation, products.

For each requested model a (10, H, W) float16 probability map is computed in row
blocks, then
  * argmax  -> raw classification
  * superpixel majority vote (confidence weighted) -> regularised map
  * mean of the requested models (probability ensemble) -> final map
Products (out/):
  classification_envi.dat/.hdr   ENVI class map with map info (open in ENVI/QGIS)
  classification.tif             GeoTIFF (uint8, EPSG:4326)
  classification_rgb.png         colour map with legend
  prob_max.tif / uncertainty     confidence layers
  stats.json                     area per class (ha, %)
"""
import json
import os
import sys
import time
import numpy as np
import tifffile

import rslib as R
import mosaic_io as M

NAMES = {1: "water", 2: "tree", 3: "grass", 4: "art_turf", 5: "asphalt",
         6: "concrete", 7: "building", 8: "red_track", 9: "sparse_veg", 10: "shadow"}
CN = {1: "水体", 2: "乔木/林地", 3: "草坪与低矮植被", 4: "人工草皮(运动场)", 5: "沥青路面",
      6: "水泥铺装/广场", 7: "建筑屋顶", 8: "红色塑胶跑道", 9: "稀疏/枯黄植被", 10: "阴影"}
COL = {1: (32, 92, 200), 2: (22, 106, 42), 3: (150, 215, 110), 4: (0, 185, 185),
       5: (60, 60, 60), 6: (188, 188, 188), 7: (222, 64, 52), 8: (245, 40, 150),
       9: (176, 140, 78), 10: (20, 20, 20)}
PATCH_LAYERS = ["pc01", "pc02", "pc03", "pc04", "ndvi", "ndre", "bright", "redness"]
PS = 15
ROW = 48


def load_feats():
    meta = json.load(open(os.path.join(R.CACHE, "feats_meta.json")))
    names = meta["names"]
    F = np.memmap(os.path.join(R.CACHE, "feats.f32"), dtype=np.float32, mode="r",
                  shape=(len(names), M.H, M.W))
    return names, F


def prob_rf_xgb(kind, names, F):
    import joblib
    mdl = joblib.load(os.path.join(R.CACHE, f"model_{kind}.joblib"))
    out = np.zeros((10, M.H, M.W), np.float16)
    for r0 in range(0, M.H, ROW):
        r1 = min(M.H, r0 + ROW)
        X = np.stack([np.asarray(F[j, r0:r1]).ravel() for j in range(len(names))], 1)
        if kind.startswith("xgb"):
            p = R.xgb_predict_proba(mdl, X).astype(np.float16)
        else:
            p = mdl.predict_proba(X).astype(np.float16)
        out[:, r0:r1] = p.reshape(r1 - r0, M.W, 10).transpose(2, 0, 1)
        if (r0 // ROW) % 20 == 0:
            print(f"   {kind} rows {r0}/{M.H}", flush=True)
    return out


def prob_cnn1d(names, F):
    import torch, torch.nn as nn
    dev = R.get_torch_device()
    print(f"   cnn1d inference device: {dev}", flush=True)
    net = nn.Sequential(
        nn.Conv1d(1, 24, 7, padding=3), nn.ReLU(), nn.BatchNorm1d(24), nn.MaxPool1d(2),
        nn.Conv1d(24, 48, 5, padding=2), nn.ReLU(), nn.BatchNorm1d(48), nn.MaxPool1d(2),
        nn.Conv1d(48, 64, 5, padding=2), nn.ReLU(), nn.BatchNorm1d(64),
        nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(64, 10)).to(dev)
    net.load_state_dict(torch.load(os.path.join(R.CACHE, "model_cnn1d.pt"),
                                   map_location=dev, weights_only=True))
    net.eval()
    nz = np.load(os.path.join(R.CACHE, "spec_norm.npz"))
    smu, ssd = nz["mu"], nz["sd"]
    cube = M.cube()
    out = np.zeros((10, M.H, M.W), np.float16)
    bs = 16384 if dev.type == "cuda" else 8192
    for r0 in range(0, M.H, ROW):
        r1 = min(M.H, r0 + ROW)
        S = np.asarray(cube[:, r0:r1, :], dtype=np.float32).transpose(1, 2, 0)
        S = (S - smu) / ssd
        n = (r1 - r0) * M.W
        flat = S.reshape(n, M.B)
        with torch.no_grad():
            p = []
            for i in range(0, n, bs):
                x = torch.from_numpy(flat[i:i + bs, None, :].astype(np.float32)).to(dev, non_blocking=True)
                p.append(torch.softmax(net(x), 1).cpu().numpy())
        out[:, r0:r1] = np.concatenate(p).astype(np.float16).reshape(r1 - r0, M.W, 10).transpose(2, 0, 1)
        if (r0 // ROW) % 20 == 0:
            print(f"   cnn1d rows {r0}/{M.H}", flush=True)
    return out


def prob_cnn2d(names, F):
    import torch, torch.nn as nn
    dev = R.get_torch_device()
    print(f"   cnn2d inference device: {dev}", flush=True)
    net = nn.Sequential(
        nn.Conv2d(8, 32, 5, padding=2), nn.ReLU(), nn.BatchNorm2d(32), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.BatchNorm2d(64), nn.MaxPool2d(2),
        nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.BatchNorm2d(64),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.25), nn.Linear(64, 10)).to(dev)
    net.load_state_dict(torch.load(os.path.join(R.CACHE, "model_cnn2d.pt"),
                                   map_location=dev, weights_only=True))
    net.eval()
    nz = np.load(os.path.join(R.CACHE, "patch_norm.npz"))
    pmu, psd = nz["mu"], nz["sd"]
    arrs = [np.asarray(F[names.index(n)]) for n in PATCH_LAYERS]
    pad = PS // 2
    out = np.zeros((10, M.H, M.W), np.float16)
    RB = 8
    bs = 4096 if dev.type == "cuda" else 2048
    for r0 in range(0, M.H, RB):
        r1 = min(M.H, r0 + RB)
        la, lb = max(0, r0 - pad), min(M.H, r1 + pad)
        blk = np.zeros((8, (r1 - r0) + 2 * pad, M.W + 2 * pad), np.float32)
        for i, a in enumerate(arrs):
            blk[i, la - (r0 - pad):lb - (r0 - pad), pad:M.W + pad] = a[la:lb]
        blk = (blk - pmu) / psd
        res = np.zeros((10, r1 - r0, M.W), np.float32)
        for rr in range(r1 - r0):
            row = blk[:, rr:rr + PS, :]                      # (8, PS, W+2p)
            sw = np.lib.stride_tricks.sliding_window_view(row, (PS, PS), axis=(1, 2))
            sub = np.ascontiguousarray(np.transpose(sw[:, 0, :M.W], (1, 0, 2, 3)))  # (W,8,PS,PS)
            with torch.no_grad():
                p = []
                for i in range(0, M.W, bs):
                    x = torch.from_numpy(sub[i:i + bs]).to(dev, non_blocking=True)
                    p.append(torch.softmax(net(x), 1).cpu().numpy())
            res[:, rr] = np.concatenate(p).T
        out[:, r0:r1] = res.astype(np.float16)
        if (r0 // RB) % 20 == 0:
            print(f"   cnn2d rows {r0}/{M.H}", flush=True)
    return out


def superpixel_smooth(lab, prob, conf, seg):
    n = seg.max() + 1
    maxp = prob.max(0).ravel()
    keys = seg.ravel().astype(np.int64) * 11 + lab.ravel()
    w = maxp.astype(np.float64)
    w[lab.ravel() == 0] = 0
    cnt = np.bincount(keys, weights=w, minlength=n * 11).reshape(n, 11)
    best = cnt[:, 1:].argmax(1) + 1
    ok = cnt[:, 1:].max(1) > 0
    out = lab.copy()
    sp = np.where(ok, best, 0).astype(np.int8)
    out = sp[seg]
    return out


def write_envi(path, arr, meta, dtype_desc="1", dlen=1):
    arr.astype(np.uint8).tofile(path)
    hdr = f"""ENVI
description = {{BNU Zhuhai UAV hyperspectral land-cover classification}}
samples = {arr.shape[1]}
lines = {arr.shape[0]}
bands = 1
header offset = 0
file type = ENVI Standard
data type = {dtype_desc}
interleave = bsq
byte order = 0
map info = {{Geographic Lat/Lon,1,1,{meta['lon0']:.10f},{meta['lat1']:.10f},{meta['dlon']:.12e},{meta['dlat']:.12e},WGS84,units=Degrees}}
coordinate system string = {{GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",SPHEROID["WGS_1984",6378137.0,298.257223563]],PRIMEM["Greenwich",0.0],UNIT["Degree",0.0174532925199433]]}}
"""
    open(path + ".hdr", "w").write(hdr)


def write_geotiff(path, arr, meta):
    geokeys = np.array([1, 1, 0, 3,
                        1024, 0, 1, 2,
                        1025, 0, 1, 1,
                        2048, 0, 1, 4326], dtype=np.uint16)
    tifffile.imwrite(path, arr.astype(np.uint8), compression="zlib",
                     extratags=[(33550, "d", 3, (meta["dlon"], meta["dlat"], 0.0), False),
                                (33922, "d", 6, (0.0, 0.0, 0.0, meta["lon0"], meta["lat1"], 0.0), False),
                                (34735, "H", len(geokeys), tuple(geokeys), False)])


def main(which):
    t0 = time.time()
    names, F = load_feats()
    mask = M.mask() > 0
    probs = {}
    for m in which:
        t1 = time.time()
        print(f"== {m}", flush=True)
        if m in ("rf", "xgb", "svm_lin", "svm_rbf"):
            p = prob_rf_xgb(m, names, F)
        elif m == "cnn1d":
            p = prob_cnn1d(names, F)
        elif m == "cnn2d":
            p = prob_cnn2d(names, F)
        else:
            raise SystemExit(f"unknown model {m}")
        np.save(os.path.join(R.CACHE, f"prob_{m}.npy"), p)
        print(f"   {m} done {time.time()-t1:.0f}s", flush=True)
        probs[m] = np.asarray(p, dtype=np.float32)

    prob = np.mean([v for v in probs.values()], 0)
    lab = (prob.argmax(0) + 1).astype(np.int8)
    lab[~mask] = 0
    maxp = prob.max(0)
    seg = np.load(os.path.join(R.CACHE, "slic.npy"))
    lab_s = superpixel_smooth(lab, prob, None, seg)
    lab_s[~mask] = 0

    tag = "_".join(which)
    np.save(os.path.join(R.CACHE, f"probmix_{tag}.npy"), prob.astype(np.float16))
    np.save(os.path.join(R.CACHE, f"map_{tag}.npy"), lab_s)
    meta = M.META

    # ---- products -------------------------------------------------------
    write_envi(os.path.join(R.OUT, f"classification_{tag}.dat"), lab_s, meta)
    write_geotiff(os.path.join(R.OUT, f"classification_{tag}.tif"), lab_s, meta)
    write_geotiff(os.path.join(R.OUT, "confidence_max.tif"),
                  np.clip(maxp * 255, 0, 255).astype(np.uint8), meta)
    rgb = np.zeros((M.H, M.W, 3), np.float32)
    for c in range(1, 11):
        rgb[lab_s == c] = np.array(COL[c], np.float32) / 255
    rgb[~mask] = 1.0
    M.save_png(os.path.join(R.OUT, f"classification_{tag}.png"),
               M.downscale(np.transpose(rgb, (2, 0, 1)), 2).transpose(1, 2, 0),
               f"land cover, {tag} (superpixel-regularised)")

    px_ha = (M.META["res_m"] ** 2) / 10000.0
    stats = dict(models=which, res_m=M.META["res_m"], total_mapped_ha=round(float(mask.sum()) * px_ha, 2))
    for c in range(1, 11):
        n = int((lab_s == c).sum())
        stats[NAMES[c]] = dict(cn=CN[c], px=n, ha=round(n * px_ha, 2),
                               pct=round(100.0 * n / max(1, mask.sum()), 2))
    # ---- accuracy of the final (smoothed) map against the ROI reference ----
    try:
        from sklearn.metrics import confusion_matrix, cohen_kappa_score
        d = np.load(os.path.join(R.CACHE, "ds.npz"))
        rva, cva, yva = d["rva"], d["cva"], d["yva"]
        pred = lab_s[rva, cva]
        cm = confusion_matrix(yva, pred, labels=list(range(1, 11)))
        oa = float(np.trace(cm) / cm.sum())
        kap = float(cohen_kappa_score(yva, pred))
        per = {}
        for i, c in enumerate(range(1, 11)):
            tp = cm[i, i]; pa = tp / max(1, cm[i].sum()); ua = tp / max(1, cm[i].sum() + cm[:, i].sum() - tp)
            per[NAMES[c]] = dict(PA=round(float(pa), 4), UA=round(float(ua), 4), n=int(cm[i].sum()))
        stats["final_map_accuracy"] = dict(OA=round(oa, 4), kappa=round(kap, 4),
                                           per_class=per, cm=cm.tolist(),
                                           note="reference = visually surveyed ROIs; map = ensemble + superpixel vote")
        print(f"FINAL MAP vs ROI: OA={oa*100:.2f}% kappa={kap:.3f}")
    except Exception as e:
        print("eval failed", e)
    json.dump(stats, open(os.path.join(R.OUT, "stats.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in stats.items() if k not in ("models",)}, ensure_ascii=False, indent=1)[:1200])
    print(f"total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    which = sys.argv[1].split(",") if len(sys.argv) > 1 else ["rf", "xgb", "cnn2d"]
    main(which)
