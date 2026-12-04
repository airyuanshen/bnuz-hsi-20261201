"""High-throughput full-scene inference engine.

Engineering optimisations over legacy step24_final.py (228.1s):
  1. Valid-pixel masking: skips 34.3% NoData background (2.25M pixels saved across all models).
  2. Fused single-pass streaming tabular I/O: reads feats.f32 and DINO cubes ONCE per 192-row
     chunk and evaluates all tabular/MLP models on the same hot in-RAM valid-pixel block.
  3. GPU-native `Tensor.unfold` zero-copy sliding window + `inference_mode()` + AMP for CNN2D / MS-SSRN.
  4. Native 38 ms full-scene Superpixel-GAT graph inference over 81,270 cached superpixels.
  5. Zero intermediate probability files written to exFAT (~500 MB disk I/O eliminated).
  6. Fully decoupled from training via self-contained bundles in work/models/.
"""
import json
import os
import time
from typing import Dict, List, Optional
import joblib
import numpy as np
import torch

from bnuz_hsi.config import CACHE_DIR, CLASS_NAMES, CLASS_NAMES_CN, MODEL_DIR, OUT_DIR
from bnuz_hsi.data.envi import (
    MosaicStore,
    save_classmap_png,
    save_confidence_png,
    write_envi_classmap,
    write_geotiff,
)
from bnuz_hsi.data.graph import build_or_load_superpixel_graph
from bnuz_hsi.device import get_torch_device
from bnuz_hsi.models.ensemble import superpixel_vote_smooth
from bnuz_hsi.models.networks import CNN2D, MultiScaleSSRN, ResMLP, SuperpixelGAT
from bnuz_hsi.models.tabular import predict_proba_tabular
from bnuz_hsi.progress import pbar


def _infer_tabular_group_single_pass(
    entries: List[dict],
    bundle_dir: str,
    store: MosaicStore,
    feat_names: List[str],
    F: np.memmap,
    mask: np.ndarray,
    prob_accum: np.ndarray,
    dev,
    row_block: int = 192,
) -> Dict[str, float]:
    """Read HSI + DINO feature blocks ONCE and score all tabular/ResMLP models in a single pass."""
    if not entries:
        return {}

    loaded = []
    dino_mms: Dict[str, np.memmap] = {}
    need_full_hsi = any(e.get("feat_idx") is None for e in entries)
    if need_full_hsi:
        union_cols = list(range(len(feat_names)))
    else:
        union_cols = sorted({c for e in entries for c in e["feat_idx"]})
    col_remap = {c: i for i, c in enumerate(union_cols)}

    for entry in entries:
        kind = entry["kind"]
        dfile = entry.get("dino_file")
        if dfile and dfile not in dino_mms:
            mm = store.dino_cube(dfile, entry["dino_ch"])
            if mm is None:
                raise FileNotFoundError(f"Missing cached DINO cube: {dfile}")
            dino_mms[dfile] = mm

        fidx = entry.get("feat_idx")
        local_idx = None if (fidx is None and need_full_hsi) else [col_remap[c] for c in (fidx or union_cols)]

        if kind == "resmlp":
            ckpt = torch.load(os.path.join(bundle_dir, entry["artifact"]), map_location=dev, weights_only=False)
            net = ResMLP(ckpt["d_in"], 10, hid=256).to(dev)
            net.load_state_dict(ckpt["state_dict"])
            net.eval()
            obj = dict(net=net, mu=torch.from_numpy(ckpt["mu"]).to(dev), sd=torch.from_numpy(ckpt["sd"]).to(dev))
        else:
            obj = joblib.load(os.path.join(bundle_dir, entry["artifact"]))

        loaded.append((entry, obj, local_idx))

    timings: Dict[str, float] = {e["name"]: 0.0 for e in entries}
    io_time = 0.0
    H = store.H
    use_amp = dev.type == "cuda"
    total_valid = int(mask.sum())
    names_tag = "+".join(e["name"] for e in entries)

    with pbar(total=total_valid, desc=f"  [infer:tabular ({names_tag})]", unit="px", unit_scale=True) as bar:
        for r0 in range(0, H, row_block):
            r1 = min(H, r0 + row_block)
            mb = mask[r0:r1]
            if not mb.any():
                continue

            t_io = time.time()
            rr_loc, cc_loc = np.nonzero(mb)
            rr_abs = rr_loc + r0
            X_union = np.stack(
                [np.asarray(F[j, r0:r1], dtype=np.float32)[rr_loc, cc_loc] for j in union_cols],
                axis=1,
            )
            dino_blk = {
                dfile: np.asarray(mm[:, r0:r1, :], dtype=np.float32)[:, rr_loc, cc_loc].T
                for dfile, mm in dino_mms.items()
            }
            io_time += time.time() - t_io

            for entry, obj, local_idx in loaded:
                tm = time.time()
                kind = entry["kind"]
                w = float(entry["weight"])
                X_in = X_union if local_idx is None else X_union[:, local_idx]
                dfile = entry.get("dino_file")
                if dfile:
                    X_in = np.hstack([X_in, dino_blk[dfile]])

                if kind == "resmlp":
                    net, mu_t, sd_t = obj["net"], obj["mu"], obj["sd"]
                    preds = []
                    with torch.inference_mode():
                        for i in range(0, len(X_in), 32768):
                            xt = (torch.from_numpy(X_in[i:i + 32768]).to(dev, non_blocking=True) - mu_t) / sd_t
                            with torch.amp.autocast("cuda", enabled=use_amp):
                                logits = net(xt)
                            preds.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
                    p = np.concatenate(preds, axis=0)
                else:
                    p = predict_proba_tabular(kind, obj, X_in)

                prob_accum[:, rr_abs, cc_loc] += (w * p.T).astype(np.float32)
                timings[entry["name"]] += time.time() - tm
            bar.update(len(rr_loc))

    out_timings = {"tabular_single_pass_io": round(io_time, 2)}
    print(f"  [infer] shared disk I/O ({len(entries)} tabular/MLP models, valid-only) -> {io_time:5.2f}s", flush=True)
    for entry, _, _ in loaded:
        dt = round(timings[entry["name"]], 2)
        out_timings[entry["name"]] = dt
        print(f"  [infer] {entry['name']:20s} ({entry['kind']:8s}, compute-only) -> {dt:5.2f}s", flush=True)

    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return out_timings


def _forward_with_optional_tta(net: torch.nn.Module, xb: torch.Tensor, tta: bool) -> torch.Tensor:
    """Run net(xb), optionally averaging logits across all 8 dihedral (rot90 x flip) views."""
    if not tta:
        return net(xb)
    acc = None
    for k in range(4):
        xr = torch.rot90(xb, k, dims=[2, 3]) if k else xb
        for flip in (False, True):
            xv = torch.flip(xr, dims=[3]) if flip else xr
            out = net(xv)
            acc = out if acc is None else acc + out
    return acc / 8.0


def _infer_patch_cnn_gpu_unfold(
    entry: dict,
    bundle_dir: str,
    store: MosaicStore,
    feat_names: List[str],
    F: np.memmap,
    mask: np.ndarray,
    prob_accum: np.ndarray,
    dev,
    tta: bool = False,
) -> float:
    """Zero-copy GPU Tensor.unfold sliding window restricted strictly to valid pixels."""
    t0 = time.time()
    kind = entry["kind"]
    w = float(entry["weight"])
    ckpt = torch.load(os.path.join(bundle_dir, entry["artifact"]), map_location=dev, weights_only=False)
    ps = int(ckpt["ps"])
    pad = ps // 2
    layers = ckpt["layers"]
    C = len(layers)

    net = (MultiScaleSSRN(C, 10) if kind == "ms_ssrn" else CNN2D(C, 10)).to(dev)
    net.load_state_dict(ckpt["state_dict"])
    net.eval()

    mu_t = torch.from_numpy(ckpt["mu"].reshape(C, 1, 1)).to(dev)
    sd_t = torch.from_numpy(ckpt["sd"].reshape(C, 1, 1)).to(dev)
    arrs = [np.asarray(F[feat_names.index(n)], dtype=np.float32) for n in layers]

    H, W = store.H, store.W
    RB = 24 if ps <= 15 else 16
    bs = 8192 if (dev.type == "cuda" and ps <= 15) else 4096
    use_amp = dev.type == "cuda"
    total_valid = int(mask.sum())

    with pbar(total=total_valid, desc=f"  [infer:{entry['name']}]", unit="px", unit_scale=True) as bar:
        for r0 in range(0, H, RB):
            r1 = min(H, r0 + RB)
            mb = mask[r0:r1]
            if not mb.any():
                continue
            la, lb = max(0, r0 - pad), min(H, r1 + pad)
            blk = np.zeros((C, (r1 - r0) + 2 * pad, W + 2 * pad), dtype=np.float32)
            for i, a in enumerate(arrs):
                blk[i, la - (r0 - pad):lb - (r0 - pad), pad:W + pad] = a[la:lb]

            blk_t = (torch.from_numpy(blk).to(dev, non_blocking=True) - mu_t) / sd_t
            patches = blk_t.unfold(1, ps, 1).unfold(2, ps, 1)
            rr_loc, cc_loc = np.nonzero(mb)
            rr_t = torch.from_numpy(rr_loc).to(dev, non_blocking=True)
            cc_t = torch.from_numpy(cc_loc).to(dev, non_blocking=True)

            preds = []
            with torch.inference_mode():
                for i in range(0, len(rr_loc), bs):
                    xb = patches[:, rr_t[i:i + bs], cc_t[i:i + bs], :, :].permute(1, 0, 2, 3).contiguous()
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        logits = _forward_with_optional_tta(net, xb, tta=tta)
                    preds.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
            p = np.concatenate(preds, axis=0)
            prob_accum[:, rr_loc + r0, cc_loc] += (w * p.T).astype(np.float32)
            bar.update(len(rr_loc))

    del net, mu_t, sd_t
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    dt = round(time.time() - t0, 2)
    print(f"  [infer] {entry['name']:20s} ({kind:8s}, GPU unfold)   -> {dt:5.2f}s", flush=True)
    return dt


def _infer_sp_gat(
    entry: dict,
    bundle_dir: str,
    store: MosaicStore,
    feat_names: List[str],
    F: np.memmap,
    seg: np.ndarray,
    mask: np.ndarray,
    prob_accum: np.ndarray,
    dev,
) -> float:
    """Full-scene 81,270-node Superpixel-GAT inference (~38 ms GPU forward + vectorised projection)."""
    t0 = time.time()
    w = float(entry["weight"])
    ckpt = torch.load(os.path.join(bundle_dir, entry["artifact"]), map_location=dev, weights_only=False)
    X_norm, _, src_np, dst_np, aff_np = build_or_load_superpixel_graph(
        feat_names, F, seg, mask, cache_dir=store.cache_dir
    )
    net = SuperpixelGAT(ckpt["d_in"], 10, hidden=ckpt.get("hidden", 128)).to(dev)
    net.load_state_dict(ckpt["state_dict"])
    net.eval()

    with torch.inference_mode():
        logits = net(
            torch.from_numpy(X_norm).to(dev),
            torch.from_numpy(src_np).to(dev),
            torch.from_numpy(dst_np).to(dev),
            torch.from_numpy(aff_np).to(dev),
        )
        node_probs = torch.softmax(logits, dim=1).cpu().numpy()  # (N_sp, 10)

    rr, cc = np.nonzero(mask)
    prob_accum[:, rr, cc] += (w * node_probs[seg[rr, cc]].T).astype(np.float32)
    del net
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    dt = round(time.time() - t0, 2)
    print(f"  [infer] {entry['name']:20s} (sp_gat  , full-graph)   -> {dt:5.2f}s", flush=True)
    return dt


def run_production_inference(
    bundle_name: str = "production_bundle",
    out_dir: str = OUT_DIR,
    title: Optional[str] = None,
    store: Optional[MosaicStore] = None,
    tta: bool = False,
) -> dict:
    """Load persisted model bundle, run optimised full-scene inference, and write all GIS products."""
    t_all = time.time()
    store = store or MosaicStore(CACHE_DIR)
    bundle_dir = os.path.join(MODEL_DIR, bundle_name)
    with open(os.path.join(bundle_dir, "manifest.json"), encoding="utf-8") as mf:
        manifest = json.load(mf)

    feat_names, F = store.feature_stack()
    mask = store.mask()
    seg = store.slic()
    meta = store.meta
    dev = get_torch_device()

    print(f"Running optimised inference: bundle={bundle_name} | valid={mask.sum():,}/{mask.size:,} "
          f"({mask.mean()*100:.1f}%) | device={dev}", flush=True)

    prob = np.zeros((10, store.H, store.W), dtype=np.float32)
    w_total = sum(float(m["weight"]) for m in manifest["models"])
    if tta:
        print("  [infer] TTA enabled: 8 dihedral views on patch-CNN arm(s)", flush=True)
    timings: Dict[str, float] = {}

    tabular_entries = [m for m in manifest["models"] if m["kind"] in ("rf", "xgb", "catboost", "svm", "resmlp")]
    patch_entries = [m for m in manifest["models"] if m["kind"] in ("cnn2d", "ms_ssrn")]
    graph_entries = [m for m in manifest["models"] if m["kind"] == "sp_gat"]

    timings.update(_infer_tabular_group_single_pass(
        tabular_entries, bundle_dir, store, feat_names, F, mask, prob, dev
    ))
    for entry in patch_entries:
        timings[entry["name"]] = _infer_patch_cnn_gpu_unfold(
            entry, bundle_dir, store, feat_names, F, mask, prob, dev, tta=tta
        )
    for entry in graph_entries:
        timings[entry["name"]] = _infer_sp_gat(
            entry, bundle_dir, store, feat_names, F, seg, mask, prob, dev
        )

    if w_total > 0:
        prob /= w_total

    t_post = time.time()
    lab = (prob.argmax(axis=0) + 1).astype(np.int8)
    lab[~mask] = 0
    maxp = prob.max(axis=0).astype(np.float32)
    lab_s = superpixel_vote_smooth(lab, maxp, seg, mask)

    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(store.cache_dir, "map_final.npy"), lab_s)
    write_envi_classmap(os.path.join(out_dir, "classification_final.dat"), lab_s, meta)
    write_geotiff(os.path.join(out_dir, "classification_final.tif"), lab_s, meta)
    write_geotiff(os.path.join(out_dir, "confidence_max.tif"),
                  np.clip(maxp * 255.0, 0, 255).astype(np.uint8), meta)

    model_label = "+".join(m["name"] for m in manifest["models"])
    map_title = title or f"北师大珠海校区 无人机高光谱 10类土地覆盖分类 ({model_label})"
    save_classmap_png(os.path.join(out_dir, "classification_final.png"), lab_s, mask, map_title)
    save_confidence_png(os.path.join(out_dir, "confidence_map.png"), maxp, mask,
                        f"Classification Confidence ({model_label})")
    timings["post_and_export"] = round(time.time() - t_post, 2)

    px_ha = (meta["res_m"] ** 2) / 10000.0
    stats = dict(
        bundle=bundle_name,
        models={m["name"]: m["weight"] for m in manifest["models"]},
        n_features=manifest["n_features"],
        res_m=meta["res_m"],
        extent_deg=meta["extent"],
        total_mapped_ha=round(float(mask.sum()) * px_ha, 2),
        infer_timings_s=timings,
        total_infer_seconds=round(time.time() - t_all, 2),
    )
    for c in range(1, 11):
        n = int((lab_s == c).sum())
        stats[CLASS_NAMES[c]] = dict(
            cn=CLASS_NAMES_CN[c], px=n, ha=round(n * px_ha, 2),
            pct=round(100.0 * n / max(1, int(mask.sum())), 2),
        )
    with open(os.path.join(out_dir, "stats.json"), "w", encoding="utf-8") as sf:
        json.dump(stats, sf, ensure_ascii=False, indent=1)
    print(f"Optimised full-scene inference done in {stats['total_infer_seconds']}s -> {out_dir}", flush=True)
    return stats
