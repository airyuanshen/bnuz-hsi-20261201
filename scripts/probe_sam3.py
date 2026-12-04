"""probe_sam3.py — capability + VRAM/time probe for SAM-family mask proposals on the
campus mosaic.  Nothing here touches the existing pipeline; it only writes a
quicklook PNG and a small npz under work/cache/.

    source scripts/env.sh && python scripts/probe_sam3.py            # auto
    python scripts/probe_sam3.py --tiles 4 --model facebook/sam3
"""
from __future__ import annotations

import argparse
import os
import time
import traceback

import numpy as np

CACHE = os.environ.get("HSI_WORK", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work")) + "/cache"


def report_env():
    print("== capability matrix ==", flush=True)
    for mod in ("torch", "transformers", "sam2", "segment_anything", "timm", "cv2", "tifffile"):
        try:
            m = __import__(mod)
            print(f"  {mod:18s} {getattr(m, '__version__', '?')}")
        except Exception as e:
            print(f"  {mod:18s} MISSING ({type(e).__name__})")
    try:
        import torch
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            print(f"  GPU                {p.name} {p.total_memory/2**30:.0f} GiB")
        else:
            print("  GPU                not visible")
    except Exception:
        pass
    for name in ("Sam3Model", "Sam3Processor", "Sam2Model", "SamModel"):
        try:
            import transformers
            print(f"  transformers.{name:14s} {'yes' if hasattr(transformers, name) else 'no'}")
        except Exception:
            break


def load_rgb(max_px=1200):
    """Global-stretched pseudo-RGB composite of the mosaic (reuses project helpers)."""
    import json
    import tifffile  # noqa: F401
    meta_p = os.path.join(CACHE, "mosaic_meta.json")
    meta = json.load(open(meta_p))
    H, W, B = meta["H"], meta["W"], meta["B"]
    wl = np.asarray(meta["wl"], float)
    cube = np.memmap(os.path.join(CACHE, "mosaic.f16"), dtype=np.float16, mode="r", shape=(B, H, W))
    mask = np.load(os.path.join(CACHE, "mosaic_mask.npy")) > 0
    idx = [int(np.argmin(np.abs(wl - w))) for w in (660, 550, 470)]
    arr = np.asarray(cube[idx], dtype=np.float32)
    out = np.zeros((H, W, 3), np.float32)
    for c in range(3):
        v = arr[c][mask]
        lo, hi = np.percentile(v, [2, 98])
        out[:, :, c] = np.clip((arr[c] - lo) / max(hi - lo, 1e-5), 0, 1)
    step = max(1, int(np.ceil(max(H, W) / max_px)))
    return (out[::step, ::step] * 255).astype(np.uint8), step, mask[::step, ::step]


def try_transformers_sam(rgb, model_id, tiles):
    """Automatic mask generation through transformers (SAM 2/3 share the API shape)."""
    import torch
    from PIL import Image
    from transformers import pipeline
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    pipe = pipeline("mask-generation", model=model_id, device=0 if dev == "cuda" else -1)
    print(f"  loaded {model_id} in {time.time()-t0:.1f}s on {dev}", flush=True)
    H, W = rgb.shape[:2]
    side = min(H, W)
    out = {"model": model_id, "tiles": []}
    for i in range(tiles):
        y = int((H - side) * i / max(1, tiles - 1)) if tiles > 1 else 0
        x = int((W - side) * i / max(1, tiles - 1)) if tiles > 1 else 0
        crop = Image.fromarray(rgb[y:y + side, x:x + side])
        t1 = time.time()
        res = pipe(crop, points_per_batch=64)
        dt = time.time() - t1
        n = len(res.get("masks", []) or [])
        print(f"  tile {i+1}/{tiles} ({y},{x},{side}) masks={n} {dt:.1f}s", flush=True)
        out["tiles"].append(dict(y=y, x=x, side=side, n_masks=n, seconds=round(dt, 1)))
        if torch.cuda.is_available():
            print(f"    peak VRAM {torch.cuda.max_memory_allocated()/2**30:.2f} GiB", flush=True)
        if i == 0:
            try:
                from PIL import ImageDraw
                ov = crop.convert("RGB")
                for m in (res.get("masks") or [])[:40]:
                    ov = Image.composite(Image.new("RGB", ov.size, (255, 40, 160)), ov,
                                         Image.fromarray((np.asarray(m) > 0).astype(np.uint8) * 90))
                ov.save(os.path.join(os.environ.get("HSI_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "logs", "sam3_quicklook.png"))
                print("    quicklook -> hsi/logs/sam3_quicklook.png", flush=True)
            except Exception:
                traceback.print_exc()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="facebook/sam3")
    ap.add_argument("--tiles", type=int, default=3)
    ap.add_argument("--max-px", type=int, default=1200)
    a = ap.parse_args()
    report_env()
    if not os.path.exists(os.path.join(CACHE, "mosaic.f16")):
        print("!! mosaic cache missing — run `python main.py mosaic` first", flush=True)
        return 1
    rgb, step, _ = load_rgb(a.max_px)
    print(f"  composite {rgb.shape} (mosaic downsample x{step})", flush=True)
    for mid in (a.model, "facebook/sam2.1-hiera-large", "facebook/sam2.1-hiera-tiny"):
        try:
            info = try_transformers_sam(rgb, mid, a.tiles)
            np.save(os.path.join(CACHE, "sam3_probe.npz"), np.array([info], dtype=object))
            print("PROBE OK:", mid, flush=True)
            return 0
        except Exception as e:
            print(f"  {mid} -> {type(e).__name__}: {str(e)[:200]}", flush=True)
    print("no SAM backbone could be loaded; see capability matrix above", flush=True)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
