"""probe_vram.py — measure peak VRAM for every GPU stage of the pipeline, using the
exact production hyper-parameters (batch sizes, patch sizes, model widths).

    python scripts/probe_vram.py            # ~3 min on one A800

Writes logs/vram_probe.json and prints a table.  Nothing is trained to convergence;
each stage runs a couple of real forward/backward steps so allocator peaks are real.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import torch

OUT = os.environ.get("HSI_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/logs/vram_probe.json"
os.environ.setdefault("PYTHONPATH", os.environ.get("HSI_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/code/src")

from bnuz_hsi.config import PATCH_LAYERS_12                      # noqa: E402
from bnuz_hsi.models.networks import (CNN2D, MultiScaleSSRN,     # noqa: E402
                                      ResMLP, SuperpixelGAT)

dev = torch.device("cuda")
RES = {"gpu": torch.cuda.get_device_name(0),
       "total_GiB": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1),
       "stages": {}}


def peak(fn, tag, **meta):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    extra = fn()
    torch.cuda.synchronize()
    dt = time.time() - t0
    a = torch.cuda.max_memory_allocated() / 2**30
    r = torch.cuda.max_memory_reserved() / 2**30
    RES["stages"][tag] = dict(peak_allocated_GiB=round(a, 2), peak_reserved_GiB=round(r, 2),
                              seconds=round(dt, 1), **meta, **(extra or {}))
    print(f"{tag:34s} alloc={a:5.2f} GiB  reserved={r:5.2f} GiB  {dt:5.1f}s  {meta}", flush=True)


def cnn_step(cls, in_ch, ps, bs, epochs_tag, **kw):
    def _():
        net = cls(in_ch=in_ch, n_cls=10, **kw).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
        scaler = torch.amp.GradScaler("cuda", enabled=True)
        lossf = torch.nn.CrossEntropyLoss()
        x = torch.randn(bs, in_ch, ps, ps, device=dev)
        y = torch.randint(0, 10, (bs,), device=dev)
        for _i in range(3):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=True):
                loss = lossf(net(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        n = sum(p.numel() for p in net.parameters())
        return {"params_M": round(n / 1e6, 2)}
    return _


def resmlp_step():
    X = np.random.randn(4000, 70).astype(np.float32)
    y = np.random.randint(0, 10, (4000,)).astype(np.int64)

    def _():
        net = ResMLP(d_in=70, n_cls=10).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
        x = torch.from_numpy(X[:512]).to(dev)
        t = torch.from_numpy(y[:512]).to(dev)
        lossf = torch.nn.CrossEntropyLoss()
        for _i in range(3):
            opt.zero_grad(set_to_none=True)
            scaler = torch.amp.GradScaler("cuda", enabled=True)
            with torch.amp.autocast("cuda", enabled=True):
                loss = lossf(net(x), t)
            loss.backward()
            opt.step()
        return {"params_M": round(sum(p.numel() for p in net.parameters()) / 1e6, 2),
                "batch": 512}
    return _


def gat_step(n_nodes=81270, hidden=128, n_edges=400000):
    src = torch.randint(0, n_nodes, (n_edges,), device=dev)
    dst = torch.randint(0, n_nodes, (n_edges,), device=dev)
    aff = torch.rand(n_edges, device=dev)
    X = torch.randn(n_nodes, 70, device=dev)
    yv = np.random.randint(0, 10, (3000,)).astype(np.int64)
    vmask = torch.randperm(n_nodes, device=dev)[:3000]
    yt = torch.from_numpy(yv).to(dev)

    def _():
        net = SuperpixelGAT(70, 10, hidden=hidden).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
        lossf = torch.nn.CrossEntropyLoss()
        for _i in range(3):
            opt.zero_grad(set_to_none=True)
            out = net(X, src, dst, aff)
            loss = lossf(out[vmask], yt)
            loss.backward()
            opt.step()
        return {"nodes": n_nodes, "edges": n_edges,
                "params_M": round(sum(p.numel() for p in net.parameters()) / 1e6, 2)}
    return _


def dino_step(model_name="vit_large_patch16_dinov3.sat493m", tile=512, bs=4):
    def _():
        import timm
        m = timm.create_model(model_name, pretrained=True, num_classes=0).to(dev).eval()
        x = torch.rand(bs, 3, tile, tile, device=dev)
        with torch.inference_mode(), torch.amp.autocast("cuda", enabled=True):
            for _i in range(2):
                out = m.forward_features(x)
        return {"tile": tile, "batch": bs, "tokens": int(out.shape[1]),
                "dim": int(out.shape[-1]),
                "params_M": round(sum(p.numel() for p in m.parameters()) / 1e6, 1)}
    return _


def main():
    print(f"GPU: {RES['gpu']}  total {RES['total_GiB']} GiB", flush=True)
    print("torch", torch.__version__, "cuda", torch.version.cuda, flush=True)
    print(f"patch layers ({len(PATCH_LAYERS_12)}):", PATCH_LAYERS_12, flush=True)
    peak(cnn_step(CNN2D, 12, 9, 256, "cnn2d"), "train_cnn2d_9x9_bs256")
    peak(cnn_step(MultiScaleSSRN, 12, 29, 256, "ms_ssrn"), "train_ms_ssrn_29x29_bs256")
    peak(resmlp_step(), "train_resmlp_70d_bs512")
    peak(gat_step(), "train_sp_gat_81270nodes")
    for bs in (2, 4, 8):
        try:
            peak(dino_step(bs=bs), f"infer_dinov3sat_512_bs{bs}")
        except Exception as e:
            RES["stages"][f"infer_dinov3sat_512_bs{bs}"] = {"error": f"{type(e).__name__}: {e}"[:200]}
            print("dino bs", bs, "failed:", type(e).__name__, flush=True)
    json.dump(RES, open(OUT, "w"), indent=1)
    print("\n== summary ==")
    worst = max([v.get("peak_allocated_GiB", 0) for v in RES["stages"].values()] or [0])
    print(f"worst stage peak: {worst:.2f} GiB  ->  a 16 GiB card is "
          f"{'enough' if worst < 14 else 'tight'}")
    print("json ->", OUT)


if __name__ == "__main__":
    main()
