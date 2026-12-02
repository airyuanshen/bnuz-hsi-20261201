"""Per-strip radiometric quality assurance & bad-band detection."""
import json
import os
import time
import numpy as np

from bnuz_hsi.config import CACHE_DIR, STRIPS
from bnuz_hsi.data.envi import EnviStrip


def run_radiometric_qa(nsamp: int = 60000, cache_dir: str = CACHE_DIR) -> dict:
    """Single sequential BSQ pass per strip to compute band statistics and bad-band flags."""
    rng = np.random.default_rng(0)
    all_stats = {}
    for stem in STRIPS:
        cube = EnviStrip(stem)
        t0 = time.time()
        B, L, S = cube.bands, cube.lines, cube.samples
        mean = np.zeros(B)
        sq = np.zeros(B)
        mn = np.full(B, np.inf)
        mx = np.full(B, -np.inf)
        neg = np.zeros(B)
        gt1 = np.zeros(B)
        zero = np.zeros(B)
        nonfin = np.zeros(B)
        npix = L * S
        idx = rng.choice(npix, size=min(nsamp, npix), replace=False)
        samp = np.empty((idx.size, B), dtype=np.float32)

        for b in range(B):
            flat = np.asarray(cube.mm[b]).ravel()
            fin = np.isfinite(flat)
            v = flat[fin]
            mean[b] = v.mean()
            sq[b] = (v * v).mean()
            mn[b] = v.min()
            mx[b] = v.max()
            neg[b] = np.mean(v < 0)
            gt1[b] = np.mean(v > 1.0)
            zero[b] = np.mean(v == 0)
            nonfin[b] = 1.0 - fin.mean()
            samp[:, b] = flat[idx]

        std = np.sqrt(np.maximum(sq - mean ** 2, 0.0))
        bad = (std < 0.002) | (zero > 0.5) | (nonfin > 0.01) | (neg > 0.05)
        st = dict(
            stem=stem, lines=L, samples=S, bands=B, npix=npix,
            dt=(cube.dx, cube.dy), bbox=cube.bbox, wl=cube.wl.tolist(),
            mean=mean.tolist(), std=std.tolist(), min=mn.tolist(), max=mx.tolist(),
            neg=neg.tolist(), gt1=gt1.tolist(), zero=zero.tolist(), nonfin=nonfin.tolist(),
            bad_frac=float(bad.mean()), bad_bands=np.where(bad)[0].tolist(),
            seconds=round(time.time() - t0, 1),
        )
        np.save(os.path.join(cache_dir, f"sample_{stem}.npy"), samp)
        all_stats[stem] = st
        print(f"  [qa] {stem}: {B}x{L}x{S} | bad={len(st['bad_bands'])} ({st['bad_frac']*100:.1f}%) "
              f"mean={np.mean(st['mean']):.4f} ({st['seconds']}s)", flush=True)

    out_p = os.path.join(cache_dir, "qa_stats.json")
    json.dump(all_stats, open(out_p, "w"), indent=1)
    print(f"Saved QA stats -> {out_p}", flush=True)
    return all_stats
