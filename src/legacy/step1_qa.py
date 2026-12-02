"""step1_qa.py — per-strip radiometric QA + quicklooks + bad-band detection.

For every strip: one sequential BSQ pass computing per-band statistics (mean, std,
min, max, fraction negative, fraction > 1, fraction exactly zero/NaN) plus a small
random pixel sample used later for covariance/PCA.  Writes:
  cache/qa_stats.json        per-strip band statistics
  cache/sample_<strip>.npy   (n_pix, 272) float32 random-pixel spectra
  qa/<strip>_ql.png          pseudo-natural-colour quicklook
  qa/<strip>_stats.png       mean spectrum + per-band std
"""
import os
import json
import time
import numpy as np

import rslib as R

rng = np.random.default_rng(0)
NSAMP = 60000


def qa_one(cube):
    t0 = time.time()
    B, L, S = cube.bands, cube.lines, cube.samples
    mean = np.zeros(B); sq = np.zeros(B)
    mn = np.full(B, np.inf); mx = np.full(B, -np.inf)
    neg = np.zeros(B); gt1 = np.zeros(B); zero = np.zeros(B); nonfin = np.zeros(B)
    npix = L * S
    idx = rng.choice(npix, size=min(NSAMP, npix), replace=False)
    # ---- one full pass, band by band (BSQ => contiguous per band) ----
    for b in range(B):
        band = np.asarray(cube.mm[b])           # (L,S) float32 view -> copy
        flat = band.ravel()
        fin = np.isfinite(flat)
        v = flat[fin]
        mean[b] = v.mean(); sq[b] = (v * v).mean()
        mn[b] = v.min(); mx[b] = v.max()
        neg[b] = np.mean(v < 0); gt1[b] = np.mean(v > 1.0)
        zero[b] = np.mean(v == 0); nonfin[b] = 1.0 - fin.mean()
        if b == 0:
            samp = np.empty((idx.size, B), dtype=np.float32)
        samp[:, b] = flat[idx]
    std = np.sqrt(np.maximum(sq - mean ** 2, 0))
    stats = dict(stem=cube.stem, lines=L, samples=S, bands=B, npix=npix,
                 dt=(cube.dx, cube.dy), bbox=cube.bbox, wl=cube.wl.tolist(),
                 mean=mean.tolist(), std=std.tolist(), min=mn.tolist(), max=mx.tolist(),
                 neg=neg.tolist(), gt1=gt1.tolist(), zero=zero.tolist(), nonfin=nonfin.tolist(),
                 seconds=round(time.time() - t0, 1))
    np.save(os.path.join(R.CACHE, f"sample_{cube.stem}.npy"), samp)
    # ---- bad band flags: uninformative / saturated / non-finite ----
    bad = (std < 0.002) | (zero > 0.5) | (nonfin > 0.01) | (neg > 0.05)
    stats["bad_frac"] = float(bad.mean())
    stats["bad_bands"] = np.where(bad)[0].tolist()
    return stats, samp


def quicklook(cube, tag=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    step = 6
    rgbw = [640, 550, 470, 800]
    arr = cube.read_bands(rgbw)                       # (4, L, S)
    small = arr[:, ::step, ::step]
    rgb = np.stack([R.stretch(small[3]), R.stretch(small[0]), R.stretch(small[1])])
    R.rgb_png(os.path.join(R.QA, f"{cube.stem}{tag}_ql.png"), rgb,
              f"{cube.stem}  NIR-R-G  L={cube.lines} S={cube.samples}")

    fig, ax = plt.subplots(2, 1, figsize=(9, 4.2), dpi=110, sharex=True)
    # mean spectrum from decimated pixels
    m = arr[:, ::step, ::step].reshape(4, -1).mean(1)
    samp = np.load(os.path.join(R.CACHE, f"sample_{cube.stem}.npy"), mmap_mode="r")
    mu = np.asarray(samp).mean(0)
    ax[0].plot(cube.wl, mu, lw=0.9)
    ax[0].set_ylabel("mean refl.")
    ax[0].grid(alpha=.3)
    ax[0].set_title(f"{cube.stem} mean spectrum (n={samp.shape[0]})")
    ax[1].plot(cube.wl, np.asarray(samp).std(0), lw=0.7, color="k")
    for w in (760, 940, 1130):
        for a in ax:
            a.axvline(w, color="r", ls=":", lw=0.6)
    ax[1].set_ylabel("std"); ax[1].set_xlabel("wavelength (nm)"); ax[1].grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(os.path.join(R.QA, f"{cube.stem}{tag}_stats.png"), dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    all_stats = {}
    for s in R.STRIPS:
        c = R.Cube(s)
        print(c, flush=True)
        st, _ = qa_one(c)
        all_stats[s] = st
        print(f"   bad bands {len(st['bad_bands'])} ({st['bad_frac']*100:.1f}%) "
              f"mean={np.mean(st['mean']):.4f} range=[{np.min(st['min']):.3f},{np.max(st['max']):.3f}] "
              f"{st['seconds']}s", flush=True)
        quicklook(c)
    json.dump(all_stats, open(os.path.join(R.CACHE, "qa_stats.json"), "w"), indent=1)
    print("done")
