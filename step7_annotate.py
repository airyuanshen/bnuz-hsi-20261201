"""step7_annotate.py — per-cluster physical diagnostics, for cluster -> class naming.

Prints one compact table row per cluster with spectral diagnostics computed from
the saved mean spectra, plus the spatial footprint (centroid, bbox, fraction of
pixels on water-like/low-albedo ground), so clusters can be named defensibly.
"""
import json
import os
import numpy as np
import rslib as R
import mosaic_io as M

st = json.load(open(os.path.join(R.CACHE, "cluster_stats.json")))
wl = np.array(st["spec_wl"])
K = st["K"]
lab = np.load(os.path.join(R.CACHE, "clusters.npy"))
mask = M.mask() > 0


def at(spec, w):
    return spec[np.argmin(np.abs(wl - w))]


def diag(spec):
    R470, R550, R660, R680, R700, R720 = (at(spec, w) for w in (470, 550, 660, 680, 700, 720))
    R750, R780, R860, R900 = (at(spec, w) for w in (750, 780, 860, 900))
    nirp = spec[(wl >= 780) & (wl <= 900)].mean()
    redamp = R780 - R680
    dep680 = 1 - R680 / max(R780, 1e-3)
    # first derivative around the red edge
    d = np.gradient(spec, wl)
    rem = wl[(wl > 680) & (wl < 780)]
    dm = d[(wl > 680) & (wl < 780)]
    slope_max = dm.max() if dm.size else 0
    lam_slope = rem[dm.argmax()] if dm.size else np.nan
    brt = spec.mean()
    return dict(blue=R470, green=R550, red=R660, d680=R680, re700=R700, re720=R720,
                nir=at(spec, 860), nirp=nirp, redamp=redamp, dep680=dep680,
                slopes=slope_max, lam=lam_slope, brt=brt,
                vis=nirp / max(brt, 1e-3))


rows = []
for k in range(K):
    v = st["clusters"][str(k)]
    spec = np.array(v["spec"])
    d = diag(spec)
    r, c = np.nonzero(lab == k)
    s = mask.sum()
    rows.append(dict(k=k, **v["feats"], **{f"d_{a}": b for a, b in d.items()},
                     n=v["n"], cx=int(c.mean()), cy=int(r.mean()),
                     r0=int(r.min()), r1=int(r.max()), c0=int(c.min()), c1=int(c.max())))

hdr = ("k  frac%  cx   cy  |  ndvi  ndre  reip  bright  redns blue |   d680   nir   nirp  redamp dep680"
       "  slopes lam   vis")
print(hdr)
for r_ in rows:
    print(f"{r_['k']:2d} {r_['n']/mask.sum()*100:5.1f} {r_['cx']:5d} {r_['cy']:5d} |"
          f" {r_['ndvi']:+.3f} {r_['ndre']:+.3f} {r_['reip']:6.1f} {r_['bright']:.3f} {r_['redness']:5.2f} {r_['blueness']:5.2f} |"
          f" {r_['d_d680']:.3f} {r_['d_nir']:.3f} {r_['d_nirp']:.3f} {r_['d_redamp']:+.3f} {r_['d_dep680']:+.3f}"
          f" {r_['d_slopes']*1000:6.2f} {r_['d_lam']:5.1f} {r_['d_vis']:.2f}")
json.dump(rows, open(os.path.join(R.CACHE, "cluster_diag.json"), "w"), indent=1)
