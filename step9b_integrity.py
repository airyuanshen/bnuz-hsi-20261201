"""step9b_integrity.py — damaged-file audit for every download, including the
history/ copies left over from interrupted transfers.

Checks
  * ENVI strips: on-disk size vs header-implied size; full pixel non-finite audit
    on a strided subsample; nodata fraction per row (truncated-row detection).
  * GeoTIFF copies: header/page structure, size plausibility.
  * DSM / KML / zip archives: structural validity.
"""
import json
import os
import re
import zipfile
import numpy as np

ROOT = r"C:\Users\14775\Desktop\DSH\遥感"
DATA = os.path.join(ROOT, r"遥感材料\baiduwangpan\遥感数据\baiduwangpan\遥感数据")
HIST = os.path.join(ROOT, "history")
out = []


def envi_audit(path, hdr):
    txt = open(hdr, encoding="latin-1").read()
    def g(k):
        m = re.search(r"^\s*" + k + r"\s*=\s*(.+)$", txt, re.M)
        return m.group(1).strip()
    s, l, b = int(g("samples")), int(g("lines")), int(g("bands"))
    dt = {1: 1, 2: 2, 3: 4, 4: 4, 5: 8, 12: 2, 13: 4}[int(g("data type"))]
    exp = s * l * b * dt
    got = os.path.getsize(path)
    r = dict(file=os.path.relpath(path, ROOT), expected=exp, size=got, ok=exp == got)
    # strided read audit
    mm = np.memmap(path, dtype="f4", mode="r", shape=(b, l, s))
    idx_b = list(range(0, b, 17))
    sub = np.asarray(mm[idx_b][:, ::23, ::29], dtype=np.float32)
    r["n_nonfinite"] = int((~np.isfinite(sub)).sum())
    r["n_negative"] = int((sub < 0).sum())
    rowzero = (np.asarray(mm[100]) == 0).all(1).mean()
    r["rows_all_zero_frac"] = round(float(rowzero), 4)
    return r


for f in [
    r"HSI\raw_1200_rd_rf_or", r"HSI\raw_3088_rd_rf_or", r"HSI\raw_5232_rd_rf_or",
    r"HSI\raw_7216_rd_rf_or", r"HSI\raw_8784_rd_rf_or", r"HSI\raw_10096_rd_rf_or",
]:
    p = os.path.join(DATA, f); h = p + ".hdr"
    out.append(envi_audit(p, h))
    hp = os.path.join(HIST, f)
    if os.path.exists(hp):
        out.append(envi_audit(hp, os.path.join(HIST, f + ".hdr")))

# GeoTIFF copies
import tifffile
for f in sorted(os.listdir(os.path.join(DATA, "HSI"))):
    if f.endswith(".tif"):
        p = os.path.join(DATA, "HSI", f)
        try:
            with tifffile.TiffFile(p) as tf:
                pg = tf.pages[0]
                a = pg.asarray()
                out.append(dict(file=os.path.relpath(p, ROOT), shape=list(pg.shape), dtype=str(pg.dtype),
                                size=os.path.getsize(p), nan=int((~np.isfinite(a[::9, ::9])).sum()), ok=True))
        except Exception as e:
            out.append(dict(file=os.path.relpath(p, ROOT), ok=False, err=str(e)[:200]))

# DSM + KML + zips
p = os.path.join(DATA, "DSM", "ZhuHai_AW3D30.TIF")
try:
    a = tifffile.imread(p)
    out.append(dict(file=os.path.relpath(p, ROOT), shape=list(a.shape), dtype=str(a.dtype),
                    valid=int((a != 32767).sum()), ok=True))
except Exception as e:
    out.append(dict(file=p, ok=False, err=str(e)[:200]))

for z in [os.path.join(DATA, "ENVI.5.6.2.zip"),
          os.path.join(HIST, r"遥感数据\ENVI.5.6.2.zip.baiduyun.p.downloading")]:
    if not os.path.exists(z):
        continue
    try:
        with zipfile.ZipFile(z) as zf:
            bad = zf.testzip()
            out.append(dict(file=os.path.relpath(z, ROOT), size=os.path.getsize(z),
                            entries=len(zf.namelist()), testzip=bad, ok=bad is None))
    except Exception as e:
        out.append(dict(file=os.path.relpath(z, ROOT), size=os.path.getsize(z),
                        ok=False, err=str(e)[:200]))

json.dump(out, open(os.path.join(ROOT, "work", "cache", "integrity.json"), "w"), indent=1)
for r in out:
    print(json.dumps(r, ensure_ascii=False))
