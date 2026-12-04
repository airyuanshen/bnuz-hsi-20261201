"""e14_equal_vs_champ.py — compare champion_v3 weights vs equal weights on the SAME
OOF protocol that produced 97.43% (their e10 leaderboard inputs).

Arms of champion_v3: ms_ssrn_gpu (e7), sp_gat_gpu (e8), hsi_dinov3sat_rf (e9).
Evaluates on all-56-ROI LORO, the original 39-ROI subset, and the far>29 m subset,
with per-class PA/UA/F1, ROI-bootstrap 95% CI and a paired McNemar test.
"""
from __future__ import annotations

import json
import os

import numpy as np
from scipy.stats import binomtest

ROOT = os.environ.get("HSI_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
E = os.path.join(ROOT, "work", "cache", "experiments")
OUT = os.path.join(ROOT, "logs", "e14_equal_vs_champ.json")
NAMES = {1: "water", 2: "tree", 3: "grass", 4: "art_turf", 5: "asphalt", 6: "concrete",
         7: "building", 8: "red_track", 9: "sparse_veg", 10: "shadow"}


def load():
    z5 = np.load(os.path.join(E, "e5_loro_56rois_oof.npz"))
    z7 = np.load(os.path.join(E, "e7_catboost_mssrn_oof.npz"))
    z8 = np.load(os.path.join(E, "e8_superpixel_gat_oof.npz"))
    z9 = np.load(os.path.join(E, "e9_dino_oof.npz"))
    yva = z5["yva"]; roiva = z5["roiva"]; ev = z5["eval_mask"]
    arms = {}
    for z, keys in ((z7, ["ms_ssrn_gpu"]), (z8, ["sp_gat_gpu"]), (z9, ["hsi_dinov3sat_rf"])):
        for k in keys:
            a = np.asarray(z[k], dtype=np.float32)
            if a.ndim == 2 and a.shape[1] == 10 and a.shape[0] != 10:
                a = a.T
            assert a.shape[0] == 10, (k, a.shape)
            arms[k] = a
    return yva, roiva, ev, arms


def metrics(y, pred):
    cm = np.zeros((10, 10), np.int64)
    for t, p in zip(y, pred):
        cm[int(t) - 1, int(p) - 1] += 1
    n = cm.sum()
    oa = float(np.trace(cm) / n)
    pe = float((cm.sum(0) * cm.sum(1)).sum() / n ** 2)
    f1s, per = [], {}
    for i, c in enumerate(range(1, 11)):
        tp = cm[i, i]
        pa = tp / max(1, cm[i].sum()); ua = tp / max(1, cm[:, i].sum())
        f1 = 2 * pa * ua / max(1e-9, pa + ua)
        f1s.append(f1 if cm[i].sum() else np.nan)
        per[NAMES[c]] = dict(PA=round(float(pa), 3), UA=round(float(ua), 3),
                             F1=round(float(f1), 3), n=int(cm[i].sum()))
    return dict(OA=round(oa, 4), kappa=round(float((oa - pe) / (1 - pe)), 4),
                macro_F1=round(float(np.nanmean(f1s)), 4), per_class=per, cm=cm.tolist())


def mcnemar(y, a, b):
    ok_a, ok_b = (y == a), (y == b)
    n01, n10 = int((~ok_a & ok_b).sum()), int((ok_a & ~ok_b).sum())
    p = 1.0 if n01 + n10 == 0 else float(binomtest(n01, n01 + n10, 0.5).pvalue)
    return dict(b=n01, c=n10, p=round(p, 5))


def boot_ci(y, pred, roi, B=1000, seed=0):
    rs = np.random.default_rng(seed)
    ids = np.unique(roi)
    idx = {i: np.nonzero(roi == i)[0] for i in ids}
    oas = [(y[s] == pred[s]).mean() for s in
           (np.concatenate([idx[i] for i in rs.choice(ids, len(ids), replace=True)]) for _ in range(B))]
    return [round(float(np.percentile(oas, 2.5)), 4), round(float(np.percentile(oas, 97.5)), 4)]


def main():
    yva, roiva, ev, arms = load()
    # eval_mask -> pick evaluated pixels only
    m_all = ev.astype(bool) if ev.dtype != bool else ev
    idx56 = np.nonzero(m_all)[0]
    m39 = m_all & (roiva <= 39)
    idx39 = np.nonzero(m39)[0]
    # far>29 m: same rule as their leaderboard (no same-class ROI within 80 px)
    meta = json.load(open(os.path.join(ROOT, "work", "cache", "ds_meta.json")))
    rois = meta["rois"]
    close = set()
    for i in range(len(rois)):
        for j in range(i + 1, len(rois)):
            if rois[i]["cls"] == rois[j]["cls"]:
                if float(np.hypot(rois[i]["cy"] - rois[j]["cy"],
                                  rois[i]["cx"] - rois[j]["cx"])) < 80:
                    close.add(rois[i]["id"]); close.add(rois[j]["id"])
    mfar = m_all & ~np.isin(roiva, list(close))
    idxfar = np.nonzero(mfar)[0]

    def fuse(w):
        tot = sum(w.values())
        p = sum(w[k] * arms[k] for k in w) / tot
        return p

    schemes = {
        "champion_v3_0.4_0.3_0.3": {"ms_ssrn_gpu": 0.40, "sp_gat_gpu": 0.30, "hsi_dinov3sat_rf": 0.30},
        "champion_v4eq_1_1_1": {"ms_ssrn_gpu": 1.0, "sp_gat_gpu": 1.0, "hsi_dinov3sat_rf": 1.0},
        "ms_gat_0.5_0.5": {"ms_ssrn_gpu": 1.0, "sp_gat_gpu": 1.0},
    }
    res = {}
    for name, w in schemes.items():
        p = fuse(w)
        r = {}
        for tag, idx in (("all56", idx56), ("orig39", idx39), ("far29m", idxfar)):
            y = yva[idx]
            pred = p[:, idx].argmax(0) + 1
            m = metrics(y, pred)
            m["CI95"] = boot_ci(y, pred, roiva[idx])
            r[tag] = m
        res[name] = r
        print(f"{name:26s} all56 OA={r['all56']['OA']*100:.2f}% k={r['all56']['kappa']:.3f} "
              f"F1={r['all56']['macro_F1']:.3f} | orig39 {r['orig39']['OA']*100:.2f}% | "
              f"far29m {r['far29m']['OA']*100:.2f}%", flush=True)

    # paired test equal vs champion
    pc = fuse(schemes["champion_v3_0.4_0.3_0.3"]); pe = fuse(schemes["champion_v4eq_1_1_1"])
    for tag, idx in (("all56", idx56), ("orig39", idx39), ("far29m", idxfar)):
        y = yva[idx]
        res.setdefault("mcnemar_eq_vs_champ", {})[tag] = mcnemar(
            y, pc[:, idx].argmax(0) + 1, pe[:, idx].argmax(0) + 1)
    print("\nMcNemar (equal vs champion):", json.dumps(res["mcnemar_eq_vs_champ"]), flush=True)
    res["arms_available"] = list(arms)
    res["n_px"] = dict(all56=int(len(idx56)), orig39=int(len(idx39)), far29m=int(len(idxfar)),
                       close_rois=sorted(close))
    json.dump(res, open(OUT, "w"), indent=1)
    print("json ->", OUT, flush=True)
    for tag in ("all56", "orig39", "far29m"):
        m = res["champion_v4eq_1_1_1"][tag]
        print(f"\n[equal-weights · {tag}] OA={m['OA']*100:.2f}% F1={m['macro_F1']:.3f}")
        for c, v in m["per_class"].items():
            print(f"   {c:12s} PA={v['PA']:.3f} UA={v['UA']:.3f} F1={v['F1']:.3f} n={v['n']}")


if __name__ == "__main__":
    main()
