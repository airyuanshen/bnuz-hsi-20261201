"""Metrics computation and superpixel confidence-weighted majority smoothing."""
import numpy as np
from bnuz_hsi.config import CLASS_NAMES


def evaluate_probabilities(y_true_1based: np.ndarray, proba: np.ndarray, eval_mask=None) -> dict:
    if eval_mask is not None:
        y_true_1based = y_true_1based[eval_mask]
        proba = proba[eval_mask]
    pred = proba.argmax(axis=1) + 1
    cm = np.zeros((10, 10), dtype=np.int64)
    for t, q in zip(y_true_1based, pred):
        cm[int(t) - 1, int(q) - 1] += 1
    n = int(cm.sum())
    po = float(np.trace(cm) / max(n, 1))
    pe = float((cm.sum(0) * cm.sum(1)).sum() / max(n * n, 1))
    kappa = (po - pe) / max(1.0 - pe, 1e-9)
    per, f1s = {}, []
    for i, c in enumerate(range(1, 11)):
        sup = int(cm[i].sum())
        tp = int(cm[i, i])
        pred_tot = int(cm[:, i].sum())
        pa = tp / max(1, sup)
        ua = tp / max(1, pred_tot)
        f1 = 2 * pa * ua / max(1e-9, pa + ua)
        per[CLASS_NAMES[c]] = dict(PA=round(pa, 3), UA=round(ua, 3), F1=round(f1, 3), n=sup)
        if sup > 0:
            f1s.append(f1)
    return dict(
        OA=round(po, 4),
        kappa=round(kappa, 4),
        macro_f1=round(float(np.mean(f1s)) if f1s else 0.0, 4),
        n_eval=n,
        per_class=per,
        cm=cm.tolist(),
    )


def superpixel_vote_smooth(lab: np.ndarray, maxp: np.ndarray, seg: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Confidence-weighted superpixel majority voting (uses only maxp, zero extra 10-ch buffer!)."""
    n_sp = int(seg.max()) + 1
    lab_f = lab.ravel()
    keys = seg.ravel().astype(np.int64) * 11 + lab_f
    w = maxp.ravel().astype(np.float64)
    w[lab_f == 0] = 0.0
    cnt = np.bincount(keys, weights=w, minlength=n_sp * 11).reshape(n_sp, 11)
    best = cnt[:, 1:].argmax(axis=1) + 1
    ok = cnt[:, 1:].max(axis=1) > 0
    sp = np.where(ok, best, 0).astype(np.int8)
    out = sp[seg]
    out[~mask] = 0
    return out
