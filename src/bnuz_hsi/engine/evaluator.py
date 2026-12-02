"""Zero-leakage Leave-One-ROI-Out (LORO) metrics and ensemble probability evaluation utilities."""
from typing import Dict
import numpy as np
from sklearn.metrics import cohen_kappa_score, confusion_matrix

from bnuz_hsi.config import CLASS_NAMES


def eval_from_proba(y_true_1based: np.ndarray, P: np.ndarray, eval_mask: np.ndarray) -> dict:
    """Compute OA, Cohen's kappa, Macro-F1, and per-class PA/UA/F1 from (N, 10) probabilities."""
    yt = y_true_1based[eval_mask]
    yp = P[eval_mask].argmax(axis=1) + 1
    cls = sorted(np.unique(yt).tolist())
    cm = confusion_matrix(yt, yp, labels=cls)
    oa = float((yt == yp).mean())
    kap = float(cohen_kappa_score(yt, yp))
    pa = np.diag(cm) / np.maximum(cm.sum(1), 1)
    ua = np.diag(cm) / np.maximum(cm.sum(0), 1)
    f1 = 2 * pa * ua / np.maximum(pa + ua, 1e-9)
    per = {
        CLASS_NAMES[c]: dict(PA=round(float(p), 3), UA=round(float(u), 3), F1=round(float(f), 3))
        for c, p, u, f in zip(cls, pa, ua, f1)
    }
    return dict(
        OA=round(oa, 4),
        kappa=round(kap, 4),
        macro_f1=round(float(f1.mean()), 4),
        per_class=per,
        n_eval_px=int(eval_mask.sum()),
    )


def blend_oof_proba(oof_dict: Dict[str, np.ndarray], weights: Dict[str, float]) -> np.ndarray:
    """Weighted probability blend across named out-of-fold probability arrays."""
    total_w = sum(weights.values())
    out = None
    for k, w in weights.items():
        arr = oof_dict[k]
        if out is None:
            out = (w / total_w) * arr.astype(np.float32)
        else:
            out += (w / total_w) * arr.astype(np.float32)
    return out
