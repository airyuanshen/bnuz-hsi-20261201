"""Unified tabular classifier builders (RF, XGBoost GPU, CatBoost GPU, Calibrated SVM)."""
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight

from bnuz_hsi.device import get_catboost_task, xgb_params, xgb_predict_proba


def balanced_cap_indices(y: np.ndarray, cap_per_cls: int = 1800, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx_all = []
    for c in np.unique(y):
        ii = np.where(y == c)[0]
        if len(ii) > cap_per_cls:
            ii = rng.choice(ii, cap_per_cls, replace=False)
        idx_all.append(ii)
    out = np.concatenate(idx_all)
    rng.shuffle(out)
    return out


def sqrt_balanced_weights(y: np.ndarray) -> np.ndarray:
    return np.power(compute_sample_weight("balanced", y), 0.5)


def fit_rf(X: np.ndarray, y_zero_based: np.ndarray, n_estimators: int = 400):
    mdl = RandomForestClassifier(
        n_estimators=n_estimators, n_jobs=-1, min_samples_leaf=2,
        class_weight="balanced_subsample", random_state=0,
    )
    mdl.fit(X, y_zero_based)
    return mdl


def fit_xgb(X: np.ndarray, y_zero_based: np.ndarray, n_cls: int = 10, n_estimators: int = 300):
    import xgboost as xgb
    sw = sqrt_balanced_weights(y_zero_based)
    mdl = xgb.XGBClassifier(**xgb_params(
        n_estimators=n_estimators, max_depth=5, learning_rate=0.07, max_bin=128,
        subsample=0.80, colsample_bytree=0.35, colsample_bylevel=0.65,
        min_child_weight=5, reg_lambda=5.0, reg_alpha=0.5,
        objective="multi:softprob", num_class=n_cls, random_state=0, verbosity=0,
    ))
    mdl.fit(X, y_zero_based, sample_weight=sw)
    return mdl


def fit_catboost(X: np.ndarray, y_zero_based: np.ndarray, iterations: int = 600):
    from catboost import CatBoostClassifier
    sw = sqrt_balanced_weights(y_zero_based)
    task = get_catboost_task()
    extra = {"gpu_ram_part": 0.5} if task == "GPU" else {}
    mdl = CatBoostClassifier(
        iterations=iterations, depth=6, learning_rate=0.07, l2_leaf_reg=5.0,
        loss_function="MultiClass", task_type=task,
        allow_writing_files=False, random_seed=0, verbose=0, **extra,
    )
    mdl.fit(X, y_zero_based, sample_weight=sw)
    return mdl


def fit_svm(X: np.ndarray, y_zero_based: np.ndarray, cap_per_cls: int = 1800):
    sub = balanced_cap_indices(y_zero_based, cap_per_cls=cap_per_cls, seed=0)
    Xs, ys = X[sub], y_zero_based[sub]
    mu = Xs.mean(0, keepdims=True).astype(np.float32)
    sd = (Xs.std(0, keepdims=True) + 1e-6).astype(np.float32)
    base = SVC(kernel="rbf", C=100.0, gamma="scale", class_weight="balanced",
               max_iter=4000, cache_size=800, random_state=0)
    mdl = CalibratedClassifierCV(base, cv=3, ensemble=False)
    mdl.fit((Xs - mu) / sd, ys)
    return dict(clf=mdl, mu=mu, sd=sd)


def predict_proba_tabular(kind: str, obj, X: np.ndarray) -> np.ndarray:
    if kind == "xgb":
        return xgb_predict_proba(obj, X).astype(np.float32)
    if kind == "svm":
        Xn = (X - obj["mu"]) / obj["sd"]
        return obj["clf"].predict_proba(Xn).astype(np.float32)
    return obj.predict_proba(X).astype(np.float32)
