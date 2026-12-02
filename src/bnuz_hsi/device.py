"""Unified GPU/CPU device selection, Windows VC++ DLL preload, and zero-warning wrappers."""
import ctypes
import logging
import os
import warnings
import numpy as np

# Silence known harmless third-party warnings without hiding RuntimeWarnings
logging.getLogger("tifffile").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", message="The least populated class in y has only .* members")
warnings.filterwarnings("ignore", message=".*`probability` parameter was deprecated.*")
warnings.filterwarnings("ignore", message="Solver terminated early.*")
warnings.filterwarnings("ignore", message=".*cache-system uses symlinks.*")

_XGB_CUDA_OK = None
_CB_TASK_TYPE = None


def preload_windows_vcrt():
    """Preload System32 VC++ DLLs before Anaconda's older 14.29 copies can break torch c10.dll."""
    if os.name != "nt":
        return
    sys32 = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32")
    for dll in ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll"):
        p = os.path.join(sys32, dll)
        if os.path.exists(p):
            try:
                ctypes.WinDLL(p)
            except OSError:
                pass


def requested_device() -> str:
    return os.environ.get("BNUZ_DEVICE", "auto").strip().lower()


def get_torch_device(cpu_threads: int = 10):
    preload_windows_vcrt()
    import torch
    req = requested_device()
    if req == "cpu":
        torch.set_num_threads(cpu_threads)
        return torch.device("cpu")
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        return torch.device("cuda")
    if req == "cuda":
        raise RuntimeError("BNUZ_DEVICE=cuda requested, but torch.cuda.is_available() is False")
    torch.set_num_threads(cpu_threads)
    return torch.device("cpu")


def get_xgb_device() -> str:
    global _XGB_CUDA_OK
    req = requested_device()
    if req == "cpu":
        return "cpu"
    if _XGB_CUDA_OK is None:
        try:
            import xgboost as xgb
            X = np.zeros((4, 2), dtype=np.float32)
            y = np.array([0, 1, 0, 1], dtype=np.int32)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                m = xgb.XGBClassifier(n_estimators=1, max_depth=1, tree_method="hist",
                                      device="cuda", verbosity=0)
                m.fit(X, y)
                fell_back = any(
                    "No visible GPU" in str(w.message) or "changed from GPU to CPU" in str(w.message)
                    for w in caught
                )
            _XGB_CUDA_OK = not fell_back
        except Exception:
            _XGB_CUDA_OK = False
    if _XGB_CUDA_OK:
        return "cuda"
    if req == "cuda":
        raise RuntimeError("BNUZ_DEVICE=cuda requested, but XGBoost CUDA is unavailable")
    return "cpu"


def xgb_params(**kwargs) -> dict:
    dev = get_xgb_device()
    p = dict(tree_method="hist", device=dev)
    if dev == "cpu":
        p["n_jobs"] = kwargs.pop("n_jobs", 10)
    else:
        kwargs.pop("n_jobs", None)
    p.update(kwargs)
    return p


def xgb_predict_proba(clf, X: np.ndarray) -> np.ndarray:
    import xgboost as xgb
    dm = xgb.DMatrix(np.ascontiguousarray(X, dtype=np.float32))
    p = clf.get_booster().predict(dm)
    if p.ndim == 1:
        p = np.stack([1.0 - p, p], axis=1)
    return p


def xgb_predict(clf, X: np.ndarray) -> np.ndarray:
    p = xgb_predict_proba(clf, X)
    return np.asarray(clf.classes_)[p.argmax(axis=1)]


def get_catboost_task() -> str:
    """Zero-allocation CUDA check for CatBoost GPU without reserving a second VRAM pool."""
    global _CB_TASK_TYPE
    req = requested_device()
    if req == "cpu":
        return "CPU"
    if _CB_TASK_TYPE is None:
        try:
            preload_windows_vcrt()
            import torch
            import catboost  # noqa: F401
            _CB_TASK_TYPE = "GPU" if torch.cuda.is_available() else "CPU"
        except Exception:
            _CB_TASK_TYPE = "CPU"
    return _CB_TASK_TYPE
