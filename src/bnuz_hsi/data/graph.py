"""Superpixel Region Adjacency Graph (RAG) builder with disk caching for Superpixel-GAT."""
import os
import time
from typing import List, Tuple
import numpy as np

from bnuz_hsi.config import CACHE_DIR

NODE_LAYERS: Tuple[str, ...] = (
    "b470", "b550", "b660", "b710", "b750", "b860",
    "ndvi", "ndre", "ndwi", "bright", "redness", "blueness", "psri",
    "r535_550", "dep680", "l2_550", "l2_670", "l2_860",
    "d1_715", "nir_std5", "canopy_shd25", "canopy_shd51",
)


def build_or_load_superpixel_graph(
    feat_names: List[str],
    F: np.memmap,
    seg: np.ndarray,
    mask: np.ndarray,
    cache_dir: str = CACHE_DIR,
    force_rebuild: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build (or load cached) normalised superpixel RAG: (X_norm, valid_node, src, dst, edge_aff)."""
    cache_path = os.path.join(cache_dir, "sp_rag.npz")
    if (not force_rebuild) and os.path.exists(cache_path):
        d = np.load(cache_path)
        return d["X_norm"], d["valid_node"], d["src"], d["dst"], d["edge_aff"]

    t0 = time.time()
    n_sp = int(seg.max()) + 1
    seg_flat = seg.ravel()
    m_flat = mask.ravel().astype(np.float64)
    cnt = np.bincount(seg_flat, weights=m_flat, minlength=n_sp)
    valid_node = cnt > 0
    denom = np.maximum(cnt, 1.0)

    feats = []
    used_layers = [l for l in NODE_LAYERS if l in feat_names]
    for lname in used_layers:
        arr = np.nan_to_num(np.asarray(F[feat_names.index(lname)], dtype=np.float64).ravel())
        s1 = np.bincount(seg_flat, weights=arr * m_flat, minlength=n_sp)
        s2 = np.bincount(seg_flat, weights=(arr * arr) * m_flat, minlength=n_sp)
        mu = s1 / denom
        sd = np.sqrt(np.maximum(s2 / denom - mu * mu, 0.0))
        feats.append(mu.astype(np.float32))
        feats.append(sd.astype(np.float32))
    feats.append(np.log1p(cnt).astype(np.float32))
    X_node = np.stack(feats, axis=1)

    h_diff = (seg[:, :-1] != seg[:, 1:]) & mask[:, :-1] & mask[:, 1:]
    u_h, v_h = seg[:, :-1][h_diff], seg[:, 1:][h_diff]
    v_diff = (seg[:-1, :] != seg[1:, :]) & mask[:-1, :] & mask[1:, :]
    u_v, v_v = seg[:-1, :][v_diff], seg[1:, :][v_diff]
    u = np.concatenate([u_h, u_v])
    v = np.concatenate([v_h, v_v])
    lo = np.minimum(u, v).astype(np.int64)
    hi = np.maximum(u, v).astype(np.int64)
    uniq = np.unique(lo * n_sp + hi)
    e_u = (uniq // n_sp).astype(np.int64)
    e_v = (uniq % n_sp).astype(np.int64)
    src = np.concatenate([e_u, e_v])
    dst = np.concatenate([e_v, e_u])

    spec = X_node[:, :12:2]
    spec_n = spec / (np.linalg.norm(spec, axis=1, keepdims=True) + 1e-6)
    cos_sim = (spec_n[src] * spec_n[dst]).sum(axis=1)
    brt_diff = np.abs(X_node[src, 18] - X_node[dst, 18])
    edge_aff = np.exp(-3.0 * (1.0 - np.clip(cos_sim, 0.0, 1.0)) - 4.0 * brt_diff).astype(np.float32)

    mu = X_node[valid_node].mean(0, keepdims=True)
    sd = X_node[valid_node].std(0, keepdims=True) + 1e-6
    X_norm = np.clip((X_node - mu) / sd, -8.0, 8.0).astype(np.float32)

    np.savez_compressed(cache_path, X_norm=X_norm, valid_node=valid_node,
                        src=src, dst=dst, edge_aff=edge_aff)
    print(f"Built & cached Superpixel RAG -> {cache_path} "
          f"(nodes={n_sp}, edges={len(src)}, dim={X_norm.shape[1]}, {time.time()-t0:.2f}s)", flush=True)
    return X_norm, valid_node, src, dst, edge_aff
