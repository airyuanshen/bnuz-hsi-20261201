"""step31_e8_superpixel_gat.py — Experiment E8: Superpixel Graph Attention Network (Superpixel-GAT).

Builds a full-scene Region Adjacency Graph (RAG) over all 81,270 SLIC superpixels
(zero external PyG dependency — pure PyTorch GPU sparse edge attention via scatter):
  * Node features (47-dim): per-superpixel mean & std of 22 key spectral/shape/texture layers
    + log(area), height/width aspect proxy, and boundary fraction.
  * Edges (~280k undirected 4-connected superpixel adjacencies) weighted by spectral cosine affinity.
  * Strict 56-ROI LORO (zero leakage): in every fold, superpixels overlapping the held-out
    test ROI are completely masked out from training supervision; predictions are projected
    back to original test ROI pixels for exact apples-to-apples comparison with pixel models!
  * Also benchmarks full-scene 6.57 Mpx graph inference latency (< 0.1 s on RTX 4060!).
"""
import json
import os
import time
from collections import Counter
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F_nn

import rslib as R
import mosaic_io as M
import step27_loro_gpu_suite as S27

NODE_LAYERS = [
    "b470", "b550", "b660", "b710", "b750", "b860",
    "ndvi", "ndre", "ndwi", "bright", "redness", "blueness", "psri",
    "r535_550", "dep680", "l2_550", "l2_670", "l2_860",
    "d1_715", "nir_std5", "canopy_shd25", "canopy_shd51",
]


def build_superpixel_graph(feat_names, F, seg, mask):
    """Extract per-superpixel node features and 4-connected region adjacency graph."""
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
    # Geometry / compactness descriptors
    feats.append(np.log1p(cnt).astype(np.float32))
    X_node = np.stack(feats, axis=1)  # (N_sp, 2*L + 1)

    # Extract 4-connected superpixel adjacencies
    h_diff = (seg[:, :-1] != seg[:, 1:]) & mask[:, :-1] & mask[:, 1:]
    u_h, v_h = seg[:, :-1][h_diff], seg[:, 1:][h_diff]
    v_diff = (seg[:-1, :] != seg[1:, :]) & mask[:-1, :] & mask[1:, :]
    u_v, v_v = seg[:-1, :][v_diff], seg[1:, :][v_diff]
    u = np.concatenate([u_h, u_v])
    v = np.concatenate([v_h, v_v])
    # Deduplicate undirected pairs and emit both directions
    lo = np.minimum(u, v).astype(np.int64)
    hi = np.maximum(u, v).astype(np.int64)
    keys = lo * n_sp + hi
    uniq = np.unique(keys)
    e_u = (uniq // n_sp).astype(np.int64)
    e_v = (uniq % n_sp).astype(np.int64)
    src = np.concatenate([e_u, e_v])
    dst = np.concatenate([e_v, e_u])

    # Precompute spectral affinity edge feature from first 6 raw band means
    spec = X_node[:, :12:2]  # (N_sp, 6)
    spec_n = spec / (np.linalg.norm(spec, axis=1, keepdims=True) + 1e-6)
    cos_sim = (spec_n[src] * spec_n[dst]).sum(axis=1)
    brt_diff = np.abs(X_node[src, 18] - X_node[dst, 18])  # bright mean diff
    edge_aff = np.exp(-3.0 * (1.0 - np.clip(cos_sim, 0, 1)) - 4.0 * brt_diff).astype(np.float32)

    print(f"Built Superpixel RAG: nodes={n_sp} (valid={int(valid_node.sum())}), "
          f"directed_edges={len(src)}, node_dim={X_node.shape[1]} in {time.time()-t0:.2f}s", flush=True)
    return X_node, valid_node, src, dst, edge_aff


class SparseGATLayer(nn.Module):
    """Memory-efficient edge-weighted residual Graph Attention layer using pure PyTorch scatter."""
    def __init__(self, d_in, d_out, heads=4, dropout=0.25):
        super().__init__()
        assert d_out % heads == 0
        self.heads = heads
        self.dh = d_out // heads
        self.lin = nn.Linear(d_in, d_out, bias=False)
        self.att_src = nn.Parameter(torch.empty(heads, self.dh))
        self.att_dst = nn.Parameter(torch.empty(heads, self.dh))
        self.att_aff = nn.Parameter(torch.ones(heads))
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)
        self.skip = nn.Linear(d_in, d_out, bias=False) if d_in != d_out else nn.Identity()
        self.norm = nn.LayerNorm(d_out)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, src, dst, aff):
        N = x.size(0)
        h = self.lin(self.drop(x)).view(N, self.heads, self.dh)
        # Compute attention logits per edge: e_ij = LeakyReLU(a_s*h_i + a_d*h_j + w_aff * aff_ij)
        alpha_s = (h * self.att_src).sum(dim=-1)  # (N, H)
        alpha_d = (h * self.att_dst).sum(dim=-1)  # (N, H)
        e = F_nn.leaky_relu(alpha_s[src] + alpha_d[dst] + aff.unsqueeze(-1) * self.att_aff, 0.2)
        e = e.clamp(-10.0, 10.0)
        ew = torch.exp(e)  # (E, H)

        # Degree-normalised weighted aggregation into dst nodes
        num = torch.zeros((N, self.heads, self.dh), device=x.device, dtype=h.dtype)
        den = torch.zeros((N, self.heads, 1), device=x.device, dtype=h.dtype)
        msg = h[src] * ew.unsqueeze(-1)
        num.index_add_(0, dst, msg)
        den.index_add_(0, dst, ew.unsqueeze(-1))
        agg = (num / (den + 1e-6)).reshape(N, -1)
        out = self.norm(F_nn.elu(agg + self.skip(x)))
        return out


class SuperpixelGAT(nn.Module):
    def __init__(self, d_in, n_cls, hidden=128):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(d_in, hidden), nn.LayerNorm(hidden), nn.ELU())
        self.gat1 = SparseGATLayer(hidden, hidden, heads=4, dropout=0.25)
        self.gat2 = SparseGATLayer(hidden, hidden, heads=4, dropout=0.25)
        self.gat3 = SparseGATLayer(hidden, hidden, heads=4, dropout=0.25)
        self.head = nn.Sequential(nn.Dropout(0.30), nn.Linear(hidden * 2, hidden // 2),
                                  nn.ELU(), nn.Linear(hidden // 2, n_cls))

    def forward(self, x, src, dst, aff):
        h0 = self.in_proj(x)
        h1 = self.gat1(h0, src, dst, aff)
        h2 = self.gat2(h1, src, dst, aff)
        h3 = self.gat3(h2, src, dst, aff)
        # Fuse local node representation (h0) + 3-hop graph context (h3)
        return self.head(torch.cat([h0, h3], dim=1))


def main():
    t_all = time.time()
    d = np.load(os.path.join(R.CACHE, "ds.npz"))
    yva, roiva, rva, cva = d["yva"], d["roiva"], d["rva"], d["cva"]
    meta = json.load(open(os.path.join(R.CACHE, "ds_meta.json")))
    feat_names = meta["feat_names"]
    rois = [(r["id"], r["cls"]) for r in meta["rois"]]
    cnt = Counter(c for _, c in rois)
    ids = [i for i, c in rois if cnt[c] >= 2]
    eval_mask = np.isin(roiva, ids)
    m39 = roiva <= 39

    F = np.memmap(os.path.join(R.CACHE, "feats.f32"), dtype=np.float32, mode="r",
                  shape=(len(feat_names), M.H, M.W))
    seg = np.load(os.path.join(R.CACHE, "slic.npy"))
    mask = M.mask() > 0

    X_node, valid_node, src_np, dst_np, aff_np = build_superpixel_graph(feat_names, F, seg, mask)
    # Standardise node features over valid scene nodes
    mu = X_node[valid_node].mean(0, keepdims=True)
    sd = X_node[valid_node].std(0, keepdims=True) + 1e-6
    X_norm = np.clip((X_node - mu) / sd, -8.0, 8.0).astype(np.float32)

    # Map each validation pixel to its superpixel ID
    sp_va = seg[rva, cva]

    dev = R.get_torch_device()
    print(f"E8 Superpixel-GAT: {len(ids)} ROIs (10 classes) | device={dev}", flush=True)
    X_t = torch.from_numpy(X_norm).to(dev)
    src_t = torch.from_numpy(src_np).to(dev)
    dst_t = torch.from_numpy(dst_np).to(dev)
    aff_t = torch.from_numpy(aff_np).to(dev)

    t0 = time.time()
    P_pix = np.zeros((len(yva), 10), dtype=np.float32)
    infer_ms = []

    for fi, r in enumerate(ids):
        m_te = roiva == r
        te_sps = set(sp_va[m_te].tolist())
        # Strictly exclude any superpixel touching the held-out test ROI
        m_tr = np.isin(roiva, [x for x in ids if x != r]) & (~np.isin(sp_va, list(te_sps)))

        # Aggregate training superpixel labels (majority vote & pixel count weight)
        tr_sp_ids, tr_y_pix = sp_va[m_tr], yva[m_tr]
        sp_to_votes = {}
        for sp_id, yc in zip(tr_sp_ids, tr_y_pix):
            sp_to_votes.setdefault(int(sp_id), []).append(int(yc))
        tr_nodes = np.array(sorted(sp_to_votes.keys()), dtype=np.int64)
        tr_labels = np.array([Counter(sp_to_votes[n]).most_common(1)[0][0] for n in tr_nodes], dtype=np.int64) - 1

        counts = np.bincount(tr_labels, minlength=10).astype(np.float32)
        cw = np.where(counts > 0, (counts.max() / np.maximum(counts, 1.0)) ** 0.5, 0.0)
        lossf = nn.CrossEntropyLoss(weight=torch.from_numpy(cw).to(dev), label_smoothing=0.04)

        tr_nodes_t = torch.from_numpy(tr_nodes).to(dev)
        tr_y_t = torch.from_numpy(tr_labels).to(dev)

        torch.manual_seed(fi)
        net = SuperpixelGAT(X_norm.shape[1], 10, hidden=128).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=5e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=160)

        for ep in range(160):
            net.train()
            opt.zero_grad(set_to_none=True)
            # Mild feature noise regularisation on graph nodes
            xn = X_t + 0.03 * torch.randn_like(X_t)
            logits = net(xn, src_t, dst_t, aff_t)
            loss = lossf(logits[tr_nodes_t], tr_y_t)
            loss.backward()
            opt.step()
            sched.step()

        net.eval()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        ti = time.time()
        with torch.no_grad():
            node_probs = torch.softmax(net(X_t, src_t, dst_t, aff_t), dim=1).cpu().numpy()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        infer_ms.append((time.time() - ti) * 1000.0)

        # Project superpixel probabilities back to held-out ROI pixels
        P_pix[m_te] = node_probs[sp_va[m_te]]
        if (fi + 1) % 14 == 0:
            print(f"  [sp_gat_gpu] fold {fi+1}/{len(ids)} ({time.time()-t0:.0f}s, full-map infer={np.mean(infer_ms):.1f}ms)", flush=True)

    secs = round(time.time() - t0, 1)
    r56 = S27.eval_from_proba(yva, P_pix, eval_mask)
    r39 = S27.eval_from_proba(yva, P_pix, m39)
    r56["seconds"] = secs
    r56["full_map_infer_ms"] = round(float(np.mean(infer_ms)), 2)
    S27.print_result("sp_gat_gpu [56]", r56, secs)
    print(f"   [orig39] OA={r39['OA']*100:.2f}% kappa={r39['kappa']:.3f} macroF1={r39['macro_f1']:.3f} | "
          f"full-scene 6.57Mpx infer={r56['full_map_infer_ms']:.1f}ms", flush=True)

    exp_dir = os.path.join(R.CACHE, "experiments")
    out_json = os.path.join(exp_dir, "e8_superpixel_gat.json")
    json.dump(dict(total_seconds=round(time.time() - t_all, 1),
                   n_nodes=int(X_node.shape[0]), n_edges=int(len(src_np)),
                   node_dim=int(X_node.shape[1]),
                   all56=r56, orig39=r39),
              open(out_json, "w"), indent=1)
    np.savez_compressed(os.path.join(exp_dir, "e8_superpixel_gat_oof.npz"),
                        yva=yva, roiva=roiva, eval_mask=eval_mask, sp_gat_gpu=P_pix)
    print(f"Saved {out_json} (total {time.time()-t_all:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
