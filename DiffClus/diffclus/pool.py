"""Diffusion-based candidate pool construction.

The candidate pool P = E ∪ KNN_K(diffused features) is built ONCE per
dataset, before training -- it depends only on (X, E), never on the
encoder. See methodology.md Section 4 for the theoretical justification
(cluster assumption: diffusion approximates "connected through dense
territory" better than a raw 1-hop edge).

Two variants are provided:
  - build_exact_pool: O(n^2 d) full pairwise KNN. Exact, but only
    tractable on small/medium graphs (up to a few tens of thousands
    of nodes on a modern GPU).
  - build_approx_pool: truncated-PPR + restricted KNN, O(n * M * d)
    for a bounded per-node candidate set M << n. Use this for large
    graphs (Physics, or anything beyond).
"""

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F


# ============================================================
# Shared: feature diffusion (used by both variants)
# ============================================================
@torch.no_grad()
def compute_ppr_diffusion(x, edge_index, num_nodes, alpha, k_hops, device):
    """Truncated personalized-PageRank-style diffusion:
        z_{t+1} = (1-alpha) * T @ z_t + alpha * x,  z_0 = x
    where T = D^{-1}(A+I) (row-normalized, self-loops added).
    """
    row, col = edge_index
    self_loop = torch.arange(num_nodes, device=device)
    row_sl = torch.cat([row, self_loop])
    col_sl = torch.cat([col, self_loop])
    deg = torch.zeros(num_nodes, device=device).index_add_(
        0, row_sl, torch.ones_like(row_sl, dtype=torch.float))
    deg_inv = 1.0 / deg.clamp(min=1)
    T = torch.sparse_coo_tensor(
        torch.stack([row_sl, col_sl]), deg_inv[row_sl], (num_nodes, num_nodes)
    ).coalesce()
    z = x
    for _ in range(k_hops):
        z = (1 - alpha) * torch.sparse.mm(T, z) + alpha * x
    return z


# ============================================================
# Exact variant: O(n^2 d) full pairwise KNN
# ============================================================
@torch.no_grad()
def knn_only_edges(z, knn_k, device, chunk_size=2048):
    """Chunked cosine-similarity KNN over the full node set. Chunking
    bounds peak memory, not total compute -- this is still O(n^2 d)."""
    n = z.size(0)
    z_norm = F.normalize(z, dim=-1)
    src_list, dst_list = [], []
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        sim_chunk = z_norm[start:end] @ z_norm.T
        rows = torch.arange(end - start, device=device)
        cols = torch.arange(start, end, device=device)
        sim_chunk[rows, cols] = -float("inf")
        topk = sim_chunk.topk(knn_k, dim=-1).indices
        src = torch.arange(start, end, device=device).unsqueeze(1).expand(-1, knn_k).reshape(-1)
        src_list.append(src)
        dst_list.append(topk.reshape(-1))
    knn_ei = torch.stack([torch.cat(src_list), torch.cat(dst_list)])
    return torch.unique(torch.cat([knn_ei, knn_ei.flip(0)], dim=1), dim=1)


def build_exact_pool(x, edge_index, num_nodes, device, alpha=0.15, k_hops=6, knn_k=10):
    """P = E ∪ KNN_K(diffused features). Exact, O(n^2 d)."""
    z = compute_ppr_diffusion(x, edge_index, num_nodes, alpha, k_hops, device)
    knn_ei = knn_only_edges(z, knn_k, device)
    return torch.unique(torch.cat([edge_index, knn_ei], dim=1), dim=1)


# ============================================================
# Approximate variant: truncated-mass PPR, O(n * M * d)
# ============================================================
def _truncate_csr_rows(M, top_m, eps):
    """Prune every row to at most top_m entries above eps. Applied after
    EVERY hop of the push-based diffusion -- this is what keeps fill-in
    bounded, not a one-shot cleanup at the end."""
    M = M.tocsr()
    M.data[M.data < eps] = 0.0
    M.eliminate_zeros()
    indptr, indices, data = M.indptr, M.indices, M.data
    new_data, new_indices, new_indptr = [], [], [0]
    for i in range(M.shape[0]):
        s, e = indptr[i], indptr[i + 1]
        ridx, rval = indices[s:e], data[s:e]
        if len(rval) > top_m:
            keep = np.argpartition(-rval, top_m)[:top_m]
            ridx, rval = ridx[keep], rval[keep]
        new_indices.append(ridx)
        new_data.append(rval)
        new_indptr.append(new_indptr[-1] + len(rval))
    idx = np.concatenate(new_indices) if new_indices else np.array([], dtype=np.int64)
    val = np.concatenate(new_data) if new_data else np.array([], dtype=np.float32)
    return sp.csr_matrix((val, idx, new_indptr), shape=M.shape)


def _csr_to_padded_tensors(M, top_m, device):
    M = M.tocsr()
    n = M.shape[0]
    cand_idx = -np.ones((n, top_m), dtype=np.int64)
    indptr, indices, data = M.indptr, M.indices, M.data
    for i in range(n):
        s, e = indptr[i], indptr[i + 1]
        w = min(e - s, top_m)
        if w > 0:
            order = np.argsort(-data[s:e])[:w]
            cand_idx[i, :w] = indices[s:e][order]
    return torch.from_numpy(cand_idx).to(device)


def sparse_truncated_reach(edge_index, num_nodes, alpha, n_hops, top_m, eps, device):
    """Truncated power-iteration PPR (scipy, CPU) -- each node ends up with
    at most top_m structurally-reachable candidates instead of all n."""
    row, col = edge_index.cpu().numpy()
    A = sp.coo_matrix((np.ones(len(row), dtype=np.float32), (row, col)), shape=(num_nodes, num_nodes))
    A = (A + sp.eye(num_nodes, dtype=np.float32)).tocsr()
    deg = np.asarray(A.sum(1)).flatten()
    deg[deg == 0] = 1
    T = sp.diags(1.0 / deg) @ A
    seed = sp.eye(num_nodes, format="csr", dtype=np.float32)
    mass = seed.copy()
    for _ in range(n_hops):
        mass = (1 - alpha) * (mass @ T) + alpha * seed
        mass = _truncate_csr_rows(mass, top_m, eps)
    return _csr_to_padded_tensors(mass, top_m, device)


@torch.no_grad()
def restricted_feature_knn(z, cand_idx, knn_k, device, chunk_size=4096):
    """KNN restricted to each node's structural candidate set (size <=
    top_m) instead of all n nodes. O(n * top_m * h)."""
    n, top_m = cand_idx.shape
    z_norm = F.normalize(z, dim=-1)
    k = min(knn_k, top_m)
    src_list, dst_list = [], []
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        idx_chunk = cand_idx[start:end]
        valid_mask = idx_chunk >= 0
        safe_idx = idx_chunk.clamp(min=0)
        z_cand = z_norm[safe_idx]
        sim = (z_norm[start:end].unsqueeze(1) * z_cand).sum(-1)
        sim = sim.masked_fill(~valid_mask, -float("inf"))
        topk_val, topk_pos = sim.topk(k, dim=-1)
        topk_idx = torch.gather(idx_chunk, 1, topk_pos)
        valid_topk = topk_val > -float("inf")
        rows = torch.arange(start, end, device=device).unsqueeze(1).expand(-1, k)
        src_list.append(rows[valid_topk])
        dst_list.append(topk_idx[valid_topk])
    return torch.stack([torch.cat(src_list), torch.cat(dst_list)])


def build_approx_pool(x, edge_index, num_nodes, device, alpha=0.15, k_hops=6,
                       push_top_m=32, push_eps=1e-4, knn_k=10, knn_chunk_size=4096):
    """P = E ∪ KNN_K(diffused features), with KNN search restricted to
    each node's truncated-PPR neighborhood. O(n * push_top_m * d)."""
    z = compute_ppr_diffusion(x, edge_index, num_nodes, alpha, k_hops, device)
    cand_idx = sparse_truncated_reach(edge_index, num_nodes, alpha, k_hops, push_top_m, push_eps, device)
    knn_ei = restricted_feature_knn(z, cand_idx, knn_k, device, knn_chunk_size)
    knn_ei_sym = torch.cat([knn_ei, knn_ei.flip(0)], dim=1)
    return torch.unique(torch.cat([edge_index, knn_ei_sym], dim=1), dim=1)
