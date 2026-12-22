r"""Alg. 1: fixed-width WL (SGC-style) feature aggregation.

Drop-in, memory-light replacement for BONSAI's `compute_wl_representations`.

* norm="bonsai" reproduces BONSAI exactly:  S = D^-1 (A+I) D^-1,  D = rowsum(A+I)
  (NOTE: this is NOT row-stochastic, so embedding norms shrink with neighbour
  degree. Kept for a faithful comparison; ablate against "rw" / "sym".)
* norm="rw"  :  S = D^-1 (A+I)            (row-stochastic, scale preserving)
* norm="sym" :  S = D^-1/2 (A+I) D^-1/2   (GCN / SGC normalisation)

Efficiency: S is never materialised (no lil, no torch_sparse). Scalings are
applied as vectors around a single CSR matmul, A@Y + Y replaces (A+I)@Y.
Optional Gaussian random projection is applied BEFORE propagation; this is
exact because propagation is linear:  S^h (X R) == (S^h X) R.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def edge_index_to_csr(edge_index, n: int) -> sp.csr_matrix:
    r"""(2, m) edge_index (numpy or torch) -> CSR adjacency, unit weights.
    Duplicate edges are summed, exactly like BONSAI's coo_array(...).tocsr().
    """
    if hasattr(edge_index, "cpu"):
        edge_index = edge_index.cpu().numpy()
    row, col = np.asarray(edge_index[0]), np.asarray(edge_index[1])
    w = np.ones(len(row), dtype=np.float32)
    return sp.coo_matrix((w, (row, col)), shape=(n, n)).tocsr()


def _to_numpy(x):
    if hasattr(x, "cpu"):  # torch tensor
        x = x.cpu().numpy()
    return x


def random_projection(x, proj_dim: int, seed: int = 0) -> np.ndarray:
    r"""Gaussian JL projection d -> proj_dim (works for dense or scipy-sparse x)."""
    d = x.shape[1]
    if proj_dim >= d:
        return np.asarray(x.todense() if sp.issparse(x) else x, dtype=np.float32)
    rng = np.random.default_rng(seed)
    R = rng.standard_normal((d, proj_dim), dtype=np.float32) / np.sqrt(proj_dim)
    out = x @ R
    return np.asarray(out, dtype=np.float32)


def wl_aggregate(
    x,
    adj: sp.spmatrix,
    h: int = 1,
    norm: str = "bonsai",
    proj_dim: int | None = None,
    seed: int = 0,
    concat: bool = False,
) -> np.ndarray:
    r"""Compute z = S^h X (optionally projected first).

    Params:
    x: (n, d) np.ndarray | scipy sparse | torch.Tensor node features
    adj: scipy sparse (n, n) adjacency (symmetric, no need to add self loops)
    h: propagation depth (h=1 matches BONSAI)
    norm: "bonsai" | "rw" | "sym"
    proj_dim: if set (< d), random-project features to this width first
    concat: if True return [S X, S^2 X, ..., S^h X] instead of S^h X
    returns: float32 (n, d') array  (d' = proj_dim or d, times h if concat)
    """
    x = _to_numpy(x)
    if proj_dim is not None:
        z = random_projection(x, proj_dim, seed)
    else:
        z = np.asarray(x.todense() if sp.issparse(x) else x, dtype=np.float32)

    A = adj.tocsr().astype(np.float32)
    d = np.asarray(A.sum(axis=1)).ravel() + 1.0  # rowsum(A + I) >= 1, no zero rows
    if norm == "bonsai":
        left = right = (1.0 / d).astype(np.float32)
    elif norm == "rw":
        left, right = (1.0 / d).astype(np.float32), None
    elif norm == "sym":
        left = right = (1.0 / np.sqrt(d)).astype(np.float32)
    else:
        raise ValueError(f"unknown norm {norm!r}")

    outs = []
    for _ in range(h):
        y = z * right[:, None] if right is not None else z
        z = left[:, None] * (A @ y + y)  # (A + I) @ y without building A + I
        outs.append(z)
    return np.concatenate(outs, axis=1) if concat else z
