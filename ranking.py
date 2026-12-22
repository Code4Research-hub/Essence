r"""Alg. 5 + Alg. 7: per-cluster centrality ranking and cluster order.

score s_v = rho_feat(v) + lam * (1 - rho_struct(v)),  sorted ASCENDING
  rho_feat   = percentile of the standardised-Euclidean distance to the own
               centroid within the cluster (low = typical)        [fixes sign]
  rho_struct = percentile of the global k-core number within the cluster
               (high = central, so it enters as 1 - rho)
Percentiles use average ranks (ties share a rank) because k-core values are
heavily tied; ties in the final score are broken by a seeded shuffle.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from numba import njit
from scipy.stats import rankdata

from birch_clustering import ClusterModel, member_distance


def clean_adj(adj: sp.spmatrix) -> sp.csr_matrix:
    r"""Symmetric-agnostic cleanup: drop self-loops, unit weights, sorted CSR."""
    a = adj.tocsr().astype(np.float32)
    a.setdiag(0)
    a.eliminate_zeros()
    a.data[:] = 1.0
    a.sort_indices()
    return a


@njit(cache=True)
def _kcore(indptr, indices):
    """Batagelj-Zaversnik O(n+m) core numbers. Needs a simple undirected CSR."""
    n = indptr.shape[0] - 1
    deg = np.empty(n, np.int64)
    md = 0
    for v in range(n):
        deg[v] = indptr[v + 1] - indptr[v]
        if deg[v] > md:
            md = deg[v]
    binc = np.zeros(md + 2, np.int64)
    for v in range(n):
        binc[deg[v]] += 1
    start = 0
    for d in range(md + 1):
        num = binc[d]
        binc[d] = start
        start += num
    pos = np.empty(n, np.int64)
    vert = np.empty(n, np.int64)
    for v in range(n):
        pos[v] = binc[deg[v]]
        vert[pos[v]] = v
        binc[deg[v]] += 1
    for d in range(md, 0, -1):
        binc[d] = binc[d - 1]
    binc[0] = 0
    for i in range(n):
        v = vert[i]
        for j in range(indptr[v], indptr[v + 1]):
            u = indices[j]
            if deg[u] > deg[v]:
                du = deg[u]
                pu = pos[u]
                pw = binc[du]
                w = vert[pw]
                if u != w:
                    pos[u] = pw
                    vert[pu] = w
                    pos[w] = pu
                    vert[pw] = u
                binc[du] += 1
                deg[u] -= 1
    return deg


def kcore(adj: sp.spmatrix) -> np.ndarray:
    r"""Core number of every node (computed once, globally)."""
    a = clean_adj(adj)
    return _kcore(a.indptr.astype(np.int64), a.indices.astype(np.int64))


def percentile_rank(x: np.ndarray) -> np.ndarray:
    r"""Average-rank percentile in (0, 1); ties share the mean rank."""
    return (rankdata(x, method="average") - 0.5) / len(x)


def rank_clusters(
    model: ClusterModel,
    z_pool: np.ndarray,
    pool: np.ndarray,
    core: np.ndarray,
    lam: float = 1.0,
    seed: int = 0,
):
    r"""Rank the members of every cluster, most central first.

    z_pool: (n_pool, d) features that were clustered; pool: (n_pool,) their global
    node ids; core: (N,) global core numbers. Returns list of k arrays of GLOBAL
    node ids, each sorted ascending by s_v (best exemplar first).
    """
    rng = np.random.default_rng(seed)
    dist = member_distance(z_pool, model)
    order = np.argsort(model.labels, kind="stable")
    bounds = np.concatenate([[0], np.cumsum(np.bincount(model.labels, minlength=model.k))])
    ranked = []
    for j in range(model.k):
        idx = order[bounds[j]:bounds[j + 1]]
        idx = idx[rng.permutation(len(idx))]
        rho_f = percentile_rank(dist[idx])
        rho_s = percentile_rank(core[pool[idx]])
        s = rho_f + lam * (1.0 - rho_s)
        ranked.append(pool[idx[np.argsort(s, kind="stable")]])
    return ranked


def cluster_order(ranked, core: np.ndarray, top: int = 5) -> np.ndarray:
    r"""Alg. 7: cluster indices by DESCENDING mean raw k-core of their top-ranked nodes.
    With hard per-cluster quotas this only decides tie-breaking / overlap claims."""
    kbar = np.array([core[r[:top]].mean() for r in ranked])
    return np.argsort(-kbar, kind="stable")
