r"""Alg. 4 + byte accounting that matches BONSAI's main.py.

Units
-----
Everything is tracked in *ints* (BONSAI's accounting unit); bytes = 2 * ints.
    ints(G') = sum_{v in V'} cost(v)  +  2 * |E'_undirected|
    cost(v)  = nnz(x_v) * mult   (sparse datasets)   |   nfeats * mult  (dense)
Full-graph size uses BONSAI's size():  (n*d*mx + m_directed*2) * 2  with
m_directed = edge_index.shape[1]  (so the full graph counts every edge twice
while the condensed graph counts unique undirected edges - kept for fidelity).
Because tree edges are real graph edges, they are a subset of the induced
edges, so the final edge set is the induced subgraph A[V', V'] and the ledger
below charges exactly that.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from numba import njit

# dtype passed to size() for the FULL graph (main.py)
FULL_DTYPE = {
    "cora": "int", "citeseer": "int", "flickr": "int",
    "ogbn-arxiv": "float", "reddit": "float", "pubmed": "float",
    "ogbn-products": "float",  # main.py leaves this as None (crash); float assumed
    "mag240m": "float",        # labeled-paper subgraph; fp16 on disk, accounted like the other float datasets
}
# per-node cost inside the selection loop: (mode, multiplier)
NODE_COST = {
    "cora": ("nnz", 1), "citeseer": ("nnz", 1),
    "flickr": ("nnz", 2),
    "pubmed": ("nnz", 3),  # intent of main.py; its literal path differs, see notes
    "ogbn-arxiv": ("dense", 2), "reddit": ("dense", 2), "ogbn-products": ("dense", 2),
    "mag240m": ("dense", 2),
}


def size(nnodes: int, nedges: int, feats: int, dtype: str = "int") -> int:
    r"""BONSAI's size(): bytes of a graph. nedges as BONSAI passes it."""
    if dtype not in ("int", "float"):
        raise ValueError(f"dtype must be 'int' or 'float', got {dtype!r}")
    mx = 1 if dtype == "int" else 2
    return (nnodes * feats * mx + nedges * 2) * 2


'''def target_ints(frac: float, dataset: str, n: int, m_directed: int, d: int) -> int:
    r"""Budget in ints = floor(frac * size_full / 2)."""
    return int(frac * size(n, m_directed, d, FULL_DTYPE[dataset]) / 2)
'''

def target_ints(frac, dataset, n, m_directed, d, costs=None, consistent=True):
    if consistent:
        assert costs is not None
        return int(frac * full_graph_ints(costs, m_directed))
    return int(frac * size(n, m_directed, d, FULL_DTYPE[dataset]) / 2)


def node_costs(x, dataset: str) -> np.ndarray:
    r"""Per-node feature cost in ints (int64, shape (n,))."""
    mode, mult = NODE_COST[dataset]
    if hasattr(x, "cpu"):
        x = x.cpu().numpy()
    n, d = x.shape
    if mode == "dense":
        return np.full(n, d * mult, dtype=np.int64)
    if sp.issparse(x):
        nnz = np.diff(sp.csr_matrix(x).indptr)
    else:
        nnz = np.count_nonzero(x, axis=1)
    return nnz.astype(np.int64) * mult


def estimate_node_budget(target: int, costs: np.ndarray) -> int:
    r"""Upper bound on n' (ignores edge cost, clamped to the graph size): used only
    to set the cluster cap. NOTE: with nnz-based costs the whole sparse graph can
    be cheaper than the budget (see full_graph_ints)."""
    return int(min(len(costs), max(1, target // max(float(np.mean(costs)), 1.0))))


def full_graph_ints(costs: np.ndarray, m_directed: int) -> int:
    r"""Ints of the entire graph under the selection-time accounting (undirected edges).
    If target_ints() >= this, the 'condensed' graph is the whole graph."""
    return int(costs.sum() + 2 * (m_directed // 2))


def max_clusters_rule(n_prime: int, cap: int = 512, div: int = 4) -> int:
    r"""max_clusters = min(cap, n'/div), at least 2."""
    return int(max(2, min(cap, n_prime // div)))


def apportion(w, total: int, gamma: float = 1.0, floor_each: int = 0, caps=None) -> np.ndarray:
    r"""Largest-remainder (Hamilton) apportionment of `total` ints over clusters.

    w: (k,) soft masses.  gamma<1 flattens toward small clusters.
    floor_each: guaranteed ints per cluster (reduced automatically if k*floor > total).
    caps: optional (k,) upper bounds; excess is redistributed to unsaturated clusters.
    Returns int64 array with sum == total (or sum(caps) if caps bind everywhere).
    """
    w = np.asarray(w, dtype=np.float64)
    k = len(w)
    p0 = np.power(np.maximum(w, 0.0), gamma)
    p0 = p0 / p0.sum() if p0.sum() > 0 else np.full(k, 1.0 / k)
    caps = None if caps is None else np.asarray(caps, dtype=np.int64)
    floor_each = int(min(floor_each, total // k))
    alloc = np.zeros(k, dtype=np.int64)
    free = np.ones(k, dtype=bool)
    remaining = int(total)
    for _ in range(k + 1):
        if remaining <= 0 or not free.any():
            break
        base = np.zeros(k, dtype=np.int64)
        if floor_each and alloc.sum() == 0:
            base[free] = floor_each
        rem_total = remaining - int(base.sum())
        p = np.where(free, p0, 0.0)
        p = p / p.sum() if p.sum() > 0 else free / free.sum()
        quota = rem_total * p
        part = np.floor(quota).astype(np.int64)
        left = rem_total - int(part.sum())
        order = np.argsort(-(quota - part), kind="stable")
        part[order[:left]] += 1
        trial = alloc + base + part
        if caps is None:
            alloc = trial
            remaining = int(total - alloc.sum())
            break
        over = trial > caps
        trial = np.minimum(trial, caps)
        alloc = trial
        remaining = int(total - alloc.sum())
        free = alloc < caps
        if not over.any():
            break
    return alloc


@njit(cache=True)
def _mark_and_count(indptr, indices, costs, inS, nodes, new_buf):
    r"""Mark the not-yet-selected nodes of `nodes` (first occurrence, in order) and count
    their cost. Returns (n_new, d_nodes, d_edges); new_buf[:n_new] holds the marked ids.
    Marking progressively makes every induced pair counted exactly once, and also skips
    duplicates inside `nodes` (same result as the former Python set + list)."""
    n_new = 0
    d_nodes = 0
    d_edges = 0
    for i in range(nodes.shape[0]):
        v = nodes[i]
        if inS[v]:
            continue
        inS[v] = True
        new_buf[n_new] = v
        n_new += 1
        for j in range(indptr[v], indptr[v + 1]):
            w = indices[j]
            if inS[w]:
                d_edges += 1
            if w == v:                    # self-loop: was counted above, remove it again
                d_edges -= 1
        d_nodes += costs[v]
    return n_new, d_nodes, d_edges


@njit(cache=True)
def _prefix_costs(indptr, indices, costs, inS, nodes, new_buf, out):
    r"""out[p] = ints that adding nodes[:p] would cost, for every p (out[0] = 0), in ONE pass.
    State (inS) is restored before returning."""
    n_new = 0
    tot = 0
    out[0] = 0
    for i in range(nodes.shape[0]):
        v = nodes[i]
        if not inS[v]:
            inS[v] = True
            new_buf[n_new] = v
            n_new += 1
            de = 0
            for j in range(indptr[v], indptr[v + 1]):
                w = indices[j]
                if inS[w]:
                    de += 1
                if w == v:
                    de -= 1
            tot += costs[v] + 2 * de
        out[i + 1] = tot
    for i in range(n_new):
        inS[new_buf[i]] = False


class Ledger:
    r"""Incremental byte ledger for the node set S (induced edges, unique, no self-loops).

    try_add(nodes, limit) commits the new nodes only if total ints stay <= limit
    and returns (ok, delta_ints). Each cluster's spend is the sum of its deltas.
    The per-node work runs in a Numba kernel over the CSR arrays.
    """

    def __init__(self, adj: sp.csr_matrix, costs: np.ndarray):
        adj = adj.tocsr()
        self.indptr, self.indices = adj.indptr, adj.indices
        self.costs = costs
        self._costs64 = np.ascontiguousarray(costs, dtype=np.int64)
        self.inS = np.zeros(adj.shape[0], dtype=np.bool_)
        self._buf = np.empty(adj.shape[0], dtype=np.int64)
        self.node_ints = 0
        self.edges = 0

    @property
    def ints(self) -> int:
        return self.node_ints + 2 * self.edges

    def _nbrs(self, v):
        return self.indices[self.indptr[v]:self.indptr[v + 1]]

    def try_add(self, nodes, limit: int):
        nodes = np.asarray(nodes, dtype=np.int64).reshape(-1)
        n_new, d_nodes, d_edges = _mark_and_count(self.indptr, self.indices, self._costs64,
                                                  self.inS, nodes, self._buf)
        if n_new == 0:
            return True, 0
        d_nodes, d_edges = int(d_nodes), int(d_edges)
        delta = d_nodes + 2 * d_edges
        if self.ints + delta > limit:
            self.inS[self._buf[:n_new]] = False  # rollback
            return False, delta
        self.node_ints += d_nodes
        self.edges += d_edges
        return True, delta

    def peek(self, nodes) -> int:
        r"""Ints that adding `nodes` would cost (state is left unchanged)."""
        return self.try_add(nodes, -1)[1]

    def prefix_costs(self, nodes) -> np.ndarray:
        r"""(len(nodes)+1,) int64: out[p] == peek(nodes[:p]) for every p, in one pass."""
        nodes = np.asarray(nodes, dtype=np.int64).reshape(-1)
        out = np.empty(len(nodes) + 1, dtype=np.int64)
        _prefix_costs(self.indptr, self.indices, self._costs64, self.inS, nodes, self._buf, out)
        return out

    def nodes(self) -> np.ndarray:
        return np.flatnonzero(self.inS)


def audit_ints(costs: np.ndarray, nodes, adj: sp.csr_matrix) -> int:
    r"""Ground-truth ints of the induced subgraph on `nodes` (use for BOTH methods)."""
    nodes = np.asarray(nodes)
    sub = sp.triu(adj.tocsr()[nodes][:, nodes], k=1)   # unique undirected, no self-loops
    return int(costs[nodes].sum() + 2 * (sub != 0).sum())


def ints_to_bytes(ints: int) -> int:
    return 2 * int(ints)
