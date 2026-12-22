r"""Alg. 6 building blocks: push-based PPR exemplar trees under a byte ledger.

Tree T_v
  * PPR from root v by forward push (Andersen-Chung-Lang style, non-lazy walk
    W = D^-1 A, teleport alpha, residual threshold eps * deg).
  * Candidate score of a node u:  p[u] + alpha * r[u]  (estimate plus one
    pending push, so frontier nodes with residual are not scored 0).
  * Level by level: every tree node keeps its top-k_ppr best-scoring neighbours
    that are not yet in the tree, up to depth h_tree. Parent pointers are stored.
Pruning (leaf-first, lowest score first) is realised as an *insertion order*:
the reverse of the removal order, i.e. root first and every parent before its
children. Any prefix is therefore a connected sub-tree, and the largest prefix
that fits the ledger limit (cost is monotone in the prefix) is
exactly the pruned tree (one linear pass over the prefix costs, see fit_prefix).
Tree edges are real graph edges between selected nodes, hence a subset of the
induced edges that the ledger already charges.
"""
from __future__ import annotations

import heapq

import numpy as np
import scipy.sparse as sp
from numba import njit

from ranking import clean_adj


@njit(cache=True)
def _build_tree(indptr, indices, deg, seed, h, k, alpha, eps,
                p, r, tflag, touched, queue, inq, mark, stamp,
                out_nodes, out_parent, out_score, reset, inS, s_aware):
    n = indptr.shape[0] - 1
    cap = queue.shape[0]
    nt = 0
    r[seed] = 1.0
    tflag[seed] = 1
    touched[nt] = seed
    nt += 1
    qh = 0
    qt = 0
    qc = 0
    if deg[seed] > 0:
        queue[qt] = seed
        qt = (qt + 1) % cap
        qc += 1
        inq[seed] = 1
    while qc > 0:
        u = queue[qh]
        qh = (qh + 1) % cap
        qc -= 1
        inq[u] = 0
        ru = r[u]
        du = deg[u]
        if ru < eps * du:
            continue
        p[u] += alpha * ru
        r[u] = 0.0
        push = (1.0 - alpha) * ru / du
        for j in range(indptr[u], indptr[u + 1]):
            w = indices[j]
            if tflag[w] == 0:
                tflag[w] = 1
                touched[nt] = w
                nt += 1
            r[w] += push
            if inq[w] == 0 and r[w] >= eps * deg[w] and deg[w] > 0:
                inq[w] = 1
                queue[qt] = w
                qt = (qt + 1) % cap
                qc += 1

    out_nodes[0] = seed
    out_parent[0] = -1
    out_score[0] = p[seed] + alpha * r[seed]
    mark[seed] = stamp
    cnt = 1
    level_start = 0
    level_end = 1
    for _ in range(h):
        for ti in range(level_start, level_end):
            u = out_nodes[ti]
            s0 = indptr[u]
            m = indptr[u + 1] - s0
            if m == 0:
                continue
            sc = np.empty(m)
            for j in range(m):
                w = indices[s0 + j]
                sc[j] = -1.0 if mark[w] == stamp else p[w] + alpha * r[w]
            order = np.argsort(-sc)
            taken = 0
            free = 0
            for jj in range(m):
                j = order[jj]
                if sc[j] <= 0.0 or taken >= k:
                    break
                w = indices[s0 + j]
                if mark[w] == stamp:
                    continue
                if s_aware and inS[w]:
                    # already selected: kept as a free pass-through node (cost 0,
                    # keeps the tree connected) but not counted against k;
                    # at most k such nodes per parent so the tree stays bounded
                    if free >= k:
                        continue
                    free += 1
                    mark[w] = stamp
                    out_nodes[cnt] = w
                    out_parent[cnt] = ti
                    out_score[cnt] = sc[j]
                    cnt += 1
                    continue
                mark[w] = stamp
                out_nodes[cnt] = w
                out_parent[cnt] = ti
                out_score[cnt] = sc[j]
                cnt += 1
                taken += 1
        level_start = level_end
        level_end = cnt
    if reset:
        for i in range(nt):
            x = touched[i]
            p[x] = 0.0
            r[x] = 0.0
            tflag[x] = 0
    return cnt


class PPRTreeBuilder:
    def __init__(self, adj: sp.spmatrix, h_tree: int = 2, k_ppr: int = 3,
                 eps: float = 1e-4, alpha: float = 0.15, s_aware: bool = False):
        r"""s_aware: if True, build(v, inS) does not count already-selected neighbours
        against k_ppr (they stay in the tree as free pass-through nodes, at most k_ppr
        per parent), so every parent still contributes up to k_ppr NEW nodes."""
        a = clean_adj(adj)
        self.indptr = a.indptr.astype(np.int64)
        self.indices = a.indices.astype(np.int64)
        self.deg = np.diff(self.indptr).astype(np.int64)
        n = a.shape[0]
        self.n, self.h, self.k, self.eps, self.alpha = n, h_tree, k_ppr, eps, alpha
        self.p = np.zeros(n)
        self.r = np.zeros(n)
        self.tflag = np.zeros(n, np.uint8)
        self.touched = np.empty(n, np.int64)
        self.queue = np.empty(n + 1, np.int64)
        self.inq = np.zeros(n, np.uint8)
        self.mark = np.zeros(n, np.int64)
        self.stamp = 0
        self.s_aware = bool(s_aware)
        self._noS = np.zeros(1, np.bool_)
        b = 2 * k_ppr if self.s_aware else k_ppr
        cap = sum(b ** i for i in range(h_tree + 1))
        self.out_nodes = np.empty(cap, np.int64)
        self.out_parent = np.empty(cap, np.int64)
        self.out_score = np.empty(cap)

    def build(self, v: int, inS=None):
        r"""Return (nodes, parent_idx, score); index 0 is the root, parent_idx[0] = -1.
        inS (bool, shape (n,)) is the current selection; used only when s_aware."""
        self.stamp += 1
        aware = self.s_aware and inS is not None
        c = _build_tree(self.indptr, self.indices, self.deg, int(v), self.h, self.k,
                        self.alpha, self.eps, self.p, self.r, self.tflag, self.touched,
                        self.queue, self.inq, self.mark, self.stamp,
                        self.out_nodes, self.out_parent, self.out_score, True,
                        inS if aware else self._noS, aware)
        return self.out_nodes[:c].copy(), self.out_parent[:c].copy(), self.out_score[:c].copy()

    def ppr_vectors(self, v: int):
        r"""Debug (O(n)): copies of the raw PPR estimate p and residual r after pushing from v."""
        self.stamp += 1
        _build_tree(self.indptr, self.indices, self.deg, int(v), 0, 1, self.alpha, self.eps,
                    self.p, self.r, self.tflag, self.touched, self.queue, self.inq,
                    self.mark, self.stamp, self.out_nodes, self.out_parent, self.out_score, False,
                    self._noS, False)
        p, r = self.p.copy(), self.r.copy()
        self.p[:] = 0.0
        self.r[:] = 0.0
        self.tflag[:] = 0
        return p, r


def pruning_order(parent: np.ndarray, score: np.ndarray) -> np.ndarray:
    r"""Insertion order (tree indices, root first) equal to the reverse of repeatedly
    removing the lowest-score leaf. Every parent precedes its children."""
    m = len(parent)
    nchild = np.zeros(m, np.int64)
    for i in range(1, m):
        nchild[parent[i]] += 1
    heap = [(score[i], i) for i in range(1, m) if nchild[i] == 0]
    heapq.heapify(heap)
    removal = []
    while heap:
        _, i = heapq.heappop(heap)
        removal.append(i)
        q = parent[i]
        nchild[q] -= 1
        if nchild[q] == 0 and q != 0:
            heapq.heappush(heap, (score[q], q))
    removal.append(0)
    return np.array(removal[::-1], dtype=np.int64)


def fit_prefix(ledger, nodes_in_order: np.ndarray, allowed_delta: int) -> int:
    r"""Largest p such that adding nodes_in_order[:p] costs <= allowed_delta ints.
    Nodes are marked in order, so one linear pass gives the cost of every prefix
    (non-decreasing in p); take the largest p that fits. Does not commit.
    Same answer as the former binary search over peek()."""
    cost = ledger.prefix_costs(nodes_in_order)
    fits = np.flatnonzero(cost <= allowed_delta)
    return int(fits[-1]) if len(fits) else 0
