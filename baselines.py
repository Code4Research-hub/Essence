r"""Label-free coreset baselines under the SAME byte ledger and candidate pool.

Each baseline ranks the pool, then greedily adds single nodes (features + induced
edges are charged by the ledger) until the budget is full; `patience`
consecutive rejections stop the loop (BONSAI uses 100). Output format matches
exemplar_select.SelectionResult.nodes so assemble() / evaluation are shared.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from budget import Ledger
from ranking import clean_adj, kcore


def pagerank(adj: sp.spmatrix, alpha: float = 0.85, iters: int = 50) -> np.ndarray:
    A = clean_adj(adj)
    deg = np.asarray(A.sum(1)).ravel()
    inv = np.where(deg > 0, 1.0 / np.maximum(deg, 1), 0.0)
    P = sp.diags(inv) @ A
    n = A.shape[0]
    pr = np.full(n, 1.0 / n)
    for _ in range(iters):
        dangling = pr[deg == 0].sum()
        pr = alpha * (P.T @ pr + dangling / n) + (1 - alpha) / n
    return pr


def scores(name: str, adj: sp.spmatrix, n: int, seed: int = 0) -> np.ndarray:
    if name == "random":
        return np.random.default_rng(seed).random(n)
    if name == "degree":
        return np.diff(clean_adj(adj).indptr).astype(np.float64)
    if name == "kcore":
        return kcore(adj).astype(np.float64)
    if name == "pagerank":
        return pagerank(adj)
    raise ValueError(name)


def select_by_score(score: np.ndarray, pool: np.ndarray, ledger: Ledger, target: int,
                    patience: int = 100) -> np.ndarray:
    order = pool[np.argsort(-score[pool], kind="stable")]
    fails = 0
    for v in order:
        if ledger.inS[v]:
            continue
        ok, _ = ledger.try_add([v], target)
        fails = 0 if ok else fails + 1
        if fails >= patience:
            break
    return ledger.nodes()
