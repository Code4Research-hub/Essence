r"""Label-free unsupervised feature selection: greedy pivoted Cholesky on the feature covariance
(= greedy column subset selection by residual variance). Uses only X. Deterministic.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def _gram_and_mean(X, chunk: int = 20000):
    """X^T X and column mean in float64, accumulated over row chunks (never densifies all of X)."""
    n, d = X.shape
    G = np.zeros((d, d), dtype=np.float64)
    s = np.zeros(d, dtype=np.float64)
    for i in range(0, n, chunk):
        Xc = X[i:i + chunk]
        if sp.issparse(Xc):
            Xc = Xc.toarray()
        Xc = np.asarray(Xc, dtype=np.float64)
        G += Xc.T @ Xc
        s += Xc.sum(0)
    return G, s / n


def select_features(X, k: int | None = None, energy: float = 0.95, min_k: int = 16,
                    max_k: int = 2048, tol: float = 1e-12):
    """Returns (keep, info). keep = sorted int64 column indices.

    k given  -> fixed width (stops early only if residual variance is exhausted).
    k None   -> stop once `energy` of total variance is explained (after min_k columns).
    """
    n, d = X.shape
    G, mu = _gram_and_mean(X)
    G = G / n - np.outer(mu, mu)                       # covariance
    diag = np.diag(G).copy()
    total = float(diag.sum())
    if total <= 0:                                     # constant features: nothing to select
        keep = np.arange(min(d, k or min_k), dtype=np.int64)
        return keep, {"d_orig": d, "d_kept": len(keep), "explained": 0.0}
    kmax = min(d, k or max_k)
    L = np.zeros((kmax, d))
    sel = []
    for j in range(kmax):
        p = int(np.argmax(diag))
        if diag[p] <= tol * total:
            break
        sel.append(p)
        L[j] = (G[:, p] - L[:j].T @ L[:j, p]) / np.sqrt(diag[p])
        diag = np.clip(diag - L[j] ** 2, 0.0, None)
        diag[p] = 0.0
        if k is None and len(sel) >= min_k and 1.0 - diag.sum() / total >= energy:
            break
    keep = np.sort(np.asarray(sel, dtype=np.int64))
    return keep, {"d_orig": int(d), "d_kept": int(len(keep)),
                  "explained": float(1.0 - diag.sum() / total)}
