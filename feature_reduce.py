r"""Step 0: label-free linear feature reduction, fitted once and applied identically to
the condensed graph and to the full graph at evaluation. Replaces feature_select.py.

    Z = X P - 1 c^T,     c = P^T mu      (equivalently Z = (X - 1 mu^T) P)

* method="pca": P = top-d' eigenvectors of the feature covariance (exact, via a d x d
  eigendecomposition of the chunked Gram matrix; never forms an n x n matrix and never
  densifies all of X). Deterministic: each column's sign is fixed so that its
  largest-magnitude entry is positive.
* method="rp":  P = Gaussian JL matrix R / sqrt(d') rebuilt from `seed`, no centring
  (c = 0). Same width d' as PCA would choose unless `dim` is given.

Width d': `dim` if given, otherwise the smallest d' whose explained-variance ratio
reaches `energy`, capped at `max_dim` (and at d).

Byte cost of the transform (ints, 1 int = 2 bytes, float32 = 2 ints):
  pca: P (d*d' floats) + c (d' floats)            -> 2*d*d' + 2*d'
  rp : the 32-bit seed only (P is rebuilt from it) -> 2
Each reduced node costs 2*d' ints (dense float32 row).
Uses only X (no labels, no graph).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp


def _to_numpy(x):
    return x.cpu().numpy() if hasattr(x, "cpu") else x


def _gram_and_mean(X, rows=None, chunk: int = 20000):
    r"""X[rows]^T X[rows] and column mean, float64, accumulated over row chunks."""
    idx = np.arange(X.shape[0]) if rows is None else np.asarray(rows, dtype=np.int64)
    d = X.shape[1]
    G = np.zeros((d, d), dtype=np.float64)
    s = np.zeros(d, dtype=np.float64)
    for i in range(0, len(idx), chunk):
        Xc = X[idx[i:i + chunk]]
        Xc = Xc.toarray() if sp.issparse(Xc) else np.asarray(Xc)
        Xc = Xc.astype(np.float64, copy=False)
        G += Xc.T @ Xc
        s += Xc.sum(0)
    return G, s / len(idx), len(idx)


@dataclass
class LinearReducer:
    method: str                 # "pca" | "rp"
    P: np.ndarray               # (d, d') float32
    c: np.ndarray               # (d',)   float32, = P^T mu (zeros for rp)
    explained: float            # fraction of total variance kept (PCA eigenvalue ratio; for rp: n/a -> nan)
    eigvals: np.ndarray = field(repr=False, default=None)   # full covariance spectrum (descending)
    fit_on: str = "all"
    n_fit: int = 0
    seed: int = 0

    @property
    def d_in(self) -> int:
        return int(self.P.shape[0])

    @property
    def d_out(self) -> int:
        return int(self.P.shape[1])

    def transform(self, x, chunk: int = 50000) -> np.ndarray:
        r"""Z = X P - c, float32, row-chunked (works for dense, scipy-sparse or torch x)."""
        x = _to_numpy(x)
        n = x.shape[0]
        out = np.empty((n, self.d_out), dtype=np.float32)
        P64 = self.P.astype(np.float64)
        for i in range(0, n, chunk):
            xc = x[i:i + chunk]
            zc = xc @ P64 if sp.issparse(xc) else np.asarray(xc, dtype=np.float64) @ P64
            out[i:i + chunk] = np.asarray(zc) - self.c.astype(np.float64)
        return out

    def storage_ints(self) -> int:
        r"""Ints needed to ship the transform with the condensed graph."""
        if self.method == "rp":
            return 2                                   # 32-bit seed
        return 2 * self.d_in * self.d_out + 2 * self.d_out

    def node_cost(self) -> int:
        return 2 * self.d_out                          # dense float32 row

    def info(self) -> dict:
        return {"method": self.method, "d_in": self.d_in, "d_out": self.d_out,
                "explained": float(self.explained), "fit_on": self.fit_on, "n_fit": int(self.n_fit),
                "storage_ints": int(self.storage_ints()), "node_cost_ints": int(self.node_cost())}


def choose_dim(eigvals: np.ndarray, energy: float, max_dim: int) -> int:
    r"""Smallest d' with sum_{i<=d'} lambda_i / sum lambda_i >= energy, capped at max_dim."""
    lam = np.clip(eigvals, 0.0, None)
    tot = lam.sum()
    if tot <= 0:
        return 1
    k = int(np.searchsorted(np.cumsum(lam) / tot, energy - 1e-12) + 1)
    return int(max(1, min(k, max_dim, len(lam))))


def fit_reducer(x, method: str = "pca", dim: int | None = None, energy: float = 0.95,
                max_dim: int = 256, rows=None, seed: int = 0) -> LinearReducer:
    r"""Fit on X[rows] (rows=None -> all nodes). Labels and edges are never touched."""
    if method not in ("pca", "rp"):
        raise ValueError(f"unknown reduction {method!r}")
    x = _to_numpy(x)
    d = x.shape[1]
    G, mu, n_fit = _gram_and_mean(x, rows)
    cov = G / n_fit - np.outer(mu, mu)
    cov = 0.5 * (cov + cov.T)
    lam, V = np.linalg.eigh(cov)                       # ascending
    lam, V = lam[::-1], V[:, ::-1]
    lam = np.clip(lam, 0.0, None)
    k = int(dim) if dim is not None else choose_dim(lam, energy, max_dim)
    k = int(max(1, min(k, d)))
    fit_on = "all" if rows is None else "rows"
    if method == "pca":
        P = V[:, :k].copy()
        flip = np.sign(P[np.argmax(np.abs(P), axis=0), np.arange(k)])
        P *= np.where(flip == 0, 1.0, flip)[None, :]
        expl = float(lam[:k].sum() / lam.sum()) if lam.sum() > 0 else 0.0
        P32 = P.astype(np.float32)
        c = (P32.astype(np.float64).T @ mu).astype(np.float32)
        return LinearReducer("pca", P32, c, expl, lam, fit_on, n_fit, seed)
    rng = np.random.default_rng(seed)
    R = (rng.standard_normal((d, k)) / np.sqrt(k)).astype(np.float32)
    return LinearReducer("rp", R, np.zeros(k, np.float32), float("nan"), lam, fit_on, n_fit, seed)
