r"""Alg. 2-3: streaming CF-tree clustering, closed-form cluster statistics,
log-space Gaussian responsibilities and soft cluster mass w_j.

Design
------
* Custom array-based CF-tree (numba). Entries store (N, LS, SS-vector); radius
  criterion uses the scalar sum of SS. Fixed branching factor B.
* k is DATA-DRIVEN (n_clusters=None): the tree is bounded by `max_clusters`
  leaf entries. When the bound is exceeded the squared radius threshold is
  multiplied by `grow` and the leaf CFs are re-inserted (classic BIRCH
  rebuild). Final k <= max_clusters; on continuum-like data it can land well
  below the cap, so treat max_clusters as a ceiling, not a target.
* Data are globally centred before insertion and accumulated in float64, which
  removes the catastrophic cancellation in SS/N - mu^2.
* Points are inserted in random order (BIRCH is order dependent).
* Membership = nearest leaf centroid (one extra O(n k d) chunked pass).
* stats="exact": (N, mu, var) recomputed from the final memberships, so they
  describe exactly the members used for ranking.  stats="cf": pure closed-form
  from the tree CFs, for ablation.
* Variances are diagonal -> "standardised Euclidean", not full Mahalanobis.
  Per-cluster variance is shrunk toward the pooled within-cluster variance
  (prior strength n0) and floored, which stabilises tiny clusters.
* Soft mass w_j = sum_v r_vj, with r from log pi_j + log N(z|mu_j, diag var_j),
  evaluated in log-space and streamed in chunks (n x k never materialised).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from numba import njit
from scipy.special import logsumexp


# ----------------------------------------------------------------------------
# numba CF-tree core
# ----------------------------------------------------------------------------
@njit(cache=True)
def _farthest_pair(tN, tLS, m):
    d = tLS.shape[1]
    cen = np.empty((m, d))
    for i in range(m):
        inv = 1.0 / tN[i]
        for t in range(d):
            cen[i, t] = tLS[i, t] * inv
    best = -1.0
    a = 0
    b = 1
    for i in range(m):
        for j in range(i + 1, m):
            s = 0.0
            for t in range(d):
                diff = cen[i, t] - cen[j, t]
                s += diff * diff
            if s > best:
                best = s
                a = i
                b = j
    return a, b, cen


@njit(cache=True)
def _insert_many(meta, nn, leaf, par, EN, ELS, ESS, ECH, Ns, LSs, SSs, start, T2, M, B):
    """Insert CF entries Ns/LSs/SSs[start:]. Returns the next index to insert.
    Stops early (returning i+1) as soon as leaf-entry count exceeds M.
    meta = [root, n_nodes, n_leaf_entries, error_flag]."""
    d = LSs.shape[1]
    maxn = nn.shape[0]
    cen_in = np.empty(d)
    tN = np.empty(B + 1)
    tLS = np.empty((B + 1, d))
    tSS = np.empty((B + 1, d))
    tCH = np.empty(B + 1, np.int64)
    grp = np.empty(B + 1, np.int8)

    for i in range(start, Ns.shape[0]):
        n_in = Ns[i]
        for t in range(d):
            cen_in[t] = LSs[i, t] / n_in

        node = meta[0]
        best = -1
        while True:
            m = nn[node]
            best = -1
            bd = 1e300
            for e in range(m):
                s = 0.0
                inv = 1.0 / EN[node, e]
                for t in range(d):
                    diff = ELS[node, e, t] * inv - cen_in[t]
                    s += diff * diff
                if s < bd:
                    bd = s
                    best = e
            if leaf[node]:
                break
            EN[node, best] += n_in
            for t in range(d):
                ELS[node, best, t] += LSs[i, t]
                ESS[node, best, t] += SSs[i, t]
            node = ECH[node, best]

        m = nn[node]
        if m > 0:
            Nn = EN[node, best] + n_in
            s1 = 0.0
            s2 = 0.0
            for t in range(d):
                ls = ELS[node, best, t] + LSs[i, t]
                s1 += ESS[node, best, t] + SSs[i, t]
                s2 += ls * ls
            rad2 = s1 / Nn - s2 / (Nn * Nn)
            if rad2 <= T2:
                EN[node, best] = Nn
                for t in range(d):
                    ELS[node, best, t] += LSs[i, t]
                    ESS[node, best, t] += SSs[i, t]
                continue

        meta[2] += 1
        if m < B:
            EN[node, m] = n_in
            for t in range(d):
                ELS[node, m, t] = LSs[i, t]
                ESS[node, m, t] = SSs[i, t]
            ECH[node, m] = -1
            nn[node] = m + 1
        else:
            # ---- leaf split (then possibly propagate upward) ----
            for e in range(B):
                tN[e] = EN[node, e]
                tCH[e] = -1
                for t in range(d):
                    tLS[e, t] = ELS[node, e, t]
                    tSS[e, t] = ESS[node, e, t]
            tN[B] = n_in
            tCH[B] = -1
            for t in range(d):
                tLS[B, t] = LSs[i, t]
                tSS[B, t] = SSs[i, t]
            cnt = B + 1
            cur = node
            while True:
                if meta[1] + 2 > maxn:
                    meta[3] = 1
                    return i
                a, b, cen = _farthest_pair(tN, tLS, cnt)
                for e in range(cnt):
                    da = 0.0
                    db = 0.0
                    for t in range(d):
                        x1 = cen[e, t] - cen[a, t]
                        x2 = cen[e, t] - cen[b, t]
                        da += x1 * x1
                        db += x2 * x2
                    grp[e] = 0 if da <= db else 1
                grp[a] = 0
                grp[b] = 1
                newn = meta[1]
                meta[1] += 1
                leaf[newn] = leaf[cur]
                par[newn] = -1
                nA = 0
                nB = 0
                aN = 0.0
                bN = 0.0
                aLS = np.zeros(d)
                aSS = np.zeros(d)
                bLS = np.zeros(d)
                bSS = np.zeros(d)
                for e in range(cnt):
                    if grp[e] == 0:
                        tgt = cur
                        slot = nA
                        nA += 1
                        aN += tN[e]
                    else:
                        tgt = newn
                        slot = nB
                        nB += 1
                        bN += tN[e]
                    EN[tgt, slot] = tN[e]
                    ECH[tgt, slot] = tCH[e]
                    for t in range(d):
                        ELS[tgt, slot, t] = tLS[e, t]
                        ESS[tgt, slot, t] = tSS[e, t]
                        if grp[e] == 0:
                            aLS[t] += tLS[e, t]
                            aSS[t] += tSS[e, t]
                        else:
                            bLS[t] += tLS[e, t]
                            bSS[t] += tSS[e, t]
                    if tCH[e] >= 0:
                        par[tCH[e]] = tgt
                nn[cur] = nA
                nn[newn] = nB

                parent = par[cur]
                if parent == -1:
                    r = meta[1]
                    meta[1] += 1
                    leaf[r] = False
                    par[r] = -1
                    par[cur] = r
                    par[newn] = r
                    EN[r, 0] = aN
                    EN[r, 1] = bN
                    ECH[r, 0] = cur
                    ECH[r, 1] = newn
                    for t in range(d):
                        ELS[r, 0, t] = aLS[t]
                        ESS[r, 0, t] = aSS[t]
                        ELS[r, 1, t] = bLS[t]
                        ESS[r, 1, t] = bSS[t]
                    nn[r] = 2
                    meta[0] = r
                    break
                par[newn] = parent
                slot = -1
                for e in range(nn[parent]):
                    if ECH[parent, e] == cur:
                        slot = e
                EN[parent, slot] = aN
                for t in range(d):
                    ELS[parent, slot, t] = aLS[t]
                    ESS[parent, slot, t] = aSS[t]
                pm = nn[parent]
                if pm < B:
                    EN[parent, pm] = bN
                    ECH[parent, pm] = newn
                    for t in range(d):
                        ELS[parent, pm, t] = bLS[t]
                        ESS[parent, pm, t] = bSS[t]
                    nn[parent] = pm + 1
                    break
                # parent full -> split it too
                for e in range(B):
                    tN[e] = EN[parent, e]
                    tCH[e] = ECH[parent, e]
                    for t in range(d):
                        tLS[e, t] = ELS[parent, e, t]
                        tSS[e, t] = ESS[parent, e, t]
                tN[B] = bN
                tCH[B] = newn
                for t in range(d):
                    tLS[B, t] = bLS[t]
                    tSS[B, t] = bSS[t]
                cnt = B + 1
                cur = parent

        if meta[2] > M:
            return i + 1
    return Ns.shape[0]


class CFTree:
    def __init__(self, d: int, branching: int, max_leaf_entries: int, T2: float, grow: float = 1.3):
        self.d, self.B, self.M, self.T2 = d, branching, max_leaf_entries, float(T2)
        self.grow = float(grow)
        # Worst case for the number of nodes, reached when every split leaves one side with a single
        # entry: a level of c nodes needs at most c - (B - 1) nodes above it. (The arrays below are
        # zero pages until used, so the slack costs no memory.)
        maxn, c = 16, self.M + 2
        while c > 0:
            maxn += c + 1
            c -= max(self.B - 1, 1)
        self.nn = np.zeros(maxn, np.int64)
        self.leaf = np.ones(maxn, np.bool_)
        self.par = -np.ones(maxn, np.int64)
        self.EN = np.zeros((maxn, self.B))
        self.ELS = np.zeros((maxn, self.B, d))
        self.ESS = np.zeros((maxn, self.B, d))
        self.ECH = -np.ones((maxn, self.B), np.int64)
        self.meta = np.zeros(4, np.int64)
        self.reset()

    def reset(self):
        self.nn[:] = 0
        self.leaf[:] = True
        self.par[:] = -1
        self.meta[:] = (0, 1, 0, 0)

    def _run(self, N, LS, SS, start):
        pos = _insert_many(self.meta, self.nn, self.leaf, self.par, self.EN, self.ELS,
                           self.ESS, self.ECH, N, LS, SS, start, self.T2, self.M, self.B)
        if self.meta[3]:
            raise RuntimeError("CF-tree node capacity exceeded; raise branching or max_clusters")
        return pos

    def leaf_entries(self):
        Ns, LSs, SSs = [], [], []
        for node in range(int(self.meta[1])):
            if self.leaf[node] and self.nn[node] > 0:
                m = self.nn[node]
                Ns.append(self.EN[node, :m].copy())
                LSs.append(self.ELS[node, :m].copy())
                SSs.append(self.ESS[node, :m].copy())
        return np.concatenate(Ns), np.concatenate(LSs), np.concatenate(SSs)

    def rebuild(self):
        N, LS, SS = self.leaf_entries()
        while True:
            self.T2 *= self.grow
            self.reset()
            pos = self._run(N, LS, SS, 0)
            if pos >= len(N) and self.meta[2] <= self.M:
                return
            N2, LS2, SS2 = self.leaf_entries()
            N = np.concatenate([N2, N[pos:]])
            LS = np.concatenate([LS2, LS[pos:]])
            SS = np.concatenate([SS2, SS[pos:]])

    def insert(self, N, LS, SS):
        pos = 0
        while True:
            if pos < len(N):
                pos = self._run(N, LS, SS, pos)
            if self.meta[2] > self.M:
                self.rebuild()
            if pos >= len(N):
                break

    def validate(self):
        """Debug: every internal entry equals the sum of its child's entries."""
        for node in range(int(self.meta[1])):
            if self.leaf[node]:
                continue
            for e in range(self.nn[node]):
                c = self.ECH[node, e]
                assert self.par[c] == node
                m = self.nn[c]
                assert np.isclose(self.EN[node, e], self.EN[c, :m].sum())
                assert np.allclose(self.ELS[node, e], self.ELS[c, :m].sum(0), atol=1e-6)
                assert np.allclose(self.ESS[node, e], self.ESS[c, :m].sum(0), atol=1e-6)


# ----------------------------------------------------------------------------
# public API
# ----------------------------------------------------------------------------
@dataclass
class ClusterModel:
    labels: np.ndarray      # (n,) cluster id in [0, k)
    N: np.ndarray           # (k,) cluster sizes
    mu: np.ndarray          # (k, d) centroids (in centred coordinates)
    var: np.ndarray         # (k, d) shrunk + floored diagonal variances
    pi: np.ndarray          # (k,) mixing priors N_j / n
    center: np.ndarray      # (d,) global mean subtracted before everything
    threshold: float        # final radius threshold of the CF-tree
    k: int


def _onehot(lab: np.ndarray, k: int) -> sp.csr_matrix:
    r"""(k, m) CSR membership matrix M[j, i] = [lab_i == j], columns sorted within each row.
    M @ Y gives all per-cluster sums of the rows of Y in one sparse-dense product, summing
    each cluster's members in increasing row order (same order as np.bincount)."""
    m = len(lab)
    return sp.csr_matrix((np.ones(m), (lab, np.arange(m))), shape=(k, m))


def _chunks(z, center, chunk):
    for s in range(0, z.shape[0], chunk):
        yield s, np.asarray(z[s:s + chunk], dtype=np.float64) - center


def birch_cluster(
    z: np.ndarray,
    max_clusters: int = 512,
    branching: int = 50,
    threshold: float | None = None,
    seed: int = 0,
    stats: str = "exact",
    grow: float = 1.3,
    n0: float = 5.0,
    floor_frac: float = 1e-3,
    chunk: int = 20000,
) -> ClusterModel:
    r"""Cluster the rows of z (n, d). k is data-driven and <= max_clusters.

    threshold: initial radius (None -> tiny, auto-raised by rebuilds).
    grow: multiplier on the squared radius per rebuild (smaller -> k closer to the cap).
    stats: "exact" (from final memberships) | "cf" (closed-form from tree CFs).
    n0: shrinkage strength toward pooled variance.  floor_frac: variance floor
    as a fraction of the pooled per-dim variance.
    """
    n, d = z.shape
    rng = np.random.default_rng(seed)
    center = np.asarray(z, dtype=np.float64).mean(axis=0)
    total_var = float(np.asarray(z, dtype=np.float64).var(axis=0).sum())
    T2 = (threshold ** 2) if threshold else 1e-4 * max(total_var, 1e-12)
    tree = CFTree(d, branching, max_clusters, T2, grow)

    perm = rng.permutation(n)
    for s in range(0, n, chunk):
        zc = np.asarray(z[perm[s:s + chunk]], dtype=np.float64) - center
        tree.insert(np.ones(len(zc)), zc, zc * zc)
    N_cf, LS_cf, SS_cf = tree.leaf_entries()
    cent = LS_cf / N_cf[:, None]
    k0 = len(N_cf)

    # --- membership: nearest leaf centroid (chunked) ---
    c2 = (cent * cent).sum(1)
    labels = np.empty(n, np.int64)
    for s, zc in _chunks(z, center, chunk):
        labels[s:s + len(zc)] = np.argmin(c2[None, :] - 2.0 * zc @ cent.T, axis=1)
    keep = np.bincount(labels, minlength=k0) > 0
    remap = -np.ones(k0, np.int64)
    remap[keep] = np.arange(keep.sum())
    labels = remap[labels]
    k = int(keep.sum())

    if stats == "cf":
        N = N_cf[keep]
        mu = LS_cf[keep] / N[:, None]
        emp = np.maximum(SS_cf[keep] / N[:, None] - mu * mu, 0.0)
    else:
        N = np.bincount(labels, minlength=k).astype(np.float64)
        LS = np.zeros((k, d))
        for s, zc in _chunks(z, center, chunk):
            LS += _onehot(labels[s:s + len(zc)], k) @ zc
        mu = LS / N[:, None]
        SSr = np.zeros((k, d))
        for s, zc in _chunks(z, center, chunk):
            res = zc - mu[labels[s:s + len(zc)]]
            SSr += _onehot(labels[s:s + len(zc)], k) @ (res * res)
        emp = SSr / N[:, None]

    pooled = (N[:, None] * emp).sum(0) / N.sum()
    var = (N[:, None] * emp + n0 * pooled) / (N[:, None] + n0)
    var = np.maximum(var, floor_frac * pooled + 1e-12)
    return ClusterModel(labels=labels, N=N, mu=mu, var=var, pi=N / N.sum(),
                        center=center, threshold=float(np.sqrt(tree.T2)), k=k)


def soft_mass(z: np.ndarray, model: ClusterModel, chunk: int = 8192, use_prior: bool = True) -> np.ndarray:
    r"""w_j = sum_v r_vj with r_vj = softmax_j(log pi_j + log N(z_v | mu_j, diag var_j)).
    Log-space, streamed; the (n, k) matrix is never stored. Returns (k,)."""
    k, d = model.mu.shape
    inv = 1.0 / model.var
    a = (model.mu * inv)                                   # (k, d)
    const = (model.mu * model.mu * inv).sum(1)             # (k,)
    logdet = np.log(model.var).sum(1)                      # (k,)
    logpi = np.log(model.pi) if use_prior else np.zeros(k)
    w = np.zeros(k)
    for _, zc in _chunks(z, model.center, chunk):
        q = (zc * zc) @ inv.T - 2.0 * zc @ a.T + const[None, :]
        logp = logpi[None, :] - 0.5 * (q + logdet[None, :] + d * np.log(2 * np.pi))
        logp -= logsumexp(logp, axis=1, keepdims=True)
        w += np.exp(logp).sum(0)
    return w


def member_distance(z: np.ndarray, model: ClusterModel, chunk: int = 20000) -> np.ndarray:
    r"""Standardised-Euclidean distance of each point to its own cluster centroid."""
    out = np.empty(z.shape[0])
    for s, zc in _chunks(z, model.center, chunk):
        lab = model.labels[s:s + len(zc)]
        out[s:s + len(zc)] = np.sqrt((((zc - model.mu[lab]) ** 2) / model.var[lab]).sum(1))
    return out
