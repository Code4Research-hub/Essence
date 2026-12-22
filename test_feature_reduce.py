"""Tests for step 0 (label-free PCA / JL reduction before WL aggregation).

Run:  python test_feature_reduce.py     (numpy/scipy/sklearn/numba only; no torch, no BONSAI)
Checks
  1. PCA = sklearn PCA (explained variance, subspace, transform up to sign); P orthonormal.
  2. distill(reduce=pca) on a dense synthetic graph: ledger == from-scratch audit, shipped ints
     (graph + transform) <= budget, transform charged as 2*d*d' + 2*d'.
  3. condensed features == full-graph features on the same rows (one transform for both),
     and re-applying the stored (P, c) to raw X reproduces both.
  4. budget is still defined on the ORIGINAL features (same Gamma with and without reduction).
  5. auto: on for dense features, off for Cora-like sparse binary features.
  6. rp: same d', 2-int charge, Gaussian JL.
  7. SAINT-style prescale (StandardScaler) is applied before PCA, and only then.
  8. baseline path (runner code) under the same ledger and the same transform.
  9. pca_fit=train fits on the pool only.
"""
from __future__ import annotations

import warnings

import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

import baselines as bl
import pipeline as pl
from budget import Ledger, audit_ints, node_costs, target_ints
from feature_reduce import fit_reducer
from ranking import clean_adj


def sbm_graph(n, k, p_in, p_out, rng):
    blocks = rng.integers(0, k, n)
    m = int(n * (p_in * n / k + p_out * n) / 2)
    r = rng.integers(0, n, 4 * m)
    c = rng.integers(0, n, 4 * m)
    same = blocks[r] == blocks[c]
    keep = np.where(same, rng.random(len(r)) < p_in / (p_in + p_out * k),
                    rng.random(len(r)) < p_out * k / (p_in + p_out * k))
    r, c = r[keep][:m], c[keep][:m]
    A = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(np.float64)
    A.setdiag(0)
    A.eliminate_zeros()
    return A.tocsr(), blocks


def dense_features(blocks, d, rank, rng):
    k = blocks.max() + 1
    U = rng.standard_normal((k, rank)) * 3
    W = rng.standard_normal((rank, d))
    F = rng.standard_normal((len(blocks), rank))
    return ((U[blocks] + F) @ W + 0.3 * rng.standard_normal((len(blocks), d))).astype(np.float32)


def sparse_binary(n, d, nnz_per_row, rng):
    X = np.zeros((n, d), np.float32)
    for i in range(n):
        X[i, rng.choice(d, nnz_per_row, replace=False)] = 1
    return X


def split(n, rng):
    perm = rng.permutation(n)
    return perm[: int(0.56 * n)]


def check_run(out, x_raw, A, dataset, frac, m_dir, prescale=None):
    rep, asm, red = out["report"], out["asm"], out["reducer"]
    nodes = asm["nodes"]
    # (2) ledger vs audit, budget respected, transform charge
    costs_red = np.full(A.shape[0], red.node_cost(), np.int64)
    audit = audit_ints(costs_red, nodes, A)
    assert audit == rep["graph_ints"] == out["selection"].ints, (audit, rep["graph_ints"])
    assert red.storage_ints() == (2 * red.d_in * red.d_out + 2 * red.d_out if red.method == "pca" else 2)
    assert rep["transform_ints"] == red.storage_ints()
    assert rep["ints"] == audit + red.storage_ints() <= rep["target_ints"], rep
    # (4) Gamma on original costs
    assert rep["target_ints"] == target_ints(frac, dataset, *x_raw.shape[:1], m_dir, x_raw.shape[1],
                                             costs=node_costs(x_raw, dataset))
    # (3) identical transform on both graphs
    Zfull = out["x_used"]
    assert np.array_equal(asm["x"], Zfull[nodes])
    xs = prescale(x_raw) if prescale is not None else x_raw
    Zre = xs.astype(np.float64) @ red.P.astype(np.float64) - red.c.astype(np.float64)
    assert np.allclose(Zre, Zfull, atol=1e-4 * max(1.0, np.abs(Zre).max())), np.abs(Zre - Zfull).max()
    assert asm["x"].shape[1] == red.d_out
    return rep


def main():
    rng = np.random.default_rng(0)
    n, d = 3000, 128
    A, blocks = sbm_graph(n, 8, 0.01, 0.0008, rng)
    m_dir = A.nnz
    X = dense_features(blocks, d, rank=12, rng=rng)
    idx_train = split(n, rng)
    print(f"graph: n={n}, undirected edges={m_dir // 2}, d={d}")

    # (1) PCA vs sklearn
    red = fit_reducer(X, "pca", energy=0.95)
    skl = PCA(n_components=red.d_out, svd_solver="full").fit(X.astype(np.float64))
    assert np.allclose(red.P.T @ red.P, np.eye(red.d_out), atol=1e-5)
    assert abs(red.explained - skl.explained_variance_ratio_.sum()) < 1e-6, (red.explained,)
    Zs = skl.transform(X.astype(np.float64))
    Zo = red.transform(X)
    sign = np.sign((Zs * Zo).sum(0))
    assert np.allclose(Zo, Zs * sign, atol=1e-3 * np.abs(Zs).max())
    print(f"[1] PCA == sklearn: d'={red.d_out}, explained={red.explained:.4f}")

    # (2)-(4) distill with PCA on a dense dataset (arxiv-style accounting: 2 ints / value)
    ds, frac = "ogbn-arxiv", 0.05
    cfg0 = pl.Config(h_tree=2, k_ppr=2, seed=0)
    base = pl.distill(X, A, idx_train, ds, frac, m_dir, cfg=cfg0, verbose=False)["report"]
    cfg = pl.Config(h_tree=2, k_ppr=2, seed=0, reduce="pca", pca_energy=0.95)
    out = pl.distill(X, A, idx_train, ds, frac, m_dir, cfg=cfg, verbose=False)
    rep = check_run(out, X, A, ds, frac, m_dir)
    assert rep["target_ints"] == base["target_ints"]
    print(f"[2-4] PCA d'={rep['reduction']['d_out']}: target={rep['target_ints']}, shipped={rep['ints']} "
          f"(graph {rep['graph_ints']} + P,c {rep['transform_ints']}), nodes {base['n_selected']} -> "
          f"{rep['n_selected']}, k {base['k_clusters']} -> {rep['k_clusters']}")

    # explicit --pca_dim override
    out16 = pl.distill(X, A, idx_train, ds, frac, m_dir,
                       cfg=pl.Config(h_tree=2, k_ppr=2, reduce="pca", pca_dim=16), verbose=False)
    r16 = check_run(out16, X, A, ds, frac, m_dir)
    assert r16["reduction"]["d_out"] == 16
    print(f"      pca_dim=16: shipped={r16['ints']}, nodes={r16['n_selected']}")

    # (5) auto: on for dense, off for Cora-like sparse binary
    oa = pl.distill(X, A, idx_train, ds, frac, m_dir, cfg=pl.Config(h_tree=2, k_ppr=2, reduce="auto"),
                    verbose=False)
    assert oa["reducer"] is not None
    Xc = sparse_binary(n, 1433, 18, rng)
    oc = pl.distill(Xc, A, idx_train, "cora", 0.05, m_dir, cfg=pl.Config(h_tree=2, k_ppr=2, reduce="auto"),
                    verbose=False)
    assert oc["reducer"] is None and oc["report"]["reduction_note"].startswith("auto-off")
    print(f"[5] auto: dense -> {oa['report']['reduction_note']}; cora-like -> {oc['report']['reduction_note']}")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            ocp = pl.distill(Xc, A, idx_train, "cora", 0.05, m_dir,
                             cfg=pl.Config(h_tree=2, k_ppr=2, reduce="pca", pca_dim=64), verbose=False)
            print(f"      forced PCA on cora-like: node cost 18 -> {ocp['reducer'].node_cost()} ints, "
                  f"P charge {ocp['report']['transform_ints']} of budget {ocp['report']['target_ints']}, "
                  f"nodes {oc['report']['n_selected']} -> {ocp['report']['n_selected']}")
        except ValueError as e:
            print(f"      forced PCA on cora-like refused: {e}")
        assert any("MORE expensive" in str(x.message) for x in w)

    # (6) random projection
    orp = pl.distill(X, A, idx_train, ds, frac, m_dir, cfg=pl.Config(h_tree=2, k_ppr=2, reduce="rp"),
                     verbose=False)
    rr = check_run(orp, X, A, ds, frac, m_dir)
    assert rr["transform_ints"] == 2 and rr["reduction"]["d_out"] == rep["reduction"]["d_out"]
    R2 = fit_reducer(X, "rp", dim=rr["reduction"]["d_out"], seed=0).P
    assert np.array_equal(R2, orp["reducer"].P)                    # rebuilt from the seed
    print(f"[6] rp: d'={rr['reduction']['d_out']}, shipped={rr['ints']}, nodes={rr['n_selected']}")

    # (7) SAINT-style prescale
    Xsh = X * rng.uniform(0.1, 10, d).astype(np.float32) + rng.normal(0, 5, d).astype(np.float32)
    sc = StandardScaler().fit(Xsh)
    pres = lambda f: sc.transform(f)
    osn = pl.distill(Xsh, A, idx_train, ds, frac, m_dir, cfg=pl.Config(h_tree=2, k_ppr=2, reduce="pca"),
                     verbose=False, prescale=pres)
    check_run(osn, Xsh, A, ds, frac, m_dir, prescale=pres)
    ref = fit_reducer(pres(Xsh), "pca")
    assert np.allclose(osn["reducer"].P, ref.P)
    print(f"[7] prescale: d'={osn['reducer'].d_out} (fit on scaled X)")

    # (8) baseline path, as in run_distill.main
    for meth in ["degree", "random"]:
        costs_orig = node_costs(X, ds)
        target = target_ints(frac, ds, n, m_dir, d, costs=costs_orig)
        bcfg = pl.Config(reduce="pca")
        x_used, r_, _ = pl.reduce_step(X, bcfg, costs_orig, idx_train, None)
        costs = np.full(n, r_.node_cost(), np.int64)
        Ac = clean_adj(A)
        nodes = bl.select_by_score(bl.scores(meth, Ac, n), idx_train, Ledger(Ac, costs), target - r_.storage_ints())
        tot = audit_ints(costs, nodes, Ac) + r_.storage_ints()
        assert tot <= target
        assert np.array_equal(x_used[nodes], r_.transform(X)[nodes])
        print(f"[8] baseline {meth}: shipped={tot} <= {target}, nodes={len(nodes)}")

    # (9) fit on the training pool only
    otr = pl.distill(X, A, idx_train, ds, frac, m_dir,
                     cfg=pl.Config(h_tree=2, k_ppr=2, reduce="pca", pca_fit="train"), verbose=False)
    check_run(otr, X, A, ds, frac, m_dir)
    assert otr["reducer"].n_fit == len(idx_train)
    print(f"[9] pca_fit=train: n_fit={otr['reducer'].n_fit}")
    # (10) --budget switch: bonsai = frac * size_full / 2, consistent = frac * C(V); same Gamma for baselines
    from budget import size, FULL_DTYPE
    for bud in ["consistent", "bonsai"]:
        for dset, Xb in [("cora", Xc), (ds, X)]:
            ob = pl.distill(Xb, A, idx_train, dset, 0.005, m_dir,
                            cfg=pl.Config(h_tree=2, k_ppr=2, budget=bud, reduce="auto"), verbose=False)
            rb = ob["report"]
            exp = (int(0.005 * size(n, m_dir, Xb.shape[1], FULL_DTYPE[dset]) / 2) if bud == "bonsai"
                   else int(0.005 * (node_costs(Xb, dset).sum() + 2 * (m_dir // 2))))
            assert rb["target_ints"] == exp and rb["budget"] == bud, (rb["target_ints"], exp)
            assert rb["ints"] <= rb["target_ints"]
            assert audit_ints(ob["costs"], ob["asm"]["nodes"], A) == rb["graph_ints"]
            print(f"[10] budget={bud:<10} {dset:<10}: target={rb['target_ints']}, shipped={rb['ints']}, "
                  f"nodes={rb['n_selected']}, k={rb['k_clusters']}, reduce={rb['reduction_note'][:18]}, "
                  f"ratio_consistent={rb['realized_ratio_consistent']:.4f}, ratio_vs_full={rb['realized_ratio_vs_full']:.5f}")
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
