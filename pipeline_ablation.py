r"""Ablation version of pipeline.distill: every ARBOR component can be switched or replaced.

With the default AblConfig() (or the run_distill_ablation.py defaults) the output is
identical to pipeline.distill (tested in test_ablation.py). Every new switch is OFF by default.

Switches added on top of pipeline.Config (all label-free):
  graph          full | train     graph used for WL, k-core, PPR trees, ledger and edges of G'
                                  ("train" = A restricted to the training pool; budget is still
                                  measured on the ORIGINAL graph)
  cluster        birch | birch_l2 | kmeans | single
                                  birch_l2: BIRCH on row-L2-normalised z (removes the degree/norm effect)
                                  kmeans:   k-means with the same k as BIRCH found
                                  single:   one cluster (no clustering at all)
  mass           soft | hard | uniform   (soft/hard already exist; uniform = equal weight per cluster)
  floor_min_size clusters with fewer members get no guaranteed floor (0 = floor for every cluster, current)
  rank           central | random | degree   order of roots inside a cluster
                                  (central = current score rho_feat + lam*(1-rho_struct))
Existing switches that are ablations too: norm, h, proj_dim, max_clusters, stats, gamma, floor_mult,
lam, order, h_tree (0 = no trees), k_ppr, tree_s_aware, reduce, pca_fit, pool, connect, budget.

Baselines with trees: baseline_distill(method, ..., trees=True) ranks the pool by the baseline score
and grows the same PPR trees from those roots in one "cluster" (isolates the value of the trees).
"""
from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, asdict

import numpy as np
import scipy.sparse as sp

import pipeline as pl
from pipeline import Config, reduce_step, _rss_gb
from aggregate_features import wl_aggregate
from assemble import assemble
from birch_clustering import ClusterModel, birch_cluster, soft_mass, _onehot, _chunks
from budget import (Ledger, apportion, audit_ints, estimate_node_budget, full_graph_ints,
                    max_clusters_rule, node_costs, size, target_ints, FULL_DTYPE)
from exemplar_select import select_exemplars
from ppr_tree import PPRTreeBuilder
from ranking import clean_adj, cluster_order, kcore, rank_clusters, percentile_rank
import baselines as bl

GRAPHS = ("full", "train")
CLUSTERS = ("birch", "birch_l2", "kmeans", "single")
MASSES = ("soft", "hard", "uniform")
RANKS = ("central", "random", "degree")


@dataclass
class AblConfig(Config):
    graph: str = "full"
    cluster: str = "birch"
    floor_min_size: int = 0
    rank: str = "central"


def check(cfg: AblConfig) -> None:
    for name, ok in [("graph", GRAPHS), ("cluster", CLUSTERS), ("mass", MASSES), ("rank", RANKS),
                     ("norm", ("bonsai", "rw", "sym")), ("order", ("kcore", "none")),
                     ("budget", ("consistent", "bonsai")), ("pool", ("train", "all")),
                     ("reduce", ("none", "pca", "rp", "auto")), ("pca_fit", ("all", "train")),
                     ("stats", ("exact", "cf"))]:
        if getattr(cfg, name) not in ok:
            raise ValueError(f"{name}={getattr(cfg, name)!r} not in {ok}")


# ----------------------------------------------------------------------------- helpers
def restrict_graph(A: sp.csr_matrix, keep_nodes) -> sp.csr_matrix:
    r"""A[T, T] embedded in n x n (nodes outside T become isolated)."""
    n = A.shape[0]
    m = np.zeros(n)
    m[np.asarray(keep_nodes)] = 1.0
    D = sp.diags(m)
    out = (D @ A @ D).tocsr()
    out.eliminate_zeros()
    out.sort_indices()
    return out


def model_from_labels(z: np.ndarray, labels: np.ndarray, n0: float = 5.0, floor_frac: float = 1e-3,
                      chunk: int = 20000) -> ClusterModel:
    r"""Same 'exact' statistics as birch_cluster (centred, shrunk, floored diagonal variances)
    for an arbitrary hard partition (k-means, single cluster)."""
    n, d = z.shape
    center = np.asarray(z, dtype=np.float64).mean(axis=0)
    _, labels = np.unique(labels, return_inverse=True)
    k = int(labels.max()) + 1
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
    return ClusterModel(labels=labels.astype(np.int64), N=N, mu=mu, var=var, pi=N / N.sum(),
                        center=center, threshold=float("nan"), k=k)


def cluster_step(z_pool: np.ndarray, kmax: int, cfg: AblConfig):
    r"""Returns (ClusterModel, z used by mass/ranking)."""
    if cfg.cluster == "birch":
        return birch_cluster(z_pool, max_clusters=kmax, branching=cfg.branching, seed=cfg.seed,
                             stats=cfg.stats, n0=cfg.n0), z_pool
    if cfg.cluster == "birch_l2":
        nrm = np.linalg.norm(z_pool, axis=1, keepdims=True)
        zn = (z_pool / np.maximum(nrm, 1e-12)).astype(np.float32)
        return birch_cluster(zn, max_clusters=kmax, branching=cfg.branching, seed=cfg.seed,
                             stats=cfg.stats, n0=cfg.n0), zn
    if cfg.cluster == "single":
        return model_from_labels(z_pool, np.zeros(len(z_pool), np.int64), cfg.n0), z_pool
    # kmeans: same k that BIRCH would reach on these data (so only the partition changes)
    from sklearn.cluster import KMeans
    k = birch_cluster(z_pool, max_clusters=kmax, branching=cfg.branching, seed=cfg.seed,
                      stats=cfg.stats, n0=cfg.n0).k
    k = int(max(1, min(k, len(z_pool))))
    lab = KMeans(n_clusters=k, n_init=3, random_state=cfg.seed).fit(z_pool).labels_
    return model_from_labels(z_pool, lab, cfg.n0), z_pool


def mass_step(z_pool, model: ClusterModel, cfg: AblConfig) -> np.ndarray:
    if cfg.mass == "soft":
        return soft_mass(z_pool, model)
    if cfg.mass == "hard":
        return model.N.astype(np.float64)
    return np.ones(model.k)


def apportion_ablation(w, total, gamma, floor_each, N, floor_min_size) -> np.ndarray:
    r"""floor_min_size <= 1: exactly budget.apportion. Otherwise only clusters with
    N_j >= floor_min_size get the floor; the rest of `total` is split by w as usual."""
    if floor_min_size <= 1 or floor_each <= 0:
        return apportion(w, total, gamma=gamma, floor_each=floor_each)
    big = np.asarray(N) >= floor_min_size
    nb = int(big.sum())
    base = np.zeros(len(w), np.int64)
    if nb:
        base[big] = int(min(floor_each, total // nb))
    rest = apportion(w, int(total - base.sum()), gamma=gamma, floor_each=0)
    return base + rest


def rank_step(model, z_pool, pool, core, A, cfg: AblConfig):
    if cfg.rank == "central":
        return rank_clusters(model, z_pool, pool, core, lam=cfg.lam, seed=cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    deg = np.diff(A.indptr)
    order = np.argsort(model.labels, kind="stable")
    bounds = np.concatenate([[0], np.cumsum(np.bincount(model.labels, minlength=model.k))])
    out = []
    for j in range(model.k):
        idx = order[bounds[j]:bounds[j + 1]]
        idx = idx[rng.permutation(len(idx))]
        if cfg.rank == "degree":                       # highest degree first, ties random
            idx = idx[np.argsort(-deg[pool[idx]], kind="stable")]
        out.append(pool[idx])
    return out


# ----------------------------------------------------------------------------- ARBOR
def distill(x, adj, idx_train, dataset: str, frac: float, m_directed: int, y=None,
            cfg: AblConfig | None = None, verbose: bool = True, prescale=None) -> dict:
    r"""Same steps and outputs as pipeline.distill, with the ablation switches."""
    cfg = cfg or AblConfig()
    check(cfg)
    T, t0 = {}, time.perf_counter()

    def tick(name):
        nonlocal t0
        t1 = time.perf_counter()
        T[name] = t1 - t0
        t0 = t1
        if verbose:
            print(f"  [{name:<9}] {T[name]:7.2f}s   (peak RSS {_rss_gb():.2f} GB)")

    n, d = x.shape
    A_full = clean_adj(adj)
    costs_orig = node_costs(x, dataset)
    whole = full_graph_ints(costs_orig, m_directed)
    target = target_ints(frac, dataset, n, m_directed, d, costs=costs_orig,
                         consistent=(cfg.budget == "consistent"))
    if target >= whole:
        warnings.warn(f"Budget ({target}) >= whole graph ({whole}): this is not a real condensation.")
    idx_train = np.asarray(idx_train, dtype=np.int64)
    pool = idx_train if cfg.pool == "train" else np.arange(n)
    train_mask = np.zeros(n, bool)
    train_mask[idx_train] = True
    A = restrict_graph(A_full, pool) if cfg.graph == "train" else A_full
    tick("setup")

    x_used, reducer, red_note = reduce_step(x, cfg, costs_orig, pool, prescale)
    if reducer is not None:
        costs = np.full(n, reducer.node_cost(), dtype=np.int64)
        overhead = reducer.storage_ints()
    else:
        costs, overhead = costs_orig, 0
    if verbose:
        print(f"  [reduce   ] {red_note}" + (f", transform charge {overhead} ints" if overhead else ""))
    tick("reduce")

    z = wl_aggregate(x_used, A, h=cfg.h, norm=cfg.norm, proj_dim=cfg.proj_dim, seed=cfg.seed)
    tick("wl")

    n_prime = estimate_node_budget(target - overhead, costs)
    kmax = cfg.max_clusters or max_clusters_rule(n_prime)
    kmax = int(max(2, min(kmax, len(pool) // 2)))
    model, z_pool = cluster_step(z[pool], kmax, cfg)
    tick("cluster")

    w = mass_step(z_pool, model, cfg)
    floor_each = int(cfg.floor_mult * np.median(costs[pool]))
    reserve = int(cfg.connect_reserve * target) if cfg.connect else 0
    avail = target - reserve - overhead
    if avail <= 0:
        raise ValueError(f"Transform charge ({overhead} ints) leaves no budget (target {target}, "
                         f"reserve {reserve}); lower --pca_dim or use --reduce none/rp.")
    quota = apportion_ablation(w, avail, cfg.gamma, floor_each, model.N, cfg.floor_min_size)
    tick("mass+quota")

    core = kcore(A)
    ranked = rank_step(model, z_pool, pool, core, A, cfg)
    order = (cluster_order(ranked, core, cfg.top) if cfg.order == "kcore" else np.arange(model.k))
    tick("rank")

    builder = PPRTreeBuilder(A, cfg.h_tree, cfg.k_ppr, cfg.eps, cfg.alpha, cfg.tree_s_aware)
    ledger = Ledger(A, costs)
    sel = select_exemplars(builder, ledger, ranked, order, quota, w, avail, cfg.patience)
    tick("select")

    asm = assemble(sel.nodes, A, x_used, y if y is not None else np.zeros(n, np.int64),
                   train_mask, costs, z=z, connect=cfg.connect,
                   max_connectors=(target - overhead - sel.ints) // 2 if cfg.connect else None)
    tick("assemble")

    audit = audit_ints(costs, sel.nodes, A)
    assert audit == sel.ints, (audit, sel.ints)
    total_ints = asm["ints"] + overhead
    assert total_ints <= target, (total_ints, target)
    size_full = size(n, m_directed, d, FULL_DTYPE[dataset])
    report = _report(dataset, frac, cfg, target, whole, asm, overhead, reducer, red_note, costs_orig, pool,
                     size_full, T)
    singleton = model.N == 1
    report.update({
        "k_clusters": int(model.k), "bonsai_T": model.threshold,
        "largest_cluster_share": float(model.N.max() / model.N.sum()),
        "n_singleton_clusters": int(singleton.sum()),
        "quota_share_singletons": float(quota[singleton].sum() / max(quota.sum(), 1)),
        "n_roots": int(len(sel.roots)), "roots_from_singletons": int(sel.n_roots[singleton].sum()),
        "passes": sel.passes, "clusters_exhausted": int(sel.exhausted.sum()),
        "w_vs_N_corr": float(np.corrcoef(w, model.N)[0, 1]) if model.k > 1 and np.std(w) > 0 else 1.0,
        "config": asdict(cfg),
    })
    return {"asm": asm, "report": report, "selection": sel, "model": model, "z": z,
            "ranked": ranked, "quota": quota, "w": w, "adj": A, "costs": costs, "pool": pool,
            "reducer": reducer, "x_used": x_used, "costs_orig": costs_orig, "target": int(target),
            "overhead": int(overhead)}


def _report(dataset, frac, cfg, target, whole, asm, overhead, reducer, red_note, costs_orig, pool,
            size_full, T):
    total = asm["ints"] + overhead
    return {
        "dataset": dataset, "frac": frac, "budget": cfg.budget, "target_ints": int(target),
        "whole_graph_ints": int(whole), "target_ge_whole": bool(target >= whole),
        "n_selected": int(len(asm["nodes"])), "n_target_nodes": int(asm["target"].sum()),
        "n_edges": asm["n_edges"], "n_components": asm["n_components"], "ints": int(total),
        "graph_ints": int(asm["ints"]), "transform_ints": int(overhead),
        "reduction": reducer.info() if reducer is not None else None, "reduction_note": red_note,
        "raw_mean_node_cost": float(np.mean(costs_orig[pool])),
        "budget_used": total / target if target else 0.0,
        "realized_ratio_consistent": total / whole,
        "realized_ratio_vs_full": 2 * total / size_full,
        "time_s": T, "time_total_s": sum(T.values()), "peak_rss_gb": _rss_gb(),
    }


# ----------------------------------------------------------------------------- baselines
def baseline_distill(method: str, x, adj, idx_train, dataset: str, frac: float, m_directed: int, y=None,
                     cfg: AblConfig | None = None, prescale=None, trees: bool = False) -> dict:
    r"""Label-free coreset baselines under the same Gamma, ledger and pool.

    trees=False: exactly run_distill.py's baseline branch (single nodes, induced edges).
    trees=True : roots in baseline order, each grown into the same PPR tree as ARBOR
                 (h_tree, k_ppr, eps, alpha, tree_s_aware from cfg), one cluster, one quota.
    cfg.graph="train" restricts the graph exactly as for ARBOR."""
    cfg = cfg or AblConfig()
    check(cfg)
    t = time.perf_counter()
    n, d = x.shape
    A_full = clean_adj(adj)
    costs_orig = node_costs(x, dataset)
    target = target_ints(frac, dataset, n, m_directed, d, costs=costs_orig,
                         consistent=(cfg.budget == "consistent"))
    whole = full_graph_ints(costs_orig, m_directed)
    idx_train = np.asarray(idx_train, dtype=np.int64)
    pool = idx_train if cfg.pool == "train" else np.arange(n)
    A = restrict_graph(A_full, pool) if cfg.graph == "train" else A_full
    x_used, reducer, red_note = reduce_step(x, cfg, costs_orig, pool, prescale)
    costs = np.full(n, reducer.node_cost(), np.int64) if reducer is not None else costs_orig
    overhead = reducer.storage_ints() if reducer is not None else 0
    if overhead >= target:
        raise ValueError(f"Transform charge ({overhead}) >= budget ({target}).")
    sc = bl.scores(method, A, n, seed=cfg.seed)
    ledger = Ledger(A, costs)
    if trees:
        ranked = [pool[np.argsort(-sc[pool], kind="stable")]]
        builder = PPRTreeBuilder(A, cfg.h_tree, cfg.k_ppr, cfg.eps, cfg.alpha, cfg.tree_s_aware)
        avail = target - overhead
        sel = select_exemplars(builder, ledger, ranked, np.arange(1), np.array([avail]), np.ones(1),
                               avail, cfg.patience)
        nodes = sel.nodes
    else:
        nodes = bl.select_by_score(sc, pool, ledger, target - overhead)
    mask = np.zeros(n, bool)
    mask[idx_train] = True
    asm = assemble(nodes, A, x_used, y if y is not None else np.zeros(n, np.int64), mask, costs,
                   connect=False, max_connectors=None)
    assert audit_ints(costs, nodes, A) == asm["ints"]
    assert asm["ints"] + overhead <= target
    size_full = size(n, m_directed, d, FULL_DTYPE[dataset])
    report = _report(dataset, frac, cfg, target, whole, asm, overhead, reducer, red_note, costs_orig, pool,
                     size_full, {"total": time.perf_counter() - t})
    report.update({"baseline_trees": bool(trees), "config": asdict(cfg)})
    return {"asm": asm, "report": report, "reducer": reducer, "x_used": x_used, "pool": pool,
            "target": int(target), "overhead": int(overhead)}
