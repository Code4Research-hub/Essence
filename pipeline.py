r"""End-to-end distillation: [label-free feature reduction] -> WL aggregation -> BIRCH -> soft mass -> byte
apportionment -> per-cluster ranking -> PPR-tree selection -> assembly.

Fully label-free: `y` is only carried along for the downstream trainer.
Pure numpy/scipy/numba - no torch needed here.
"""
from __future__ import annotations

import resource
import time
import warnings
from dataclasses import dataclass, asdict

import numpy as np
import scipy.sparse as sp

from aggregate_features import wl_aggregate
from assemble import assemble
from birch_clustering import birch_cluster, soft_mass
from budget import (Ledger, apportion, audit_ints, estimate_node_budget, full_graph_ints,
                    max_clusters_rule, node_costs, size, target_ints, FULL_DTYPE)
from exemplar_select import select_exemplars
from feature_reduce import LinearReducer, fit_reducer
from ppr_tree import PPRTreeBuilder
from ranking import clean_adj, cluster_order, kcore, rank_clusters


@dataclass
class Config:
    # Step 0: label-free linear feature reduction (replaces feature selection)
    reduce: str = "none"            # none | pca | rp | auto (pca only where it is cheaper per node)
    pca_dim: int | None = None      # explicit d' (overrides pca_energy)
    pca_energy: float = 0.95        # d' = smallest width reaching this explained-variance ratio
    pca_max_dim: int = 256          # cap on d' when chosen by energy
    pca_fit: str = "all"            # all | train  (rows used to fit mu and P; no labels either way)
    # Alg. 1
    h: int = 1
    norm: str = "bonsai"            # bonsai | rw | sym
    proj_dim: int | None = None     # random projection width before propagation
    # Alg. 2-3
    max_clusters: int | None = None  # None -> min(512, n'/4)
    branching: int = 50
    stats: str = "exact"            # exact | cf
    n0: float = 5.0
    mass: str = "soft"              # soft | hard   (ablation: w_j vs N_j)
    # Alg. 4
    gamma: float = 1.0
    floor_mult: float = 2.0         # per-cluster floor = floor_mult * median node cost
    # Alg. 5, 7
    lam: float = 1.0
    top: int = 5
    order: str = "kcore"            # kcore | none
    # Alg. 6
    h_tree: int = 2                 # 0 -> ranked nodes + induced edges (no trees)
    k_ppr: int = 3
    tree_s_aware: bool = False      # True: already-selected nodes do not use up k_ppr slots
    eps: float = 1e-4
    alpha: float = 0.15
    patience: int = 100
    # misc
    budget: str = "consistent"      # consistent: frac * C(V) (nnz-based, undirected edges)
                                    # bonsai:     frac * size_full / 2 (BONSAI's dense formula, main.py)
    pool: str = "train"             # train | all
    connect: bool = False
    connect_reserve: float = 0.02   # fraction of the budget held back for connector edges
    seed: int = 0


def _rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6   # Linux: KB -> GB


def reduce_step(x, cfg: Config, costs_orig: np.ndarray, pool: np.ndarray, prescale):
    r"""Fit/apply step 0. Returns (x_used, reducer or None, decision string)."""
    if cfg.reduce == "none":
        return x, None, "off"
    if cfg.reduce not in ("pca", "rp", "auto"):
        raise ValueError(f"unknown reduce={cfg.reduce!r}")
    xs = prescale(_np(x)) if prescale is not None else x
    rows = None if cfg.pca_fit == "all" else pool
    method = "pca" if cfg.reduce == "auto" else cfg.reduce
    red = fit_reducer(xs, method, dim=cfg.pca_dim, energy=cfg.pca_energy,
                      max_dim=cfg.pca_max_dim, rows=rows, seed=cfg.seed)
    raw_cost = float(np.mean(costs_orig[pool]))
    if cfg.reduce == "auto" and red.node_cost() >= raw_cost:
        return x, None, (f"auto-off: reduced node costs {red.node_cost()} ints >= "
                         f"mean raw cost {raw_cost:.1f} ints (d'={red.d_out})")
    if red.node_cost() >= raw_cost:
        warnings.warn(f"Reduction makes nodes MORE expensive: {red.node_cost()} ints vs "
                      f"{raw_cost:.1f} raw (d'={red.d_out}).")
    return red.transform(xs), red, f"on ({red.method}, d'={red.d_out})"


def _np(a):
    return a.cpu().numpy() if hasattr(a, "cpu") else a


def distill(x, adj, idx_train, dataset: str, frac: float, m_directed: int, y=None,
            cfg: Config | None = None, verbose: bool = True, prescale=None) -> dict:
    r"""prescale: optional callable applied to x before the reduction only (pass BONSAI's
    StandardScaler for SAINT datasets, so that Z = (scaler(X) - mu) P; evaluation then
    uses these Z as is, on both graphs). Ignored when no reduction is applied."""
    cfg = cfg or Config()
    T, t0 = {}, time.perf_counter()

    def tick(name):
        nonlocal t0
        t1 = time.perf_counter()
        T[name] = t1 - t0
        t0 = t1
        if verbose:
            print(f"  [{name:<9}] {T[name]:7.2f}s   (peak RSS {_rss_gb():.2f} GB)")

    n, d = x.shape
    A = clean_adj(adj)
    costs_orig = node_costs(x, dataset)                 # budget is always defined on the ORIGINAL graph
    whole = full_graph_ints(costs_orig, m_directed)
    if cfg.budget not in ("consistent", "bonsai"):
        raise ValueError(f"unknown budget={cfg.budget!r}")
    target = target_ints(frac, dataset, n, m_directed, d, costs=costs_orig,
                         consistent=(cfg.budget == "consistent"))
    if target >= whole:
        warnings.warn(f"Budget ({target}) >= whole graph ({whole}): this is not a real condensation.")
    idx_train = np.asarray(idx_train, dtype=np.int64)
    pool = idx_train if cfg.pool == "train" else np.arange(n)
    train_mask = np.zeros(n, bool)
    train_mask[idx_train] = True
    tick("setup")

    # Step 0: Z = (X - mu) P on ALL nodes; the condensed graph ships Z rows, plus (P, c) once.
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
    z_pool = z[pool]
    model = birch_cluster(z_pool, max_clusters=kmax, branching=cfg.branching, seed=cfg.seed,
                          stats=cfg.stats, n0=cfg.n0)
    tick("birch")

    w = soft_mass(z_pool, model) if cfg.mass == "soft" else model.N.astype(np.float64)
    floor_each = int(cfg.floor_mult * np.median(costs[pool]))
    reserve = int(cfg.connect_reserve * target) if cfg.connect else 0
    avail = target - reserve - overhead                  # ints left for nodes + edges
    if avail <= 0:
        raise ValueError(f"Transform charge ({overhead} ints) leaves no budget (target {target}, "
                         f"reserve {reserve}); lower --pca_dim or use --reduce none/rp.")
    quota = apportion(w, avail, gamma=cfg.gamma, floor_each=floor_each)   # sum(quota) = Gamma_sel
    tick("mass+quota")

    core = kcore(A)
    ranked = rank_clusters(model, z_pool, pool, core, lam=cfg.lam, seed=cfg.seed)
    order = (cluster_order(ranked, core, cfg.top) if cfg.order == "kcore"
             else np.arange(model.k))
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
    total_ints = asm["ints"] + overhead                  # what is actually shipped
    assert total_ints <= target, (total_ints, target)
    size_full = size(n, m_directed, d, FULL_DTYPE[dataset])
    report = {
        "dataset": dataset, "frac": frac, "budget": cfg.budget, "target_ints": int(target),
        "whole_graph_ints": int(whole), "target_ge_whole": bool(target >= whole),
        "k_clusters": int(model.k), "bonsai_T": model.threshold,
        "n_selected": int(len(sel.nodes)), "n_target_nodes": int(asm["target"].sum()),
        "n_roots": int(len(sel.roots)), "n_edges": asm["n_edges"],
        "n_components": asm["n_components"], "ints": int(total_ints),
        "graph_ints": int(asm["ints"]), "transform_ints": int(overhead),
        "reduction": reducer.info() if reducer is not None else None, "reduction_note": red_note,
        "raw_mean_node_cost": float(np.mean(costs_orig[pool])),
        "budget_used": total_ints / target if target else 0.0,
        "realized_ratio_consistent": total_ints / whole,          # matches your target_ints
        "realized_ratio_vs_full": 2 * total_ints / size_full,     # BONSAI dense formula, for reference
        "passes": sel.passes, "clusters_exhausted": int(sel.exhausted.sum()),
        "w_vs_N_corr": float(np.corrcoef(w, model.N)[0, 1]) if model.k > 1 else 1.0,
        "time_s": T, "time_total_s": sum(T.values()), "peak_rss_gb": _rss_gb(),
        "config": asdict(cfg),
    }
    return {"asm": asm, "report": report, "selection": sel, "model": model, "z": z,
            "ranked": ranked, "quota": quota, "w": w, "adj": A, "costs": costs, "pool": pool,
            "reducer": reducer, "x_used": x_used, "costs_orig": costs_orig, "target": int(target), "overhead": int(overhead)}
