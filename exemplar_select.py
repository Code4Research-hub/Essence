r"""Alg. 6 (corrected): sequential exemplar-tree construction under hard quotas.

(File is NOT called select.py on purpose: that would shadow the stdlib module.)

For every cluster j (in Alg. 7 order) we walk its ranked roots, build a PPR tree
for each root, and commit the largest connected prefix (leaf-first pruning) that
fits   min(quota_j - spent_j,  target - ledger.ints)   ints.  Cost = new node
features + new induced edges (see budget.Ledger), charged to the claiming
cluster.  Roots already selected are skipped.

Fixes vs. the draft algorithm
  * quotas are in ints (bytes/2), roots are NOT budgeted;
  * the per-cluster allowance is hard, so cluster order only affects who claims
    overlapping nodes;
  * unspent allowance (clusters that ran out of candidates) is redistributed
    to the remaining clusters in further passes, in proportion to soft mass;
  * a root that does not fit is retried after redistribution.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from budget import Ledger, apportion
from ppr_tree import PPRTreeBuilder, fit_prefix, pruning_order


@dataclass
class SelectionResult:
    nodes: np.ndarray        # selected node ids (sorted)
    roots: np.ndarray        # roots that were (at least partially) committed
    spent: np.ndarray        # (k,) ints charged per cluster
    quota: np.ndarray        # (k,) final per-cluster allowance
    n_roots: np.ndarray      # (k,) committed trees per cluster
    exhausted: np.ndarray    # (k,) bool: ran out of candidate roots
    tree_edges: np.ndarray   # (m, 2) parent->child edges of committed (pruned) trees
    ints: int
    passes: int


def select_exemplars(
    builder: PPRTreeBuilder,
    ledger: Ledger,
    ranked,
    order,
    quota,
    w,
    target: int,
    patience: int = 100,
    max_passes: int = 4,
) -> SelectionResult:
    k = len(ranked)
    quota = np.asarray(quota, dtype=np.int64).copy()
    w = np.asarray(w, dtype=np.float64)
    spent = np.zeros(k, np.int64)
    n_roots = np.zeros(k, np.int64)
    ptr = np.zeros(k, np.int64)
    exhausted = np.zeros(k, bool)
    pending = [[] for _ in range(k)]
    roots, tedges = [], []

    def run(j: int):
        r = ranked[j]
        skipped, fails = [], 0
        finished = False
        v_back = None
        while True:
            if pending[j]:
                v = pending[j].pop(0)
            elif ptr[j] < len(r):
                v = int(r[ptr[j]])
                ptr[j] += 1
            else:
                finished = True
                break
            if ledger.inS[v]:
                continue
            allowed = min(int(quota[j] - spent[j]), int(target - ledger.ints))
            if allowed <= 0:
                v_back = v
                break
            nodes, par, sc = builder.build(v, ledger.inS)
            ordr = pruning_order(par, sc)
            seq = nodes[ordr]
            ok, delta = ledger.try_add(seq, ledger.ints + allowed)
            p = len(seq)
            if not ok:
                p = fit_prefix(ledger, seq, allowed)
                if p == 0:
                    skipped.append(v)
                    fails += 1
                    if fails >= patience:
                        break
                    continue
                ok, delta = ledger.try_add(seq[:p], ledger.ints + allowed)
                assert ok
            spent[j] += delta
            n_roots[j] += 1
            roots.append(v)
            fails = 0
            if p > 1:
                idx = ordr[1:p]
                tedges.append(np.stack([nodes[par[idx]], nodes[idx]], axis=1))
        back = skipped + ([v_back] if v_back is not None else [])
        pending[j] = back + pending[j]
        exhausted[j] = finished and not back

    active = list(order)
    passes = 0
    for it in range(max_passes):
        before = ledger.ints
        for j in active:
            run(j)
        passes += 1
        slack = int(target - ledger.ints)
        recv = [j for j in order if not exhausted[j]]
        if slack <= 0 or not recv or (it > 0 and ledger.ints == before):
            break
        share = apportion(w[recv], slack)
        for j, s in zip(recv, share):
            quota[j] = spent[j] + s
        active = recv

    nodes = ledger.nodes()
    te = np.concatenate(tedges) if tedges else np.zeros((0, 2), np.int64)
    return SelectionResult(nodes=nodes, roots=np.array(roots, dtype=np.int64), spent=spent,
                           quota=quota, n_roots=n_roots, exhausted=exhausted,
                           tree_edges=te, ints=ledger.ints, passes=passes)
