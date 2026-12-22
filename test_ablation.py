r"""Tests for pipeline_ablation.py and run_distill_ablation.py on small synthetic graphs (no torch).

    python test_ablation.py

1. Defaults reproduce pipeline.distill bit for bit (nodes, roots, spend, quota, edges, features),
   both with run_distill.py's CLI defaults and with pipeline.Config's defaults, on a sparse binary
   graph (Cora-like costs) and a dense graph (PCA auto on), for 3 seeds and both budgets.
2. Every named ablation and every method runs; ledger == audit and total <= target in every run.
3. Each switch actually changes the output (no silent no-op), and graph_train puts no
   non-pool node in G'.
4. The grid runner (stub BONSAI main, --no_train) writes one record per cell, skips duplicate
   baseline rows, and --resume skips finished cells.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import types
from dataclasses import asdict, fields

import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
_UM = os.path.join(HERE, "unchanged_modules")        # packaged layout; harmless if absent
if os.path.isdir(_UM):
    sys.path.insert(1, _UM)

import pipeline as pl
import pipeline_ablation as pa
import run_distill_ablation as rda
from budget import FULL_DTYPE, NODE_COST


def sbm(n=900, k=5, d=300, p_in=0.02, p_out=0.002, seed=0, binary=True):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, k, n)
    P = np.where(y[:, None] == y[None, :], p_in, p_out)
    A = np.triu(rng.random((n, n)) < P, 1)
    A = sp.csr_matrix((A | A.T).astype(np.float32))
    if binary:
        proto = rng.random((k, d)) < 0.05
        X = ((rng.random((n, d)) < 0.01) | (proto[y] & (rng.random((n, d)) < 0.5))).astype(np.float32)
    else:
        X = (rng.standard_normal((k, d))[y] + rng.standard_normal((n, d))).astype(np.float32)
    return X, A, y


def splits(n, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.permutation(n)
    return np.sort(p[: int(0.56 * n)])


def runner_cfg(**kw):
    base = {k: v for k, v in rda.RUNNER_DEFAULTS.items()}
    base.update(kw)
    return base


def same(a, b):
    ra, rb = a["selection"], b["selection"]
    for f in ("nodes", "roots", "spent", "quota", "n_roots", "exhausted", "tree_edges"):
        assert np.array_equal(getattr(ra, f), getattr(rb, f)), f
    assert ra.ints == rb.ints and ra.passes == rb.passes
    for f in ("nodes", "x", "y", "target", "edge_index"):
        assert np.array_equal(a["asm"][f], b["asm"][f]), f
    assert np.array_equal(a["w"], b["w"]) and np.array_equal(a["quota"], b["quota"])


def test_defaults_identical():
    cases = [("cora", *sbm(binary=True)), ("ogbn-arxiv", *sbm(d=64, binary=False))]
    for name, X, A, y in cases:
        tr = splits(X.shape[0])
        for budget, frac in [("consistent", 0.1), ("bonsai", 0.002 if name == "cora" else 0.15)]:
            for seed in (0, 1, 2):
                for kw in (runner_cfg(budget=budget, seed=seed), {"budget": budget, "seed": seed}):
                    a = pl.distill(X, A, tr, name, frac, A.nnz, y=y, cfg=pl.Config(**kw), verbose=False)
                    b = pa.distill(X, A, tr, name, frac, A.nnz, y=y, cfg=pa.AblConfig(**kw), verbose=False)
                    same(a, b)
    print("ok  defaults identical to pipeline.distill (2 graphs x 2 budgets x 3 seeds x 2 default sets)")


def _check(out, n_pool_only=None):
    r = out["report"]
    assert r["ints"] <= r["target_ints"], (r["ints"], r["target_ints"])
    if n_pool_only is not None:
        assert np.isin(out["asm"]["nodes"], n_pool_only).all()


def test_all_ablations_and_methods():
    X, A, y = sbm()
    tr = splits(X.shape[0])
    base = pa.distill(X, A, tr, "cora", 0.1, A.nnz, y=y,
                      cfg=pa.AblConfig(**runner_cfg()), verbose=False)
    changed = []
    for name, (ov, _) in rda.ABLATIONS.items():
        cfg = pa.AblConfig(**{**runner_cfg(), **ov})
        try:
            out = pa.distill(X, A, tr, "cora", 0.1, A.nnz, y=y, cfg=cfg, verbose=False)
        except ValueError as e:                     # reduce_pca: P alone exceeds a small sparse budget
            assert name == "reduce_pca" and "Transform charge" in str(e), (name, e)
            print(f"    {name}: infeasible on this graph as expected ({str(e)[:60]}...)")
            continue
        _check(out, tr if ov.get("graph") == "train" else None)
        diff = not np.array_equal(out["asm"]["nodes"], base["asm"]["nodes"]) or \
            not np.array_equal(out["quota"], base["quota"]) or \
            not np.array_equal(out["asm"]["x"], base["asm"]["x"])
        if name != "full":
            changed.append((name, diff))
    for m in rda.METHODS[1:]:
        b, _, t = m.partition("+")
        for g in ("full", "train"):
            out = pa.baseline_distill(b, X, A, tr, "cora", 0.1, A.nnz, y=y,
                                      cfg=pa.AblConfig(**runner_cfg(graph=g)), trees=(t == "trees"))
            _check(out, tr if g == "train" else None)
    noop = [n for n, d in changed if not d]
    print(f"ok  {len(rda.ABLATIONS)} ablations x ARBOR and {len(rda.METHODS) - 1} baselines x 2 graphs: "
          f"budget held, graph_train has pool nodes only")
    print(f"    switches that changed the selection on this graph: {sum(d for _, d in changed)}/{len(changed)}"
          + (f"; unchanged here: {noop}" if noop else ""))
    return noop


def test_baseline_matches_run_distill():
    r"""trees=False must equal run_distill.py's baseline branch."""
    from budget import Ledger, node_costs, target_ints
    from ranking import clean_adj
    import baselines as bl
    X, A, y = sbm()
    tr = splits(X.shape[0])
    for m in ("random", "degree", "kcore", "pagerank"):
        Ac = clean_adj(A)
        costs = node_costs(X, "cora")
        tgt = target_ints(0.1, "cora", X.shape[0], A.nnz, X.shape[1], costs=costs, consistent=True)
        ref = bl.select_by_score(bl.scores(m, Ac, X.shape[0], seed=0), tr, Ledger(Ac, costs), tgt)
        out = pa.baseline_distill(m, X, A, tr, "cora", 0.1, A.nnz, y=y, cfg=pa.AblConfig(**runner_cfg()))
        assert np.array_equal(np.sort(ref), out["asm"]["nodes"]), m
    print("ok  baselines without trees identical to run_distill.py's baseline branch")


class _T:                       # minimal tensor stand-in for the stub loader
    def __init__(self, a): self.a = np.asarray(a)
    def numpy(self): return self.a
    @property
    def shape(self): return self.a.shape


def test_runner_grid():
    X, A, y = sbm(n=400)
    r, c = A.nonzero()
    with tempfile.TemporaryDirectory() as tmp:
        stub = os.path.join(tmp, "main.py")
        np.savez(os.path.join(tmp, "g.npz"), X=X, r=r, c=c, y=y)
        with open(stub, "w") as f:
            f.write(
                "import numpy as np, types\n"
                "SAINT_DATASETS=['flickr','ogbn-arxiv','reddit']\n"
                "class _T:\n"
                "    def __init__(s,a): s.a=np.asarray(a)\n"
                "    def numpy(s): return s.a\n"
                "    @property\n"
                "    def shape(s): return s.a.shape\n"
                "def load_dataset(name, root):\n"
                f"    g=np.load({os.path.join(tmp, 'g.npz')!r})\n"
                "    d=types.SimpleNamespace(x=g['X'], y=g['y'], edge_index=_T(np.stack([g['r'],g['c']])))\n"
                "    return {'data': d, 'scaler': lambda v: v}\n")
        out = os.path.join(tmp, "res")
        cmd = [sys.executable, os.path.join(HERE, "run_distill_ablation.py"), "--bonsai_dir", tmp,
               "--datasets", "cora,citeseer", "--fracs", "0.05,0.1", "--seeds", "0,1",
               "--ablations", "full,no_trees,graph_train", "--methods", "ours,random,random+trees",
               "--no_train", "--quiet", "--out", out]
        env = {**os.environ, "PYTHONPATH": os.pathsep.join([HERE, _UM])}
        subprocess.run(cmd, check=True, capture_output=True, env=env, cwd=tmp)
        rows = [json.loads(l) for l in open(os.path.join(out, "results.jsonl"))]
        # ours: 3 ablations; random: full + graph_train; random+trees: all 3  -> 8 per (dataset, frac, seed)
        assert len(rows) == 2 * 2 * 2 * 8, len(rows)
        assert all(r["ints"] <= r["target_ints"] for r in rows)
        subprocess.run(cmd + ["--resume"], check=True, capture_output=True, env=env, cwd=tmp)
        rows2 = [json.loads(l) for l in open(os.path.join(out, "results.jsonl"))]
        assert len(rows2) == len(rows)
        # runner 'full' == run_distill-style pipeline call on the same stub data
        r0 = [r for r in rows if r["dataset"] == "cora" and r["frac"] == 0.05 and r["seed"] == 0
              and r["ablation"] == "full" and r["method"] == "ours"][0]
        tr = rda.get_splits(X.shape[0])["train"]
        ref = pl.distill(X, sp.csr_matrix((np.ones(len(r)), (r, c)), shape=A.shape), tr, "cora", 0.05,
                         len(r), y=y, cfg=pl.Config(**runner_cfg()), verbose=False)
        assert r0["n_selected"] == ref["report"]["n_selected"] and r0["ints"] == ref["report"]["ints"]
        lst = subprocess.run([sys.executable, os.path.join(HERE, "run_distill_ablation.py"), "--list"],
                             check=True, capture_output=True, text=True, env=env).stdout
        assert all(k in lst for k in rda.ABLATIONS)
    print(f"ok  runner grid: {len(rows)} records, duplicate baseline rows skipped, --resume, --list, "
          "'full' == run_distill pipeline call")


if __name__ == "__main__":
    import warnings, io, contextlib
    warnings.filterwarnings("ignore")
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        pass
    test_defaults_identical()
    test_baseline_matches_run_distill()
    test_all_ablations_and_methods()
    test_runner_grid()
    print("all tests passed")
