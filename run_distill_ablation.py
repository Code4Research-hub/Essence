r"""Ablation runner for ARBOR: a grid over datasets x distillation ratios x selection seeds x
ablations x methods, evaluated with BONSAI's own code path (loader, split, GCN, train_model),
exactly like run_distill.py. run_distill.py itself is unchanged.

Put this file, pipeline_ablation.py and the usual ARBOR modules next to BONSAI's main.py
(or pass --bonsai_dir). Examples

    # list every named ablation and what it changes
    python run_distill_ablation.py --list

    # the full ARBOR (identical to run_distill.py with the same flags), 3 selection seeds
    python run_distill_ablation.py --datasets cora --fracs 0.05 --seeds 0,1,2

    # component ablations on three datasets and two ratios
    python run_distill_ablation.py --datasets cora,citeseer,pubmed --fracs 0.05,0.2 --seeds 0,1,2 \
        --ablations full,no_trees,rank_random,cluster_single,mass_hard,norm_sym --fresh_model

    # baselines, with and without ARBOR's PPR trees, at BONSAI's budget
    python run_distill_ablation.py --datasets cora --fracs 0.005,0.01 --budget bonsai \
        --methods random,degree,random+trees,degree+trees

    # everything (all ablations x all methods); resumes if interrupted
    python run_distill_ablation.py --datasets cora,citeseer,pubmed --fracs 0.05,0.2 --seeds 0,1,2 \
        --ablations all --methods ours,random,degree,kcore,pagerank,random+trees,degree+trees --resume

Every component switch is also a plain flag (e.g. --cluster kmeans --h_tree 1); a named ablation
is applied ON TOP of the flags, so "--norm sym --ablations no_trees" = sym operator without trees.
Defaults equal run_distill.py's defaults, so "--ablations full" reproduces it.

Outputs (in --out, default results_ablation/):
  results.jsonl                   one line per (dataset, frac, budget, seed, ablation, method)
  <dataset>_<frac>_<budget>_<ablation>_<method>_s<seed>.json   the same record, one file each
With --log_val every record also carries the best validation accuracy of each training run
(read from BONSAI's own TensorBoard scalars, training code untouched): choose settings on val_acc,
report acc (test).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import fields, asdict
from pathlib import Path

import numpy as np
from scipy.sparse import coo_array

import pipeline_ablation as pa
from assemble import to_pyg
from budget import FULL_DTYPE
from ensure_datasets import ensure_dataset
from run_distill import get_splits, evaluate, route_saint

# ----------------------------------------------------------------------------- named ablations
# name -> (overrides of AblConfig fields, what it tests). Applied on top of the CLI flags.
ABLATIONS: dict[str, tuple[dict, str]] = {
    "full":            ({}, "ARBOR as configured by the flags (reference row)"),
    # step 1: WL aggregation
    "norm_rw":         ({"norm": "rw"}, "WL operator D^-1(A+I) instead of BONSAI's D^-1(A+I)D^-1"),
    "norm_sym":        ({"norm": "sym"}, "WL operator D^-1/2(A+I)D^-1/2"),
    "wl_h0":           ({"h": 0}, "no WL propagation: cluster/rank on raw (reduced) features"),
    "wl_h2":           ({"h": 2}, "two WL hops"),
    # step 2: clustering
    "cluster_single":  ({"cluster": "single"}, "no clustering: one cluster holds the whole pool"),
    "cluster_kmeans":  ({"cluster": "kmeans"}, "k-means with the same k as BIRCH instead of BIRCH"),
    "cluster_birch_l2": ({"cluster": "birch_l2"}, "BIRCH on row-L2-normalised WL features"),
    "stats_cf":        ({"stats": "cf"}, "closed-form CF statistics instead of exact member statistics"),
    # step 3-4: mass and apportionment
    "mass_hard":       ({"mass": "hard"}, "quota by cluster size N_j instead of soft mass w_j"),
    "mass_uniform":    ({"mass": "uniform"}, "equal quota per cluster"),
    "gamma_0.5":       ({"gamma": 0.5}, "flatter apportionment toward small clusters"),
    "no_floor":        ({"floor_mult": 0.0}, "no guaranteed per-cluster floor"),
    "floor_min5":      ({"floor_min_size": 5}, "floor only for clusters with >= 5 members"),
    # step 5, 7: ranking and cluster order
    "rank_random":     ({"rank": "random"}, "random root order inside each cluster"),
    "rank_degree":     ({"rank": "degree"}, "highest-degree roots first inside each cluster"),
    "rank_feat_only":  ({"lam": 0.0}, "centrality score without the k-core term (lambda = 0)"),
    "order_none":      ({"order": "none"}, "clusters in index order instead of k-core order"),
    # step 6: PPR trees
    "no_trees":        ({"h_tree": 0}, "roots only (plus induced edges), no PPR trees"),
    "trees_h1":        ({"h_tree": 1}, "trees of depth 1"),
    "trees_h2":        ({"h_tree": 2}, "trees of depth 2"),
    "trees_k1":        ({"k_ppr": 1}, "fan-out 1 (PPR paths)"),
    "trees_k3":        ({"k_ppr": 3}, "fan-out 3"),
    "trees_s_aware":   ({"tree_s_aware": True}, "already-selected nodes do not use up k_ppr slots"),
    # step 8: assembly
    "connect":         ({"connect": True}, "connector edges between fragments (2% budget reserve)"),
    # step 0: feature reduction
    "reduce_none":     ({"reduce": "none"}, "no feature reduction"),
    "reduce_pca":      ({"reduce": "pca"}, "PCA on every dataset"),
    "reduce_rp":       ({"reduce": "rp"}, "Gaussian random projection (JL) instead of PCA"),
    "pca_fit_train":   ({"pca_fit": "train"}, "PCA fitted on the training pool only"),
    # leakage / scope
    "graph_train":     ({"graph": "train"}, "selection on the training graph A[T,T] only (no val/test nodes in G')"),
    "pool_all":        ({"pool": "all"}, "roots from all nodes (transductive variant)"),
}
METHODS = ("ours", "random", "degree", "kcore", "pagerank",
           "random+trees", "degree+trees", "kcore+trees", "pagerank+trees")

# run_distill.py's CLI defaults (they differ from pipeline.Config's in h_tree / k_ppr / reduce)
RUNNER_DEFAULTS = {"h": 1, "norm": "bonsai", "proj_dim": None, "max_clusters": None, "branching": 50,
                   "stats": "exact", "mass": "soft", "gamma": 1.0, "lam": 1.0, "order": "kcore",
                   "h_tree": 3, "k_ppr": 2, "eps": 1e-4, "alpha": 0.15, "pool": "train",
                   "connect_reserve": 0.02, "seed": 0, "budget": "consistent", "reduce": "auto",
                   "pca_dim": None, "pca_energy": 0.95, "pca_max_dim": 256, "pca_fit": "all"}
INT_OPTIONAL = {"proj_dim", "max_clusters", "pca_dim"}


def _csv(s, typ=str):
    return [typ(v) for v in s.split(",") if v.strip()]


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="print the named ablations and exit")
    ap.add_argument("--datasets", default="cora", help=f"comma list from {list(FULL_DTYPE)}")
    ap.add_argument("--fracs", default=None, help="comma list of distillation ratios, e.g. 0.005,0.01,0.05")
    ap.add_argument("--seeds", default="0", help="comma list of SELECTION seeds (cfg.seed)")
    ap.add_argument("--ablations", default="full", help="comma list of names (see --list) or 'all'")
    ap.add_argument("--methods", default="ours", help=f"comma list from {list(METHODS)}")
    ap.add_argument("--nepochs", default=100, type=int)
    ap.add_argument("--nruns", default=5, type=int, help="GCN training runs per distilled graph")
    ap.add_argument("--fresh_model", action="store_true", help="new GCN for every run (recommended for tables)")
    ap.add_argument("--log_val", action="store_true", help="also record best validation accuracy per run")
    ap.add_argument("--no_train", action="store_true", help="distil and report only")
    ap.add_argument("--symmetrize", action="store_true",
                    help="A = max(A, A^T) before everything (needed for directed lists, e.g. ogbn-arxiv via BONSAI's loader)")
    ap.add_argument("--fast_loader", action="store_true")
    ap.add_argument("--save", action="store_true", help="also save each distilled graph (.pt)")
    ap.add_argument("--save_dir", default="saved_ablation")
    ap.add_argument("--bonsai_dir", default=".")
    ap.add_argument("--root", default="datasets")
    ap.add_argument("--out", default="results_ablation")
    ap.add_argument("--resume", action="store_true", help="skip records already in <out>/results.jsonl")
    ap.add_argument("--quiet", action="store_true", help="no per-step timing output from the pipeline")
    for f in fields(pa.AblConfig):
        if f.name in ("seed",):
            continue
        default = RUNNER_DEFAULTS.get(f.name, f.default)
        if f.name in INT_OPTIONAL:
            ap.add_argument(f"--{f.name}", type=int, default=default)
        elif isinstance(default, bool):
            ap.add_argument(f"--{f.name}", action="store_true", default=default)
        else:
            ap.add_argument(f"--{f.name}", type=type(default), default=default)
    return ap


def make_cfg(args, ablation: str, seed: int) -> pa.AblConfig:
    base = {f.name: getattr(args, f.name) for f in fields(pa.AblConfig) if hasattr(args, f.name)}
    base["seed"] = seed
    base.update(ABLATIONS[ablation][0])
    cfg = pa.AblConfig(**base)
    pa.check(cfg)
    return cfg


class _ValRecorder:
    r"""Collects BONSAI's own 'acc/val' scalars (train_model logs one per epoch)."""
    runs: list = []

    @classmethod
    def install(cls):
        import tensorboardX
        real = tensorboardX.SummaryWriter
        if getattr(real, "_arbor_recorder", False):
            return

        class Recording(real):
            _arbor_recorder = True

            _last = None

            def __init__(self, *a, **k):
                # evaluate() never closes its writers; close the previous one
                # so file descriptors do not leak across a long grid.
                prev = Recording._last
                if prev is not None:
                    try:
                        prev.close()
                    except Exception:
                        pass
                super().__init__(*a, **k)
                Recording._last = self
                cls.runs.append([])

            def add_scalar(self, tag, value, *a, **k):
                if tag == "acc/val":
                    cls.runs[-1].append(float(value))
                return super().add_scalar(tag, value, *a, **k)

        tensorboardX.SummaryWriter = Recording


def run_one(args, bm, data, scaler, splits, adj, m_dir, dataset, frac, seed, ablation, method):
    cfg = make_cfg(args, ablation, seed)
    prescale = scaler if dataset in bm.SAINT_DATASETS else None
    t = time.perf_counter()
    if method == "ours":
        out = pa.distill(data.x, adj, splits["train"], dataset, frac, m_dir, y=data.y, cfg=cfg,
                         prescale=prescale, verbose=not args.quiet)
    else:
        base, _, tr = method.partition("+")
        out = pa.baseline_distill(base, data.x, adj, splits["train"], dataset, frac, m_dir, y=data.y,
                                  cfg=cfg, prescale=prescale, trees=(tr == "trees"))
    report = out["report"]
    report.update(method=method, ablation=ablation, seed=seed, select_s=time.perf_counter() - t,
                  ablation_desc=ABLATIONS[ablation][1])
    reducer = out["reducer"]
    x_full = out["x_used"] if reducer is not None else None
    merged = to_pyg(out["asm"]) if (args.save or not args.no_train) else None   # needs torch
    tag = f"{method}_{frac}_{cfg.budget}_{ablation}_s{seed}"
    if args.save:
        import torch
        Path(args.save_dir).mkdir(parents=True, exist_ok=True)
        torch.save({"data": merged, "orig_id": out["asm"]["nodes"], "report": report,
                    "reduction": None if reducer is None else {**reducer.info(), "P": reducer.P, "c": reducer.c},
                    "splits": {k: np.asarray(v) for k, v in splits.items()}},
                   Path(args.save_dir) / f"{dataset}-{tag}.pt")
    if not args.no_train:
        if args.log_val:
            _ValRecorder.install()
            _ValRecorder.runs.clear()
        acc, std = evaluate(merged, data, splits, scaler, dataset, args.nepochs, args.nruns, tag,
                            args.fresh_model, x_full=x_full)
        report.update(acc=acc, std=std, nruns=args.nruns, fresh_model=args.fresh_model)
        if args.log_val:
            best = [max(r) if r else float("nan") for r in _ValRecorder.runs]
            report.update(val_acc=float(np.mean(best)), val_acc_runs=best)
        print(rf"   acc {acc * 100:.2f} \pm {std * 100:.2f}")
    return report


def main():
    args = build_parser().parse_args()
    if args.list:
        w = max(map(len, ABLATIONS))
        for k, (ov, desc) in ABLATIONS.items():
            print(f"{k:<{w}}  {desc}   {ov if ov else ''}")
        return
    if args.fracs is None:
        sys.exit("--fracs is required (comma list)")
    datasets, fracs, seeds = _csv(args.datasets), _csv(args.fracs, float), _csv(args.seeds, int)
    ablations = list(ABLATIONS) if args.ablations == "all" else _csv(args.ablations)
    methods = _csv(args.methods)
    for a in ablations:
        if a not in ABLATIONS:
            sys.exit(f"unknown ablation {a!r}; see --list")
    for m in methods:
        if m not in METHODS:
            sys.exit(f"unknown method {m!r}; choose from {METHODS}")
    for d in datasets:
        if d not in FULL_DTYPE:
            sys.exit(f"unknown dataset {d!r}")
    for a in ablations:                                   # fail fast on bad combinations
        make_cfg(args, a, 0)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = out_dir / "results.jsonl"
    done = set()
    if args.resume and log.exists():
        for line in log.open():
            r = json.loads(line)
            done.add((r["dataset"], r["frac"], r["budget"], r["seed"], r["ablation"], r["method"]))

    for dataset in datasets:                              # before any run, so a failed download shows at once
        ensure_dataset(dataset, args.root)
    sys.path.insert(0, args.bonsai_dir)
    import main as bm                                     # BONSAI's main.py
    for dataset in datasets:
        route_saint(bm, dataset, args.fast_loader)
        ds = bm.load_dataset(dataset, root=args.root)
        data, scaler = ds["data"], ds["scaler"]
        n = data.x.shape[0]
        row, col = data.edge_index.numpy()
        adj = coo_array((np.ones(len(row)), (row, col)), shape=(n, n)).tocsr()
        if args.symmetrize:
            adj = adj.maximum(adj.T).tocsr()
            m_dir = int(adj.nnz - np.count_nonzero(adj.diagonal()))
        else:
            m_dir = data.edge_index.shape[1]
        x_orig = data.x                                   # evaluate() overwrites data.x; restore per run
        splits = get_splits(n)
        for frac in fracs:
            for ablation in ablations:
                for method in methods:
                    if not applies(ablation, method):
                        continue                          # switch has no effect on this method
                    for seed in seeds:
                        key = (dataset, frac, args.budget, seed, ablation, method)
                        if key in done:
                            continue
                        print(f"== {dataset} | frac={frac} | budget={args.budget} | {ablation} | {method} | seed={seed}")
                        data.x = x_orig
                        try:
                            rep = run_one(args, bm, data, scaler, splits, adj, m_dir, dataset, frac, seed,
                                          ablation, method)
                        except ValueError as e:   # e.g. PCA transform larger than the budget
                            print(f"   infeasible: {e}")
                            rep = {"dataset": dataset, "frac": frac, "budget": args.budget, "seed": seed,
                                   "ablation": ablation, "method": method, "error": str(e)}
                        rep = {k: v for k, v in rep.items() if k != "time_s"}
                        with log.open("a") as f:
                            f.write(json.dumps(rep, default=float) + "\n")
                        with open(out_dir / f"{dataset}_{frac}_{args.budget}_{ablation}_{method}_s{seed}.json", "w") as f:
                            json.dump(rep, f, indent=1, default=float)


# switches that also change what a baseline does; tree switches only matter for "+trees" baselines
_BASELINE_FIELDS = {"reduce", "pca_fit", "graph", "pool"}
_TREE_FIELDS = {"h_tree", "k_ppr", "tree_s_aware", "eps", "alpha"}


def applies(ablation: str, method: str) -> bool:
    r"""False when the ablation cannot change this method's output (the row would be a duplicate)."""
    if method == "ours" or ablation == "full":
        return True
    keys = set(ABLATIONS[ablation][0])
    return bool(keys & _BASELINE_FIELDS) or (method.endswith("+trees") and bool(keys & _TREE_FIELDS))


if __name__ == "__main__":
    main()
