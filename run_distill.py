r"""Run the label-free WL->BIRCH->PPR-tree distillation (or a coreset baseline) and
evaluate it with BONSAI's own code path (same loader, splits, GCN models, trainer).

Put this file and our modules next to BONSAI's main.py (or pass --bonsai_dir) and run e.g.

    python run_distill.py --dataset cora --target_size_frac 0.004
    python run_distill.py --dataset ogbn-arxiv --target_size_frac 0.01 --method degree
    python run_distill.py --dataset cora --target_size_frac 0.004 --no_train     # distill only
    python run_distill.py --dataset ogbn-arxiv --target_size_frac 0.01 --reduce pca --pca_dim 64
    python run_distill.py --dataset reddit --target_size_frac 0.005 --reduce rp      # JL baseline
    python prepare_products.py --root datasets          # once, then:
    python run_distill.py --dataset ogbn-products --target_size_frac 0.005

Budget (--budget, default consistent): "consistent" = frac * C(V) (nnz-based features, undirected
edges, the same accounting the ledger uses); "bonsai" = frac * size_full / 2 (BONSAI's dense
formula from main.py, use it for like-for-like tables against BONSAI). Ours and the baselines
always get the same Gamma. Both realised ratios are reported either way.

Step 0 (--reduce, default auto): label-free linear reduction Z = (X - mu) P fitted once on all
nodes (--pca_fit train: training pool only) and applied to EVERY node before WL aggregation.
The condensed graph ships rows of Z (2*d' ints each) plus the transform (P and c = P^T mu,
2*d*d' + 2*d' ints for PCA, 2 ints for the rp seed), all charged inside the same budget,
which is still computed on the ORIGINAL graph. At evaluation the full graph gets the very
same Z (no column slicing, no second scaling). "auto" turns PCA on only where a reduced
node is cheaper than the mean raw node (dense datasets), and leaves sparse ones raw.
This replaces run_distill_with_feat_select.py / feature_select.py.

NOTE (faithfulness): BONSAI's main.py builds ONE model and reuses it for all 5 runs, so
later runs continue from earlier weights. We replicate that by default; use --fresh_model
for independent runs (do this for every method when you report numbers).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse import coo_array
from sklearn.model_selection import train_test_split

import pipeline as pl
from assemble import assemble, to_pyg
from budget import Ledger, audit_ints, full_graph_ints, size, target_ints, node_costs, FULL_DTYPE
from ranking import clean_adj
from fast_saint_loader import _norm_adj
import baselines as bl


def get_splits(nnodes: int) -> dict:
    r"""Exactly main.py's split."""
    train, test = train_test_split(range(nnodes), test_size=0.2, random_state=42)
    train = np.array(train)
    rng = np.random.RandomState(seed=0)
    idx_train = rng.choice(train, size=int(0.7 * len(train)), replace=False)
    idx_val = list(set(range(nnodes)) - set(idx_train).union(set(test)))
    return {"train": idx_train, "val": idx_val, "test": test}


def evaluate(merged_data, data, splits, scaler, dataset, nepochs, nruns, tag, fresh_model,
             x_full=None):
    r"""Port of the evaluation tail of BONSAI's main().

    x_full: (n, d') reduced features of the FULL graph (the same array whose rows were stored
    in the condensed graph), or None for raw features. When given, neither graph is scaled
    again (the scaler, if any, was applied before the reduction).
    """
    import torch
    from tensorboardX import SummaryWriter
    from main import train_model, SAINT_DATASETS      # BONSAI's main.py
    from model import GCN, GCN_inductive

    model_type = "GCN" if dataset not in SAINT_DATASETS else "GCN_inductive"
    hidim = 128 if dataset not in SAINT_DATASETS else 1024
    nclasses = len(set(data.y.reshape(-1).tolist()))
    nfeats = merged_data.x.shape[1]
    ctor = {"GCN": GCN, "GCN_inductive": GCN_inductive}[model_type]

    if dataset in SAINT_DATASETS:
        from torch_sparse import SparseTensor
        if x_full is None:
            merged_data.x = torch.tensor(scaler(merged_data.x.cpu().numpy()))
        d_ = np.ones(merged_data.edge_index.shape[1])
        r = merged_data.edge_index[0].cpu().numpy()
        c = merged_data.edge_index[1].cpu().numpy()
        n = merged_data.x.shape[0]
        # D^-1/2 (A+I) D^-1/2 in CSR (same result as BONSAI's LIL path, see test_speedup.py)
        a = _norm_adj(sp.csr_matrix((d_, (r, c)), shape=(n, n)))
        idx = torch.cat((torch.LongTensor(a.row).unsqueeze(1), torch.LongTensor(a.col).unsqueeze(1)), 1)
        sp_t = torch.sparse_coo_tensor(idx.t(), torch.FloatTensor(a.data), torch.Size(a.shape))
        merged_data.adj = SparseTensor(row=sp_t._indices()[0], col=sp_t._indices()[1],
                                       value=sp_t._values(), sparse_sizes=sp_t.size())
    if x_full is None:
        data.x = data.x_normed if hasattr(data, "x_normed") else data.x
    else:
        assert x_full.shape[1] == nfeats, (x_full.shape, nfeats)
        data.x = torch.as_tensor(x_full, dtype=merged_data.x.dtype)   # same Z as the stored rows

    model = ctor(nfeats, nclasses, hidim=hidim)
    acc, var = 0.0, 0.0
    for run_num in range(1, nruns + 1):
        if fresh_model and run_num > 1:
            model = ctor(nfeats, nclasses, hidim=hidim)
        writer = SummaryWriter(f"logs/ours_{dataset}_{model_type}_{tag}_{run_num}")
        t = time.perf_counter()
        run_acc = train_model(model_type=model_type, model=model, nepochs=nepochs, data=data,
                              data_syn=merged_data, splits=splits, writer=writer)
        writer.add_scalar("experiment/time", time.perf_counter() - t)
        delta = run_acc - acc
        acc += (run_acc / run_num) - (acc / run_num)
        var += delta * (run_acc - acc)
    return acc, float(np.sqrt(var / nruns))


def load_saved(path):
    r"""Load a file written by run_distill (needs weights_only=False: it holds a PyG Data + numpy)."""
    import torch
    return torch.load(path, weights_only=False)


# Datasets BONSAI's main.py cannot load itself: converted once to the GraphSAINT layout
# (prepare_datasets.mag_to_saint / prepare_products.py) and routed through the SAINT path,
# i.e. fast loader + StandardScaler + GCN_inductive, exactly like flickr / ogbn-arxiv / reddit.
EXTRA_SAINT = ("mag240m", "ogbn-products")
FAST_LOADER_AUTO = ("reddit", "mag240m", "ogbn-products")


def route_saint(bm, dataset: str, fast_loader: bool = False) -> None:
    r"""Register EXTRA_SAINT in BONSAI's SAINT_DATASETS (in place, so evaluate()'s
    `from main import SAINT_DATASETS` sees it too) and swap in the CSR loader where needed."""
    for name in EXTRA_SAINT:
        if name not in bm.SAINT_DATASETS:
            bm.SAINT_DATASETS.append(name)
    if fast_loader or dataset in FAST_LOADER_AUTO:
        import load_saint_dataset as _bl                # BONSAI's module; main.load_dataset imports lazily
        from fast_saint_loader import load_saint_dataset as _fast
        _bl.load_saint_dataset = _fast


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cora", choices=list(FULL_DTYPE))
    ap.add_argument("--target_size_frac", required=True, type=float)
    ap.add_argument("--method", default="ours", choices=["ours", "random", "degree", "kcore", "pagerank"])
    ap.add_argument("--nepochs", default=100, type=int)
    ap.add_argument("--nruns", default=5, type=int)
    ap.add_argument("--fresh_model", action="store_true")
    ap.add_argument("--no_train", action="store_true")
    ap.add_argument("--fast_loader", action="store_true",
                    help="CSR-based replacement for BONSAI's load_saint_dataset (auto-on for reddit, mag240m, ogbn-products)")
    ap.add_argument("--save", action="store_true", help="(deprecated no-op: saving is on by default)")
    ap.add_argument("--no_save", action="store_true", help="do not write the distilled graph to disk")
    ap.add_argument("--save_dir", default="saved_ours")
    ap.add_argument("--bonsai_dir", default=".")
    ap.add_argument("--root", default="datasets")
    ap.add_argument("--out", default="results")
    ap.add_argument("--tag", default="", help="suffix for result/log file names (e.g. an ablation name)")
    # Config
    for name, typ, default in [("h", int, 1), ("norm", str, "bonsai"), ("proj_dim", int, None),
                               ("max_clusters", int, None), ("branching", int, 50), ("stats", str, "exact"),
                               ("mass", str, "soft"), ("gamma", float, 1.0), ("lam", float, 1.0),
                               ("order", str, "kcore"), ("h_tree", int, 3), ("k_ppr", int, 2),
                               ("eps", float, 1e-4), ("alpha", float, 0.15), ("pool", str, "train"),
                               ("connect_reserve", float, 0.02), ("seed", int, 0),
                               ("budget", str, "consistent"),
                               ("reduce", str, "auto"), ("pca_dim", int, None), ("pca_energy", float, 0.95),
                               ("pca_max_dim", int, 256), ("pca_fit", str, "all")]:
        ap.add_argument(f"--{name}", type=typ, default=default)
    ap.add_argument("--connect", action="store_true")
    args = ap.parse_args()
    if args.budget not in ("consistent", "bonsai"):
        ap.error("--budget must be 'consistent' or 'bonsai'")
    sys.path.insert(0, args.bonsai_dir)

    import main as _bm                                  # BONSAI's main.py (needs its deps)
    route_saint(_bm, args.dataset, args.fast_loader)
    ds = _bm.load_dataset(args.dataset, root=args.root)
    data, scaler = ds["data"], ds["scaler"]
    n = data.x.shape[0]
    m_dir = data.edge_index.shape[1]
    row, col = data.edge_index.numpy()
    adj = coo_array((np.ones(len(row)), (row, col)), shape=(n, n)).tocsr()
    splits = get_splits(n)

    cfg = pl.Config(**{k: getattr(args, k) for k in pl.Config.__dataclass_fields__ if hasattr(args, k)})
    cfg.connect = args.connect
    print(f"== {args.method} | {args.dataset} | frac={args.target_size_frac}")

    prescale = scaler if args.dataset in _bm.SAINT_DATASETS else None   # BONSAI's StandardScaler
    if args.method == "ours":
        out = pl.distill(data.x, adj, splits["train"], args.dataset, args.target_size_frac, m_dir,
                         y=data.y, cfg=cfg, prescale=prescale)
        asm, report = out["asm"], out["report"]
        reducer = out["reducer"]
        x_full = out["x_used"] if reducer is not None else None
    else:
        t = time.perf_counter()
        A = clean_adj(adj)
        costs_orig = node_costs(data.x, args.dataset)
        target = target_ints(args.target_size_frac, args.dataset, n, m_dir, data.x.shape[1],
                             costs=costs_orig, consistent=(args.budget == "consistent"))  # same Gamma as ours
        whole = full_graph_ints(costs_orig, m_dir)
        pool = np.asarray(splits["train"])
        x_used, reducer, red_note = pl.reduce_step(data.x, cfg, costs_orig, pool, prescale)
        costs = np.full(n, reducer.node_cost(), np.int64) if reducer is not None else costs_orig
        overhead = reducer.storage_ints() if reducer is not None else 0
        if overhead >= target:
            raise ValueError(f"Transform charge ({overhead}) >= budget ({target}).")
        x_full = x_used if reducer is not None else None
        sc = bl.scores(args.method, A, n, seed=args.seed)
        nodes = bl.select_by_score(sc, pool, Ledger(A, costs), target - overhead)
        mask = np.zeros(n, bool)
        mask[splits["train"]] = True
        asm = assemble(nodes, A, x_used, data.y, mask, costs, connect=args.connect, max_connectors=None)
        total = asm["ints"] + overhead
        report = {"dataset": args.dataset, "frac": args.target_size_frac, "budget": args.budget,
                  "target_ints": int(target), "whole_graph_ints": int(whole),
                  "target_ge_whole": bool(target >= whole),
                  "realized_ratio_consistent": total / whole,
                  "n_selected": int(len(nodes)), "n_target_nodes": int(asm["target"].sum()),
                  "n_edges": asm["n_edges"], "n_components": asm["n_components"], "ints": int(total),
                  "graph_ints": int(asm["ints"]), "transform_ints": int(overhead),
                  "reduction": reducer.info() if reducer is not None else None, "reduction_note": red_note,
                  "budget_used": total / target,
                  "realized_ratio_vs_full": 2 * total / size(n, m_dir, data.x.shape[1], FULL_DTYPE[args.dataset]),
                  "time_total_s": time.perf_counter() - t}
    report["method"] = args.method
    print(json.dumps({k: v for k, v in report.items() if k not in ("config",)}, indent=1, default=float))

    merged = to_pyg(asm)
    tag = (f"{args.method}_{args.target_size_frac}"
           + (f"_{reducer.method}{reducer.d_out}" if reducer is not None else "")
           + ("_bb" if args.budget == "bonsai" else "")
           + (f"_{args.tag}" if args.tag else ""))
    if not args.no_save:
        import torch
        d_full = data.x.shape[1]
        saved = {
            "data": merged,                                   # PyG Data: x, edge_index, y, target, orig_id
            "features_used": np.arange(d_full),               # all ORIGINAL columns enter (through P if reduced)
            "reduction": None if reducer is None else {       # Z = X_s @ P - c,  X_s = scaler(X) on SAINT datasets
                **reducer.info(), "P": reducer.P, "c": reducer.c, "seed": reducer.seed,
                "prescaled": prescale is not None},
            "orig_id": asm["nodes"],                          # selected node ids in the ORIGINAL graph
            "report": {k: v for k, v in report.items() if k != "config"},
            "config": report.get("config", {}) if args.method == "ours" else {"method": args.method},
            "splits": {k: np.asarray(v) for k, v in splits.items()},
        }
        if args.method == "ours":
            sel, mdl = out["selection"], out["model"]
            saved.update({
                "roots": sel.roots, "tree_edges": sel.tree_edges,          # original ids
                "spent": sel.spent, "quota": sel.quota, "n_roots": sel.n_roots,
                "exhausted": sel.exhausted, "soft_mass": out["w"],
                "pool": out["pool"], "cluster_of_pool": mdl.labels,        # aligned with `pool`
                "cluster_sizes": mdl.N, "cf_threshold": mdl.threshold,
            })
        save_dir = Path(args.save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        save_path = save_dir / f"{args.dataset}-{tag}.pt"
        torch.save(saved, save_path)
        print(f"saved distilled graph -> {save_path}")
    if not args.no_train:
        acc, std = evaluate(merged, data, splits, scaler, args.dataset, args.nepochs, args.nruns, tag,
                            args.fresh_model, x_full=x_full)
        report.update(acc=acc, std=std)
        print(rf"accuracy: {acc * 100:.2f} \pm {std * 100:.2f}")
    Path(args.out).mkdir(exist_ok=True)
    with open(Path(args.out) / f"{args.dataset}_{tag}.json", "w") as f:
        json.dump(report, f, indent=1, default=float)


if __name__ == "__main__":
    main()
