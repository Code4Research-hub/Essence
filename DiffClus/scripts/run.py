"""CLI entry point: train and evaluate DiffClus on a single dataset.

Usage:
    python scripts/run.py --dataset cora --seeds 0 1 2
    python scripts/run.py --dataset physics --pool approx --seeds 0 1 2 3 4

Requires the repo root on PYTHONPATH (run from the repo root, or
`pip install -e .` -- see README).
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from diffclus.data import load_dataset
from diffclus.pool import build_exact_pool, build_approx_pool
from diffclus.train import train_diffclus
from diffclus.evaluate import evaluate_clustering
from configs.hpo_best_params import HPO_BEST_PARAMS, UNTUNED_PARAMS, get_params


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate DiffClus.")
    parser.add_argument("--dataset", required=True,
                         choices=list(HPO_BEST_PARAMS) + list(UNTUNED_PARAMS),
                         help="Which benchmark dataset to run on.")
    parser.add_argument("--root", default="./data",
                         help="Dataset folder (GraphSAINT-layout datasets are read from <root>/<name>/).")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2],
                         help="Random seeds to average results over.")
    parser.add_argument("--epochs_p1", type=int, default=1000, help="Phase 1 epoch budget.")
    parser.add_argument("--epochs_p2", type=int, default=500, help="Phase 2 epoch budget.")
    parser.add_argument("--n_layers", type=int, default=2, help="Number of GCN layers.")
    parser.add_argument("--pool", choices=["exact", "approx"], default="exact",
                         help="Candidate pool construction: 'exact' (O(n^2), small/medium "
                              "graphs) or 'approx' (truncated-PPR, large graphs).")
    parser.add_argument("--push_top_m", type=int, default=32,
                         help="[approx pool only] max structural candidates per node.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"Using device: {device}")

    data = load_dataset(args.dataset, device, root=args.root)
    hp, tuned = get_params(args.dataset)
    if not tuned:
        print(f"NOTE: '{args.dataset}' uses UNTUNED placeholder hyperparameters.")
    n = data.x.size(0)

    print(f"Building {args.pool} candidate pool for '{args.dataset}' "
          f"({n} nodes, {data.num_classes} clusters)...")
    if args.pool == "exact":
        candidate_ei = build_exact_pool(
            data.x, data.edge_index, n, device,
            alpha=hp["ppr_alpha"], k_hops=hp["ppr_hops"], knn_k=hp["knn_k"])
    else:
        candidate_ei = build_approx_pool(
            data.x, data.edge_index, n, device,
            alpha=hp["ppr_alpha"], k_hops=hp["ppr_hops"],
            push_top_m=args.push_top_m, knn_k=hp["knn_k"])

    results = []
    for seed in args.seeds:
        print(f"\n=== seed {seed} ===")
        emb = train_diffclus(
            data, candidate_ei, seed,
            hidden_dim=hp["hidden_dim"], n_layers=args.n_layers,
            lr_p1=hp["lr_p1"], lr_p2=hp["lr_p2"], momentum=hp["momentum"], temp=hp["temp"],
            coassign_floor_mult=hp["coassign_floor_mult"], neighbor_weight=hp["neighbor_weight"],
            epochs_p1=args.epochs_p1, epochs_p2=args.epochs_p2,
            drop_edge_p_1=hp["drop_edge_p_1"], drop_feat_p_1=hp["drop_feat_p_1"],
            drop_edge_p_2=hp["drop_edge_p_2"], drop_feat_p_2=hp["drop_feat_p_2"],
            device=device, verbose=True,
        )
        metrics, _ = evaluate_clustering(emb, data.y, data.num_classes, seed)
        print(f"seed={seed}: ACC={metrics['acc']:.4f} NMI={metrics['nmi']:.4f} "
              f"ARI={metrics['ari']:.4f} F1={metrics['f1']:.4f}")
        results.append(metrics)

    print(f"\n=== {args.dataset} summary over {len(args.seeds)} seeds ===")
    for key in ["acc", "nmi", "ari", "f1"]:
        vals = np.array([r[key] for r in results])
        print(f"  {key.upper():4s}: {vals.mean():.4f} ± {vals.std():.4f}")


if __name__ == "__main__":
    main()
