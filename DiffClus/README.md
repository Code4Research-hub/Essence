# DiffClus: Diffusion-Consensus Guided Deep Graph Clustering

Two-phase graph clustering framework:

1. **Phase 1** — BYOL-style momentum pretraining learns an augmentation-invariant
   representation, with no cluster information involved.
2. **Phase 2** — dual-gated contrastive refinement selects positive pairs from a
   diffusion-expanded candidate pool, accepting a pair only when two independent,
   teacher-derived signals (embedding similarity and cluster co-assignment) agree.

See `methodology.md` (if included in your copy of this repo) for the full
theoretical grounding of every component.

## Installation

```bash
git clone <this-repo-url>
cd DiffClus
pip install -r requirements.txt
```

Tested with Python 3.10+, PyTorch 2.x, and PyTorch Geometric 2.x. GPU strongly
recommended for anything beyond Cora/CiteSeer.

## Quick start

```bash
python scripts/run.py --dataset cora --seeds 0 1 2
```

For large graphs (Physics, or anything beyond a few tens of thousands of nodes),
use the approximate candidate pool instead of the exact O(n²) construction:

```bash
python scripts/run.py --dataset physics --pool approx --seeds 0 1 2
```

## Repository structure

```
DiffClus/
├── diffclus/                  # Core package
│   ├── data.py             # Dataset loading (7 benchmark + 5 GraphSAINT-layout datasets)
│   ├── pool.py             # Diffusion candidate pool (exact + approximate)
│   ├── model.py            # Encoder, BYOL Phase 1, dual-gated Phase 2
│   ├── train.py            # Full training pipeline
│   ├── evaluate.py         # ACC (Hungarian-matched) / NMI / ARI / F1
│   └── utils.py            # Seeding, augmentation
├── configs/
│   └── hpo_best_params.py  # Per-dataset tuned hyperparameters
├── scripts/
│   └── run.py              # CLI entry point
├── experiments/            # Ablations and baseline-comparison scripts
│   └── README.md           # (see below)
└── requirements.txt
```

## Datasets

Cora, CiteSeer, Pubmed (citation networks), Photo, Computers (Amazon co-purchase
graphs), CS, Physics (coauthorship networks) — auto-downloaded via PyTorch
Geometric on first use.

Flickr, ogbn-arxiv, Reddit, ogbn-products and MAG240M (labelled-paper subgraph) are also
supported. They are not downloaded: put `adj_full.npz`, `feats.npy` and `class_map.json`
(GraphSAINT layout) in `<root>/<name>/` and pass `--root <root>`. Their features are
standardized per column instead of row-normalized. Their hyperparameters are **untuned
placeholders** (per-parameter median of the seven tuned datasets, see `configs/hpo_best_params.py`).

## Reproducing paper results

The `experiments/` directory holds the ablation and baseline-comparison scripts
used to produce the paper's tables and figures (sampling-rule ablation,
finetuning ablation, diffusion-pool purity experiment, baseline trustworthiness
comparison). See `experiments/README.md` for details — these reuse the same
`diffclus/` core modules, so no separate installation is needed.

## Citation

```bibtex
@inproceedings{diffclus2026,
  title={DiffClus: Diffusion-Consensus Guided Deep Graph Clustering},
  author={TODO},
  booktitle={TODO},
  year={2026}
}
```
