# products_v1: ogbn-products support

Base: `speedup_v1/run_distill.py` (everything else unchanged: use `speedup_v1` + `pca_reduction_v2` modules as before).

| File | What |
|---|---|
| `prepare_products.py` | **New.** One-time converter ogbn-products -> GraphSAINT layout (`adj_full.npz`, `feats.npy`, `class_map.json`, `role.json`) + `verify()`. |
| `run_distill.py` | `ogbn-products` added to BONSAI's `SAINT_DATASETS` (with mag240m) and the fast CSR loader turns on automatically for it. Logic moved into `route_saint()` so it is testable. BONSAI's `main.py` is not edited. |
| `test_products.py` | Tests on mock OGB objects (no torch, no ogb needed). |
| `changes.diff` | `run_distill.py` vs `speedup_v1`. |

## Run

```bash
# once (needs `pip install ogb`; downloads ~1.4 GB into datasets/OGB)
python prepare_products.py --root datasets
# or, if you already have the OGB folder:  --raw_dir datasets/OGB/ogbn_products   (pandas only)

python run_distill.py --dataset ogbn-products --target_size_frac 0.005 --fresh_model
python run_distill.py --dataset ogbn-products --target_size_frac 0.005 --method degree --fresh_model
python test_products.py          # optional, ~4 s
```

The converter prints a check. Expected: 2,449,029 nodes, 61,859,140 undirected edges, 100 features, 47 classes. It stops with an error if the graph is not symmetric, has self-loops, the labels are not 0..C-1 (BONSAI sizes the output layer by `len(unique(y))`), or the roles don't partition the nodes.

## What the converter does

* Edges: symmetrised, duplicates merged, self-loops dropped, unweighted (bool CSR). Built in 20M-edge chunks with int32 indices.
* Features: raw OGB features as float32. BONSAI's `StandardScaler` is applied at load time, as for flickr/arxiv/reddit.
* Labels: every node is labelled in products, so there is no subsetting (unlike mag240m).
* `role.json` = OGB's official sales-rank split (196,615 / 39,323 / 2,213,091).

## Tests (all pass)

* Adjacency equals a brute-force reference (duplicates, 50 self-loops, an isolated node). Features and labels are identical, and `role.json` equals the OGB split. `fast_saint_loader.load_arrays` reads the files back unchanged.
* The numpy OGB object, a PyG-style object, a raw `csv.gz` folder and a chunked build all give **byte-identical** files.
* `verify()` rejects an asymmetric adjacency.
* Routing: products and mag240m are added to the same `SAINT_DATASETS` list that `evaluate()` imports, with no duplicates. The fast loader is swapped in for products, and the BONSAI loader is left alone for cora.
* Budget: products is dense float, so every node costs 2·100 = 200 ints.
* Smoke run of `pipeline.distill` on a converted 20k-node mock: 99.99% of the budget used (consistent), 99.6% (bonsai).

Not run here: the real download and the torch/GCN evaluation (this container has no torch and no access to the OGB host).

## Things to know before running

1. **Split.** `run_distill.py` evaluates on BONSAI's random split, the same as every other dataset in the paper: 20% test, then 70/30 train/val of the rest (56/24/20 overall; seeds 42 and 0). It does **not** use OGB's sales-rank split in `role.json`. So the products numbers are not comparable to the OGB leaderboard. Say this in the paper.
2. **Evaluation cost.** The inductive GCN (hidden 1024) runs a full-graph forward pass on CPU for validation every epoch (BONSAI hard-codes `device = cpu`). On 2.4M nodes, each 2.4M×1024 float32 activation is about 10 GB, so expect roughly 20–30 GB peak RAM and 500 full forwards per method (100 epochs × 5 runs). This is an estimate, not a measurement.
3. `assemble.py` still prints a debug line (`False 14`) on every run.
