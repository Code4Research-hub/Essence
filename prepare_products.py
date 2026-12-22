r"""One-time converter: ogbn-products -> GraphSAINT file layout, so it loads through
fast_saint_loader and is evaluated with BONSAI's inductive GCN (like flickr/reddit/mag240m).

Output in <out_root>/ogbn-products/:
    adj_full.npz     scipy CSR (N x N), bool, symmetric, no self-loops, duplicates merged
    feats.npy        (N, 100) float32, raw OGB features (BONSAI's StandardScaler is applied at load)
    class_map.json   {"<node id>": label}, label in 0..46
    role.json        {"tr": [...], "va": [...], "te": [...]}  = OGB's official sales-rank split

NOTE: run_distill.py does NOT use role.json; like every other dataset it evaluates on BONSAI's
random split (main.py: 20% test, then 70% of the rest train, 30% val; seeds 42 / 0). role.json is
written for completeness and for anyone who wants OGB's split.

Two sources:
    python prepare_products.py --root datasets                   # via the `ogb` package (downloads ~1.4 GB)
    python prepare_products.py --root datasets --raw_dir <dir>   # from an already downloaded
                                                                 # ogbn_products/ folder (needs pandas only)
Peak RAM: a few GB for the conversion itself (measured 0.3 GB over input for 24M edges on 2.4M
nodes, ~3 s), plus whatever ogb needs to hold the dataset (~3 GB).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp

NAME = "ogbn-products"


# ------------------------------------------------------------------ core conversion
def build_adj(edge_index, n: int, chunk: int = 20_000_000) -> sp.csr_matrix:
    r"""Symmetric, unweighted, self-loop-free CSR from a (2, E) edge list (any direction,
    duplicates allowed). int32 indices to keep 124M edges at ~1 GB per array."""
    e = np.asarray(edge_index)
    if e.ndim != 2 or e.shape[0] != 2:
        raise ValueError(f"edge_index must be (2, E), got {e.shape}")
    idx_dtype = np.int32 if n < 2**31 - 1 else np.int64
    parts = []
    for s in range(0, e.shape[1], chunk):            # chunked so a memmap never fully materialises
        r = np.asarray(e[0, s:s + chunk], dtype=idx_dtype)
        c = np.asarray(e[1, s:s + chunk], dtype=idx_dtype)
        keep = r != c                                # drop self-loops
        r, c = r[keep], c[keep]
        a = sp.csr_matrix((np.ones(len(r), np.bool_), (r, c)), shape=(n, n))
        parts.append(a + a.T)
    adj = parts[0] if len(parts) == 1 else sum(parts[1:], parts[0])
    adj = adj.tocsr()
    adj.sum_duplicates()
    adj.eliminate_zeros()
    adj.data = np.ones(adj.nnz, np.bool_)
    adj.sort_indices()
    return adj


def write_saint(out_dir: Path, adj: sp.csr_matrix, feats: np.ndarray, labels: np.ndarray,
                split: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    n = adj.shape[0]
    labels = np.asarray(labels).reshape(-1)
    if labels.shape[0] != n or feats.shape[0] != n:
        raise ValueError(f"size mismatch: adj {n}, feats {feats.shape[0]}, labels {labels.shape[0]}")
    if np.issubdtype(labels.dtype, np.floating) and np.isnan(labels).any():
        raise ValueError("ogbn-products has a label for every node; found NaN labels")
    labels = labels.astype(np.int64)

    sp.save_npz(out_dir / "adj_full.npz", adj, compressed=False)
    np.save(out_dir / "feats.npy", np.ascontiguousarray(feats, dtype=np.float32))
    with open(out_dir / "class_map.json", "w") as f:
        json.dump({str(i): int(y) for i, y in enumerate(labels.tolist())}, f)
    roles = {"tr": _ids(split["train"]), "va": _ids(split["valid"]), "te": _ids(split["test"])}
    with open(out_dir / "role.json", "w") as f:
        json.dump(roles, f)


def _ids(a) -> list:
    a = a.numpy() if hasattr(a, "numpy") else np.asarray(a)
    return np.sort(a.reshape(-1).astype(np.int64)).tolist()


def _np(a):
    return a.numpy() if hasattr(a, "numpy") else np.asarray(a)


def products_to_saint(ds, out_root, **kw) -> Path:
    r"""ds: ogb.nodeproppred.NodePropPredDataset (numpy) or PygNodePropPredDataset (torch).
    Only ds[0] and ds.get_idx_split() are used."""
    item = ds[0]
    if isinstance(item, tuple):                      # NodePropPredDataset: (graph dict, labels)
        g, labels = item
        ei, x, n = g["edge_index"], g["node_feat"], int(g["num_nodes"])
    else:                                            # PyG Data
        g = item
        ei, x, labels, n = _np(g.edge_index), _np(g.x), _np(g.y), int(g.num_nodes)
    adj = build_adj(ei, n, **kw)
    out = Path(out_root) / NAME
    write_saint(out, adj, _np(x), _np(labels), ds.get_idx_split())
    return out


def raw_to_saint(raw_dir, out_root, **kw) -> Path:
    r"""raw_dir = the ogbn_products/ folder OGB downloads (raw/*.csv.gz, split/sales_ranking/)."""
    import pandas as pd
    raw_dir = Path(raw_dir)
    rd = lambda p, dt: pd.read_csv(p, header=None, dtype=dt, compression="infer").to_numpy()
    feats = rd(raw_dir / "raw" / "node-feat.csv.gz", np.float32)
    labels = rd(raw_dir / "raw" / "node-label.csv.gz", np.int64).reshape(-1)
    edges = rd(raw_dir / "raw" / "edge.csv.gz", np.int64).T          # (2, E), one direction
    sd = raw_dir / "split" / "sales_ranking"
    split = {k: rd(sd / f"{k}.csv.gz", np.int64).reshape(-1) for k in ("train", "valid", "test")}
    n = feats.shape[0]
    out = Path(out_root) / NAME
    write_saint(out, build_adj(edges, n, **kw), feats, labels, split)
    return out


# ------------------------------------------------------------------ sanity check
def verify(out_dir) -> dict:
    out_dir = Path(out_dir)
    adj = sp.load_npz(out_dir / "adj_full.npz").tocsr()
    feats = np.load(out_dir / "feats.npy", mmap_mode="r")
    with open(out_dir / "class_map.json") as f:
        cm = json.load(f)
    with open(out_dir / "role.json") as f:
        roles = json.load(f)
    n = adj.shape[0]
    y = np.fromiter(cm.values(), np.int64, len(cm))
    ncls = len(np.unique(y))
    tr, va, te = (np.asarray(roles[k]) for k in ("tr", "va", "te"))
    allr = np.concatenate([tr, va, te])
    info = {
        "nodes": n, "undirected_edges": adj.nnz // 2, "feat_dim": feats.shape[1],
        "classes": ncls, "train": len(tr), "val": len(va), "test": len(te),
        "symmetric": (adj != adj.T).nnz == 0, "self_loops": int(adj.diagonal().sum()),
        "labels_contiguous": ncls == int(y.max()) + 1,   # BONSAI sizes the output layer by len(unique(y))
        "roles_partition": len(allr) == n and len(np.unique(allr)) == n,
    }
    bad = [k for k in ("symmetric", "labels_contiguous", "roles_partition") if not info[k]] \
        + (["self_loops"] if info["self_loops"] else []) \
        + (["class_map size"] if len(cm) != n or feats.shape[0] != n else [])
    if bad:
        raise AssertionError(f"verification failed: {bad} | {info}")
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="datasets", help="same --root you pass to run_distill.py")
    ap.add_argument("--ogb_root", default=None, help="where ogb downloads to (default <root>/OGB)")
    ap.add_argument("--raw_dir", default=None, help="convert from an existing ogbn_products/ folder")
    args = ap.parse_args()
    if args.raw_dir:
        out = raw_to_saint(args.raw_dir, args.root)
    else:
        from ogb.nodeproppred import NodePropPredDataset          # numpy version, no torch needed
        ds = NodePropPredDataset(name=NAME, root=args.ogb_root or str(Path(args.root) / "OGB"))
        out = products_to_saint(ds, args.root)
    print(json.dumps(verify(out), indent=1))
    print(f"wrote {out}. Expected: 2,449,029 nodes, 61,859,140 undirected edges, 100 feats, 47 classes, "
          f"OGB split 196,615 / 39,323 / 2,213,091.")


if __name__ == "__main__":
    main()
