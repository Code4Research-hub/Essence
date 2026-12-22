r"""Fast drop-in for BONSAI's load_saint_dataset.load_saint_dataset.

Same files, same returned torch_geometric Data (x, edge_index, y, masks, num_nodes,
num_classes, normalised `adj` SparseTensor), but all sparse algebra stays in CSR instead of
LIL, which is what makes the original take many minutes / >10 GB on reddit-sized graphs.
`_norm_adj` is checked against the original LIL code path in tests/test_loader.py.
"""
from __future__ import annotations

import json

import numpy as np
import scipy.sparse as sp


def _norm_adj(adj: sp.spmatrix) -> sp.coo_matrix:
    r"""D^-1/2 (A + I) D^-1/2 exactly as in BONSAI (self-loops ADDED, so an existing
    diagonal entry becomes 2), returned as float32 COO in row-major order."""
    n = adj.shape[0]
    a = adj.tocsr().astype(np.float64) + sp.eye(n, format="csr")
    rowsum = np.asarray(a.sum(1)).ravel()
    with np.errstate(divide="ignore"):
        r_inv = np.power(rowsum, -0.5)
    r_inv[np.isinf(r_inv)] = 0.0
    d = sp.diags(r_inv)
    return (d @ a @ d).tocoo().astype(np.float32)


def load_arrays(name: str, root: str):
    with open(f"{root}/{name}/role.json") as f:
        roles = json.load(f)
    adj = sp.load_npz(f"{root}/{name}/adj_full.npz").tocsr()
    if name == "ogbn-arxiv":                       # OGB ships it directed
        adj = adj + adj.T
        adj.data[adj.data > 1] = 1
    feats = np.load(f"{root}/{name}/feats.npy").astype(np.float32)
    with open(f"{root}/{name}/class_map.json") as f:
        class_map = json.load(f)
    n = feats.shape[0]
    ys = np.zeros(n, dtype=np.int64)
    keys = np.fromiter((int(k) for k in class_map), dtype=np.int64, count=len(class_map))
    ys[keys] = np.fromiter(class_map.values(), dtype=np.int64, count=len(class_map))
    masks = []
    for k in ("tr", "va", "te"):
        m = np.zeros(n, dtype=bool)
        m[np.asarray(roles[k], dtype=np.int64)] = True
        masks.append(m)
    return adj, feats, ys, masks


def load_saint_dataset(name: str, *, root: str = "datasets"):
    import torch
    from torch_geometric.data import Data
    from torch_sparse import SparseTensor

    adj, feats, ys, (tr, va, te) = load_arrays(name, root)
    n = feats.shape[0]
    coo = adj.tocoo()
    edge_index = np.stack((coo.row, coo.col), axis=0)
    nadj = _norm_adj(adj)
    sadj = SparseTensor(
        row=torch.from_numpy(nadj.row.astype(np.int64)),
        col=torch.from_numpy(nadj.col.astype(np.int64)),
        value=torch.from_numpy(nadj.data),
        sparse_sizes=(n, n),
    )
    return Data(
        x=torch.from_numpy(feats),
        edge_index=torch.from_numpy(edge_index.astype(np.int64)),
        y=torch.from_numpy(ys),
        train_mask=torch.from_numpy(tr),
        val_mask=torch.from_numpy(va),
        test_mask=torch.from_numpy(te),
        num_nodes=torch.tensor(n),
        num_classes=torch.tensor(len(np.unique(ys))),
        adj=sadj,
    )
