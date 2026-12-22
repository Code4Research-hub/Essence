r"""Alg. 8: condensed graph assembly.

V' = selected nodes (original features, nothing synthesised).
E' = induced edges A[V', V'] (superset of all tree edges, already charged by the
ledger).  Optional connector edges (off by default) join each leftover fragment
to the largest component through the nearest node in WL-feature space; they are
synthetic edges between real nodes and cost 2 ints each; at most `max_connectors` are added (largest fragments first) so the
byte budget is never exceeded.

Returns plain numpy so it can be tested without torch; `to_pyg` builds the
torch_geometric Data with the attributes BONSAI's trainer expects
(x, edge_index, y, target).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components


def _np(a):
    return a.cpu().numpy() if hasattr(a, "cpu") else np.asarray(a)


def assemble(nodes, adj: sp.csr_matrix, x, y, train_mask: np.ndarray, costs: np.ndarray,
             z: np.ndarray | None = None, connect: bool = True,
             max_connectors: int | None = None) -> dict:
    nodes = np.sort(np.asarray(nodes, dtype=np.int64))
    sub = adj[nodes][:, nodes].tocsr()
    ncomp, comp = connected_components(sub, directed=False)
    extra = []
    print(connect, ncomp)
    if connect and ncomp > 1:
        if z is None:
            raise ValueError("connect=True needs z (WL features)")
        sizes = np.bincount(comp)
        main = int(np.argmax(sizes))
        main_idx = np.flatnonzero(comp == main)
        zs = z[nodes].astype(np.float64)
        deg = np.diff(adj.indptr)[nodes]
        todo = [c for c in np.argsort(-sizes, kind="stable") if c != main]   # largest fragments first
        if max_connectors is not None:
            todo = todo[:max(0, max_connectors)]
        for c in todo:
            mem = np.flatnonzero(comp == c)
            rep = mem[np.argmax(deg[mem])]
            d2 = ((zs[main_idx] - zs[rep]) ** 2).sum(1)
            extra.append((rep, main_idx[int(np.argmin(d2))]))
    coo = sub.tocoo()
    ei = np.stack([coo.row, coo.col]).astype(np.int64)
    if extra:
        e = np.array(extra, dtype=np.int64).T
        ei = np.concatenate([ei, e, e[::-1]], axis=1)
    n_edges_und = sub.nnz // 2 + len(extra)
    x_np, y_np = _np(x), _np(y)
    return {
        "nodes": nodes,
        "x": x_np[nodes],
        "y": y_np[nodes],
        "target": np.asarray(train_mask)[nodes],
        "edge_index": ei,
        "n_components": int(ncomp),
        "n_connectors": len(extra),
        "n_edges": int(n_edges_und),
        "ints": int(costs[nodes].sum() + 2 * n_edges_und),
    }


def to_pyg(d: dict):
    import torch
    from torch_geometric.data import Data
    return Data(
        x=torch.tensor(d["x"], dtype=torch.float32),
        edge_index=torch.tensor(d["edge_index"], dtype=torch.long),
        y=torch.tensor(d["y"]),
        target=torch.tensor(d["target"], dtype=torch.bool),
        orig_id=torch.tensor(d["nodes"], dtype=torch.long),   # ids in the ORIGINAL graph
    )
