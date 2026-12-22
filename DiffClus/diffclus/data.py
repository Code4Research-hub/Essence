"""Dataset loading for the seven benchmark graphs used in the paper, plus five
large graphs stored in the GraphSAINT layout (SAINT_DATASETS)."""

import json
import os

import numpy as np
import scipy.sparse as sp
import torch
from torch_geometric.data import Data
from torch_geometric import datasets as pyg_datasets
from torch_geometric.transforms import NormalizeFeatures
from torch_geometric.utils import remove_self_loops, to_undirected

# Read from <root>/<name>/{adj_full.npz, feats.npy, class_map.json}. Not downloaded automatically.
SAINT_DATASETS = ("flickr", "ogbn-arxiv", "reddit", "ogbn-products", "mag240m")


def load_saint(name, root):
    """Load a GraphSAINT-layout graph: undirected, no self-loops, standardized features.

    Features are z-scored per column instead of row-normalized. They can be negative
    (e.g. ogbn-arxiv embeddings), so dividing a row by its sum is not meaningful."""
    from sklearn.preprocessing import StandardScaler

    folder = os.path.join(root, name)
    adj_path = os.path.join(folder, "adj_full.npz")
    if not os.path.exists(adj_path):
        raise FileNotFoundError(
            f"{adj_path} not found. '{name}' is not downloaded automatically: put adj_full.npz, "
            f"feats.npy and class_map.json in {folder}.")
    adj = sp.load_npz(adj_path).tocoo()
    feats = np.load(os.path.join(folder, "feats.npy")).astype(np.float32)
    with open(os.path.join(folder, "class_map.json")) as f:
        class_map = json.load(f)
    y = np.zeros(len(feats), dtype=np.int64)
    for node, label in class_map.items():
        y[int(node)] = label

    edge_index = torch.from_numpy(np.stack([adj.row, adj.col]).astype(np.int64))
    edge_index = to_undirected(remove_self_loops(edge_index)[0], num_nodes=len(feats))
    x = torch.from_numpy(StandardScaler().fit_transform(feats).astype(np.float32))
    data = Data(x=x, edge_index=edge_index, y=torch.from_numpy(y))
    data.num_classes = len(np.unique(y))
    return data


def load_dataset(name, device, root="./data"):
    """Load one of the benchmark datasets.

    Args:
        name: one of {'cora', 'citeseer', 'pubmed', 'photo', 'computers', 'cs', 'physics'}
            or one of SAINT_DATASETS
        device: torch.device to move the graph to
        root: directory to download/cache raw data into

    Returns:
        A PyG Data object with `.num_classes` set, moved to `device`.
    """
    name = name.lower()
    if name in SAINT_DATASETS:
        return load_saint(name, root).to(device)
    loaders = {
        "cora":      lambda: pyg_datasets.Planetoid(root, "Cora", transform=NormalizeFeatures()),
        "citeseer":  lambda: pyg_datasets.Planetoid(root, "CiteSeer", transform=NormalizeFeatures()),
        "pubmed":    lambda: pyg_datasets.Planetoid(root, "PubMed", transform=NormalizeFeatures()),
        "photo":     lambda: pyg_datasets.Amazon(root, "Photo", transform=NormalizeFeatures()),
        "computers": lambda: pyg_datasets.Amazon(root, "Computers", transform=NormalizeFeatures()),
        "cs":        lambda: pyg_datasets.Coauthor(root, "CS", transform=NormalizeFeatures()),
        "physics":   lambda: pyg_datasets.Coauthor(root, "Physics", transform=NormalizeFeatures()),
    }
    if name not in loaders:
        raise ValueError(f"Unknown dataset '{name}'. Choose from {list(loaders) + list(SAINT_DATASETS)}.")

    dataset = loaders[name]()
    data = dataset[0]
    data.edge_index = to_undirected(data.edge_index)
    data.num_classes = dataset.num_classes
    return data.to(device)
