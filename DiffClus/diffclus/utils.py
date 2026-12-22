"""Shared utilities: seeding and Phase 1 graph augmentation."""

import random
import numpy as np
import torch
from torch_geometric.utils import dropout_edge


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def augment(x, edge_index, p_edge, p_feat, device):
    """Edge dropout + feature masking, used for Phase 1's two augmented views."""
    new_ei = dropout_edge(edge_index, p=p_edge)[0] if p_edge > 0 else edge_index
    if p_feat > 0:
        mask = torch.empty(x.size(1), device=device).uniform_(0, 1) < p_feat
        new_x = x.clone()
        new_x[:, mask] = 0.0
    else:
        new_x = x
    return new_x, new_ei
