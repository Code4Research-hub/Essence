"""Full DiffClus training pipeline: Phase 1 (BYOL pretraining) -> cluster
center initialization -> Phase 2 (dual-gated refinement).

See experiments/pipeline_execution_order.md for the exact step-by-step
execution trace, including which sub-step depends on which within a
single Phase 2 iteration.
"""

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans

from .model import DiffClus
from .utils import augment, set_seed


def train_diffclus(data, candidate_ei, seed, hidden_dim, n_layers,
                 lr_p1, lr_p2, momentum, temp, coassign_floor_mult, neighbor_weight,
                 epochs_p1, epochs_p2,
                 drop_edge_p_1=0.3, drop_feat_p_1=0.2, drop_edge_p_2=0.2, drop_feat_p_2=0.1,
                 device="cpu", verbose=False, return_model=False):
    """Trains DiffClus end-to-end and returns the final node embeddings.

    Args:
        data: PyG Data object with .x, .edge_index, .num_classes (from diffclus.data.load_dataset)
        candidate_ei: diffusion-expanded candidate pool (from diffclus.pool.build_exact_pool
            or build_approx_pool), built once outside this function and reused across seeds
        seed: random seed for this run
        hidden_dim, n_layers: encoder architecture
        lr_p1, lr_p2: Phase 1 / Phase 2 learning rates
        momentum: EMA momentum for the target encoder
        temp: soft-assignment softmax temperature
        coassign_floor_mult: dual gate's co-assignment floor multiplier (beta)
        neighbor_weight: smoothing-loss weight (lambda)
        epochs_p1, epochs_p2: epoch budgets for each phase
        drop_edge_p_*, drop_feat_p_*: Phase 1 augmentation rates for the two views
        device: torch device
        verbose: print progress if True
        return_model: also return the trained model, to embed a graph other than `data`

    Returns:
        final_embeddings: torch.Tensor of shape (n, hidden_dim)
        (final_embeddings, model) if return_model is True
    """
    set_seed(seed)
    x, ei = data.x, data.edge_index
    n_clusters = data.num_classes

    model = DiffClus(
        in_dim=data.num_features, hidden_dim=hidden_dim, n_clusters=n_clusters,
        n_layers=n_layers, momentum=momentum, temp=temp,
        coassign_floor_mult=coassign_floor_mult, neighbor_weight=neighbor_weight,
    ).to(device)

    # ---- Phase 1: BYOL representation pretraining ----
    opt1 = torch.optim.Adam(model.trainable_parameters(), lr=lr_p1, weight_decay=1e-5)
    for step in range(epochs_p1):
        model.train()
        x1, ei1 = augment(x, ei, drop_edge_p_1, drop_feat_p_1, device)
        x2, ei2 = augment(x, ei, drop_edge_p_2, drop_feat_p_2, device)
        opt1.zero_grad()
        loss1 = model.phase1_loss(x1, ei1, x2, ei2)
        loss1.backward()
        opt1.step()
        model.update_target(momentum)
        if verbose and (step + 1) % max(1, epochs_p1 // 5) == 0:
            print(f"  [Phase 1] step {step + 1}/{epochs_p1}  loss={loss1.item():.4f}")

    # ---- Cluster center initialization ----
    model.eval()
    with torch.no_grad():
        h0 = model.embed(x, ei)
    Z0 = F.normalize(h0, dim=-1).cpu().numpy()
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed).fit(Z0)
    centers = km.cluster_centers_
    centers = centers / (np.linalg.norm(centers, axis=1, keepdims=True) + 1e-8)
    model.cluster_centers.data = torch.tensor(centers, dtype=torch.float32, device=device)

    # ---- Phase 2: dual-gated cluster refinement ----
    opt2 = torch.optim.Adam([
        {"params": model.online_encoder.parameters(), "lr": lr_p2 * 0.05, "weight_decay": 1e-5},
        {"params": [model.cluster_centers], "lr": lr_p2, "weight_decay": 0.0},
    ])
    for step in range(epochs_p2):
        model.train()
        h = model.online_encoder(x, ei)
        loss2, comps = model.phase2_loss(h, x, ei, candidate_ei)
        opt2.zero_grad()
        loss2.backward()
        torch.nn.utils.clip_grad_norm_(model.online_encoder.parameters(), max_norm=0.5)
        opt2.step()
        model.update_target(momentum)
        if verbose and (step + 1) % max(1, epochs_p2 // 5) == 0:
            print(f"  [Phase 2] step {step + 1}/{epochs_p2}  loss={loss2.item():.4f}  "
                  f"topo={comps['topo']:.4f}  n_pos={comps['n_pos']}")

    model.eval()
    with torch.no_grad():
        final_embeddings = model.embed(x, ei)
    return (final_embeddings, model) if return_model else final_embeddings
