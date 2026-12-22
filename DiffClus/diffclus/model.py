"""DiffClus model: BYOL-style momentum encoder pair + dual-gated positive
selection over a diffusion-expanded candidate pool.

See methodology.md for the full derivation of every loss term and the
theoretical grounding (cluster assumption, non-collapse via architectural
asymmetry, co-training-style dual-gate independence argument).
"""

import copy
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, BatchNorm


class Encoder(nn.Module):
    """Stacked GCN encoder, PReLU + BatchNorm between layers."""

    def __init__(self, in_dim, hidden_dim, n_layers=2):
        super().__init__()
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        self.acts = nn.ModuleList()
        for i in range(n_layers):
            d_in = in_dim if i == 0 else hidden_dim
            self.convs.append(GCNConv(d_in, hidden_dim))
            self.bns.append(BatchNorm(hidden_dim))
            self.acts.append(nn.PReLU())

    def forward(self, x, edge_index):
        for conv, bn, act in zip(self.convs, self.bns, self.acts):
            x = act(bn(conv(x, edge_index)))
        return x

    def forward_adj(self, x, adj_norm):
        """Same as forward(), but takes the normalized adjacency from gcn_norm_csr().
        Never builds per-edge messages, so memory is O(n * hidden_dim), not O(|E| * hidden_dim)."""
        for conv, bn, act in zip(self.convs, self.bns, self.acts):
            x = act(bn(adj_norm @ conv.lin(x) + conv.bias))
        return x

    def reset_parameters(self):
        for c in self.convs:
            c.reset_parameters()
        for b in self.bns:
            b.reset_parameters()
        for a in self.acts:
            nn.init.constant_(a.weight, 0.25)


def gcn_norm_csr(adj):
    """D^-1/2 (A+I) D^-1/2 as a torch CSR tensor, from a scipy adjacency that is
    symmetric, unweighted and has no self-loops. Matches GCNConv's normalization."""
    a = (adj.astype(np.float32) + sp.eye(adj.shape[0], dtype=np.float32, format="csr")).tocsr()
    d = sp.diags((1.0 / np.sqrt(np.asarray(a.sum(1)).ravel())).astype(np.float32))
    a = (d @ a @ d).tocsr()
    return torch.sparse_csr_tensor(torch.from_numpy(a.indptr.astype(np.int64)),
                                   torch.from_numpy(a.indices.astype(np.int64)),
                                   torch.from_numpy(a.data.astype(np.float32)), size=a.shape)


class MLP(nn.Module):
    """Predictor used on the online branch only (Phase 1)."""

    def __init__(self, in_dim, out_dim, hidden_dim=None):
        super().__init__()
        hidden_dim = hidden_dim or in_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.PReLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class DiffClus(nn.Module):
    """Online/target encoder pair (BYOL), learnable cluster centers, and
    dual-gated positive-pair selection for Phase 2 refinement."""

    def __init__(self, in_dim, hidden_dim, n_clusters, n_layers=2,
                 momentum=0.97, temp=0.3, coassign_floor_mult=1.5, neighbor_weight=0.5):
        super().__init__()
        self.n_clusters = n_clusters
        self.momentum = momentum
        self.temp = temp
        self.coassign_floor_mult = coassign_floor_mult
        self.neighbor_weight = neighbor_weight

        self.online_encoder = Encoder(in_dim, hidden_dim, n_layers)
        self.predictor = MLP(hidden_dim, hidden_dim, hidden_dim * 2)
        self.target_encoder = copy.deepcopy(self.online_encoder)
        self.target_encoder.reset_parameters()
        for p in self.target_encoder.parameters():
            p.requires_grad = False

        self.cluster_centers = nn.Parameter(torch.empty(n_clusters, hidden_dim))
        nn.init.xavier_uniform_(self.cluster_centers)

    # ---- shared utilities ----
    def trainable_parameters(self):
        return list(self.online_encoder.parameters()) + list(self.predictor.parameters())

    @torch.no_grad()
    def update_target(self, mm):
        for p_o, p_t in zip(self.online_encoder.parameters(), self.target_encoder.parameters()):
            p_t.data.mul_(mm).add_(p_o.data, alpha=1.0 - mm)

    @torch.no_grad()
    def embed(self, x, edge_index):
        self.eval()
        return self.online_encoder(x, edge_index).detach()

    @torch.no_grad()
    def embed_adj(self, x, adj_norm):
        """embed() for large graphs: see Encoder.forward_adj."""
        self.eval()
        return self.online_encoder.forward_adj(x, adj_norm).detach()

    def soft_assignment(self, h):
        h_n = F.normalize(h, dim=-1)
        c_n = F.normalize(self.cluster_centers, dim=-1)
        dist = 1.0 - h_n @ c_n.T
        return F.softmax(-dist / self.temp, dim=-1)

    # ---- Phase 1: BYOL representation pretraining ----
    def phase1_loss(self, x1, ei1, x2, ei2):
        z1_online = self.online_encoder(x1, ei1)
        z2_online = self.online_encoder(x2, ei2)
        q1 = self.predictor(z1_online)
        q2 = self.predictor(z2_online)
        with torch.no_grad():
            z1_target = self.target_encoder(x1, ei1).detach()
            z2_target = self.target_encoder(x2, ei2).detach()
        q1, q2 = F.normalize(q1, dim=-1), F.normalize(q2, dim=-1)
        z1_target, z2_target = F.normalize(z1_target, dim=-1), F.normalize(z2_target, dim=-1)
        return 2 - (q1 * z2_target).sum(-1).mean() - (q2 * z1_target).sum(-1).mean()

    # ---- Phase 2: dual-gated positive selection ----
    def dual_gate_pairs(self, h_target, candidate_ei, probs_target):
        """Gate 1 (adaptive similarity threshold) AND Gate 2 (co-assignment
        floor), both computed from the target (teacher), never the online
        network being optimized this step."""
        h_n = F.normalize(h_target, dim=-1)
        src, dst = candidate_ei
        n = h_n.size(0)
        device = h_n.device

        sim = (h_n[src] * h_n[dst]).sum(-1)
        sim_sum = torch.zeros(n, device=device).index_add_(0, src, sim)
        cnt = torch.zeros(n, device=device).index_add_(0, src, torch.ones_like(sim))
        sim_mean = sim_sum / cnt.clamp(min=1)
        sim_sq = torch.zeros(n, device=device).index_add_(0, src, sim ** 2)
        sim_std = ((sim_sq / cnt.clamp(min=1)) - sim_mean ** 2).clamp(min=0).sqrt()
        gate1 = sim > (sim_mean[src] + 0.5 * sim_std[src])

        coassign = (probs_target[src] * probs_target[dst]).sum(-1)
        gate2 = coassign > (self.coassign_floor_mult / self.n_clusters)

        mask = gate1 & gate2
        return torch.stack([src[mask], dst[mask]])

    def phase2_loss(self, h, x, edge_index, candidate_ei):
        with torch.no_grad():
            h_t = self.target_encoder(x, edge_index)
            probs_t = self.soft_assignment(h_t)

        pairs = self.dual_gate_pairs(h_t, candidate_ei, probs_t)
        h_n = F.normalize(h, dim=-1)
        if pairs.size(1) > 0:
            topo_loss = (1.0 - (h_n[pairs[0]] * h_n[pairs[1]]).sum(-1)).mean()
        else:
            topo_loss = h_n.new_tensor(0.0)

        c_n = F.normalize(self.cluster_centers, dim=-1)
        cc_mask = ~torch.eye(self.n_clusters, dtype=torch.bool, device=h.device)
        diversity_loss = (c_n @ c_n.T)[cc_mask].mean()

        probs = self.soft_assignment(h)
        src2, dst2 = edge_index
        nbr_sum = torch.zeros_like(probs_t).index_add_(0, dst2, probs_t[src2])
        deg = torch.zeros(h.size(0), 1, device=h.device).index_add_(
            0, dst2, torch.ones(src2.size(0), 1, device=h.device))
        n_mean = (nbr_sum / deg.clamp(min=1)).clamp(min=1e-8)
        n_mean = n_mean / n_mean.sum(-1, keepdim=True)
        smooth_loss = F.mse_loss(probs, n_mean)

        loss = topo_loss + diversity_loss + self.neighbor_weight * smooth_loss
        return loss, dict(topo=topo_loss.item(), diversity=diversity_loss.item(),
                           smooth=smooth_loss.item(), n_pos=int(pairs.size(1)))
