"""
Standalone CPU hyperparameter search -- independent of the main pipeline.
Tunes citeseer / pubmed / photo / computers INDEPENDENTLY (no cross-dataset
averaging), since parameters tuned on cora+cs were never validated on these.

Uses the APPROXIMATE candidate pool (truncated-PPR + restricted KNN), not
the exact O(n^2) version -- required for CPU feasibility, especially on
pubmed (~19.7k nodes).

Approximate node counts, for setting epoch_frac / push_top_m per dataset:
    citeseer  ~3.3k nodes   (start here -- fastest, good sanity check)
    photo     ~7.6k nodes
    computers ~13.8k nodes
    pubmed    ~19.7k nodes  (largest -- run last, or with a smaller epoch_frac)

Persistent SQLite storage is on by default -- a run left overnight and
interrupted resumes with load_if_exists=True instead of restarting.
"""

import os
import json
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric import datasets as pyg_datasets
from torch_geometric.transforms import NormalizeFeatures
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected, dropout_edge, remove_self_loops
from torch_geometric.nn import GCNConv, BatchNorm
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import optuna
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner

DEVICE = torch.device('cpu')


# ============================================================
# 1. DATASET LOADING -- only the four datasets in question
# ============================================================
DATA_ROOT = './data'

# GraphSAINT layout, read from DATA_ROOT/<name>/ (same preprocessing as diffclus/data.py)
SAINT_DATASETS = ('flickr', 'ogbn-arxiv', 'reddit', 'ogbn-products', 'mag240m')


def load_saint(name):
    from sklearn.preprocessing import StandardScaler
    folder = os.path.join(DATA_ROOT, name)
    adj = sp.load_npz(os.path.join(folder, 'adj_full.npz')).tocoo()
    feats = np.load(os.path.join(folder, 'feats.npy')).astype(np.float32)
    with open(os.path.join(folder, 'class_map.json')) as f:
        class_map = json.load(f)
    y = np.zeros(len(feats), dtype=np.int64)
    for node, label in class_map.items():
        y[int(node)] = label
    edge_index = torch.from_numpy(np.stack([adj.row, adj.col]).astype(np.int64))
    edge_index = to_undirected(remove_self_loops(edge_index)[0], num_nodes=len(feats))
    data = Data(x=torch.from_numpy(StandardScaler().fit_transform(feats).astype(np.float32)),
                edge_index=edge_index, y=torch.from_numpy(y))
    data.num_classes = len(np.unique(y))
    return data


def load_dataset(name):
    name = name.lower()
    if name in SAINT_DATASETS:
        return load_saint(name).to(DEVICE)
    loaders = {
        'cora':  lambda: pyg_datasets.Planetoid(DATA_ROOT, 'Cora', transform=NormalizeFeatures()),
        'citeseer':  lambda: pyg_datasets.Planetoid(DATA_ROOT, 'CiteSeer', transform=NormalizeFeatures()),
        'pubmed':    lambda: pyg_datasets.Planetoid(DATA_ROOT, 'PubMed',   transform=NormalizeFeatures()),
        'photo':     lambda: pyg_datasets.Amazon(DATA_ROOT, 'Photo',      transform=NormalizeFeatures()),
        'computers': lambda: pyg_datasets.Amazon(DATA_ROOT, 'Computers',  transform=NormalizeFeatures()),
        'cs':        lambda: pyg_datasets.Coauthor(DATA_ROOT, 'CS', transform=NormalizeFeatures()),
        'physics':   lambda: pyg_datasets.Coauthor(DATA_ROOT, 'Physics', transform=NormalizeFeatures()),
    }
    assert name in loaders, f"This script only covers {list(loaders) + list(SAINT_DATASETS)}."
    dataset = loaders[name]()
    data = dataset[0]
    data.edge_index = to_undirected(data.edge_index)
    data.num_classes = dataset.num_classes
    return data.to(DEVICE)


# ============================================================
# 2. APPROXIMATE CANDIDATE POOL (unchanged logic from the GPU
#    version -- already CPU-native, no edits needed here)
# ============================================================
@torch.no_grad()
def compute_ppr_diffusion(x, edge_index, num_nodes, alpha, k_hops):
    row, col = edge_index
    self_loop = torch.arange(num_nodes, device=DEVICE)
    row_sl = torch.cat([row, self_loop])
    col_sl = torch.cat([col, self_loop])
    deg = torch.zeros(num_nodes, device=DEVICE).index_add_(
        0, row_sl, torch.ones_like(row_sl, dtype=torch.float))
    deg_inv = 1.0 / deg.clamp(min=1)
    T = torch.sparse_coo_tensor(
        torch.stack([row_sl, col_sl]), deg_inv[row_sl], (num_nodes, num_nodes)
    ).coalesce()
    z = x
    for _ in range(k_hops):
        z = (1 - alpha) * torch.sparse.mm(T, z) + alpha * x
    return z


def _truncate_csr_rows(M, top_m, eps):
    M = M.tocsr()
    M.data[M.data < eps] = 0.0
    M.eliminate_zeros()
    indptr, indices, data = M.indptr, M.indices, M.data
    new_data, new_indices, new_indptr = [], [], [0]
    for i in range(M.shape[0]):
        s, e = indptr[i], indptr[i + 1]
        ridx, rval = indices[s:e], data[s:e]
        if len(rval) > top_m:
            keep = np.argpartition(-rval, top_m)[:top_m]
            ridx, rval = ridx[keep], rval[keep]
        new_indices.append(ridx)
        new_data.append(rval)
        new_indptr.append(new_indptr[-1] + len(rval))
    idx = np.concatenate(new_indices) if new_indices else np.array([], dtype=np.int64)
    val = np.concatenate(new_data) if new_data else np.array([], dtype=np.float32)
    return sp.csr_matrix((val, idx, new_indptr), shape=M.shape)


def _csr_to_padded_tensors(M, top_m):
    M = M.tocsr()
    n = M.shape[0]
    cand_idx = -np.ones((n, top_m), dtype=np.int64)
    indptr, indices, data = M.indptr, M.indices, M.data
    for i in range(n):
        s, e = indptr[i], indptr[i + 1]
        w = min(e - s, top_m)
        if w > 0:
            order = np.argsort(-data[s:e])[:w]
            cand_idx[i, :w] = indices[s:e][order]
    return torch.from_numpy(cand_idx).to(DEVICE)


def sparse_truncated_reach(edge_index, num_nodes, alpha, n_hops, top_m, eps):
    row, col = edge_index.cpu().numpy()
    A = sp.coo_matrix((np.ones(len(row), dtype=np.float32), (row, col)), shape=(num_nodes, num_nodes))
    A = (A + sp.eye(num_nodes, dtype=np.float32)).tocsr()
    deg = np.asarray(A.sum(1)).flatten()
    deg[deg == 0] = 1
    T = sp.diags(1.0 / deg) @ A
    seed = sp.eye(num_nodes, format='csr', dtype=np.float32)
    mass = seed.copy()
    for _ in range(n_hops):
        mass = (1 - alpha) * (mass @ T) + alpha * seed
        mass = _truncate_csr_rows(mass, top_m, eps)
    return _csr_to_padded_tensors(mass, top_m)


@torch.no_grad()
def restricted_feature_knn(z, cand_idx, knn_k, chunk_size):
    n, top_m = cand_idx.shape
    z_norm = F.normalize(z, dim=-1)
    k = min(knn_k, top_m)
    src_list, dst_list = [], []
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        idx_chunk = cand_idx[start:end]
        valid_mask = idx_chunk >= 0
        safe_idx = idx_chunk.clamp(min=0)
        z_cand = z_norm[safe_idx]
        sim = (z_norm[start:end].unsqueeze(1) * z_cand).sum(-1)
        sim = sim.masked_fill(~valid_mask, -float('inf'))
        topk_val, topk_pos = sim.topk(k, dim=-1)
        topk_idx = torch.gather(idx_chunk, 1, topk_pos)
        valid_topk = topk_val > -float('inf')
        rows = torch.arange(start, end, device=DEVICE).unsqueeze(1).expand(-1, k)
        src_list.append(rows[valid_topk])
        dst_list.append(topk_idx[valid_topk])
    return torch.stack([torch.cat(src_list), torch.cat(dst_list)])


def build_candidate_pool_approx(x, edge_index, num_nodes, ppr_alpha, ppr_hops,
                                 push_top_m, push_eps, knn_k, knn_chunk_size):
    z = compute_ppr_diffusion(x, edge_index, num_nodes, ppr_alpha, ppr_hops)
    cand_idx = sparse_truncated_reach(edge_index, num_nodes, ppr_alpha, ppr_hops, push_top_m, push_eps)
    knn_ei = restricted_feature_knn(z, cand_idx, knn_k, knn_chunk_size)
    knn_ei_sym = torch.cat([knn_ei, knn_ei.flip(0)], dim=1)
    combined = torch.cat([edge_index, knn_ei_sym], dim=1)
    return torch.unique(combined, dim=1)


# ============================================================
# 3. MODEL -- self-contained, GCN backbone only (cheapest on CPU)
# ============================================================
def augment(x, edge_index, p_edge, p_feat):
    new_ei = dropout_edge(edge_index, p=p_edge)[0] if p_edge > 0 else edge_index
    if p_feat > 0:
        mask = torch.empty(x.size(1), device=DEVICE).uniform_(0, 1) < p_feat
        new_x = x.clone()
        new_x[:, mask] = 0.
    else:
        new_x = x
    return new_x, new_ei


class Encoder(nn.Module):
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

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()
        for bn in self.bns:
            bn.reset_parameters()
        for act in self.acts:
            nn.init.constant_(act.weight, 0.25)


class MLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden_dim=None):
        super().__init__()
        hidden_dim = hidden_dim or in_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.BatchNorm1d(hidden_dim),
            nn.PReLU(), nn.Linear(hidden_dim, out_dim))

    def forward(self, x):
        return self.net(x)


class MiniModel(nn.Module):
    """Self-contained: online/target encoder pair, dual-gated Phase 2. No
    dependency on the main pipeline's MAC2 class."""

    def __init__(self, in_dim, hidden_dim, n_clusters, n_layers,
                 momentum, temp, neighbor_weight, coassign_floor_mult):
        super().__init__()
        import copy
        self.n_clusters = n_clusters
        self.momentum = momentum
        self.temp = temp
        self.neighbor_weight = neighbor_weight
        self.coassign_floor_mult = coassign_floor_mult

        self.online_encoder = Encoder(in_dim, hidden_dim, n_layers)
        self.predictor = MLP(hidden_dim, hidden_dim, hidden_dim * 2)
        self.target_encoder = copy.deepcopy(self.online_encoder)
        self.target_encoder.reset_parameters()
        for p in self.target_encoder.parameters():
            p.requires_grad = False

        self.cluster_centers = nn.Parameter(torch.empty(n_clusters, hidden_dim))
        nn.init.xavier_uniform_(self.cluster_centers)

    def trainable_parameters(self):
        return list(self.online_encoder.parameters()) + list(self.predictor.parameters())

    @torch.no_grad()
    def update_target(self, mm):
        for p_o, p_t in zip(self.online_encoder.parameters(), self.target_encoder.parameters()):
            p_t.data.mul_(mm).add_(p_o.data, alpha=1. - mm)

    @torch.no_grad()
    def embed(self, x, edge_index):
        self.eval()
        return self.online_encoder(x, edge_index).detach()

    def phase1_loss(self, x1, ei1, x2, ei2):
        z1o, z2o = self.online_encoder(x1, ei1), self.online_encoder(x2, ei2)
        q1, q2 = self.predictor(z1o), self.predictor(z2o)
        with torch.no_grad():
            z1t = self.target_encoder(x1, ei1).detach()
            z2t = self.target_encoder(x2, ei2).detach()
        q1, q2 = F.normalize(q1, dim=-1), F.normalize(q2, dim=-1)
        z1t, z2t = F.normalize(z1t, dim=-1), F.normalize(z2t, dim=-1)
        return 2 - (q1 * z2t).sum(-1).mean() - (q2 * z1t).sum(-1).mean()

    def soft_assignment(self, h):
        h_n = F.normalize(h, dim=-1)
        c_n = F.normalize(self.cluster_centers, dim=-1)
        dist = 1.0 - h_n @ c_n.T
        return F.softmax(-dist / self.temp, dim=-1)

    def build_positive_pairs(self, h_target, candidate_ei, probs_target):
        h_n = F.normalize(h_target, dim=-1)
        src, dst = candidate_ei
        n = h_n.size(0)
        sim = (h_n[src] * h_n[dst]).sum(-1)
        sim_sum = torch.zeros(n, device=DEVICE).index_add_(0, src, sim)
        cnt = torch.zeros(n, device=DEVICE).index_add_(0, src, torch.ones_like(sim))
        sim_mean = sim_sum / cnt.clamp(min=1)
        sim_sq = torch.zeros(n, device=DEVICE).index_add_(0, src, sim ** 2)
        sim_std = ((sim_sq / cnt.clamp(min=1)) - sim_mean ** 2).clamp(min=0).sqrt()
        sim_mask = sim > (sim_mean[src] + 0.5 * sim_std[src])

        coassign = (probs_target[src] * probs_target[dst]).sum(-1)
        coassign_mask = coassign > (self.coassign_floor_mult / self.n_clusters)

        mask = sim_mask & coassign_mask
        return src[mask], dst[mask]

    def phase2_loss(self, h, x, edge_index, candidate_ei):
        h_n = F.normalize(h, dim=-1)
        with torch.no_grad():
            h_t = self.target_encoder(x, edge_index)
            probs_t = self.soft_assignment(h_t)

        pos_src, pos_dst = self.build_positive_pairs(h_t, candidate_ei, probs_t)
        if pos_src.numel() > 0:
            topo_loss = (1.0 - (h_n[pos_src] * h_n[pos_dst]).sum(-1)).mean()
        else:
            topo_loss = h_n.new_tensor(0.0)

        c_n = F.normalize(self.cluster_centers, dim=-1)
        cc_sim = c_n @ c_n.T
        mask = ~torch.eye(self.n_clusters, dtype=torch.bool, device=DEVICE)
        diversity_loss = cc_sim[mask].mean()

        probs = self.soft_assignment(h)
        src2, dst2 = edge_index
        nbr_sum = torch.zeros_like(probs_t).index_add_(0, dst2, probs_t[src2])
        deg = torch.zeros(h.size(0), 1, device=DEVICE).index_add_(
            0, dst2, torch.ones(src2.size(0), 1, device=DEVICE))
        n_mean = (nbr_sum / deg.clamp(min=1)).clamp(min=1e-8)
        n_mean = n_mean / n_mean.sum(-1, keepdim=True)
        smooth_loss = F.mse_loss(probs, n_mean)

        return topo_loss + diversity_loss + self.neighbor_weight * smooth_loss


# ============================================================
# 4. UNSUPERVISED OBJECTIVE -- no labels used, ever
# ============================================================
@torch.no_grad()
def compute_modularity(edge_index, pred_labels, num_nodes):
    src, dst = edge_index
    m = src.size(0) / 2.0
    if m == 0:
        return 0.0
    deg = torch.zeros(num_nodes, device=DEVICE).index_add_(0, src, torch.ones_like(src, dtype=torch.float))
    lab = torch.as_tensor(pred_labels, device=DEVICE)
    internal = (lab[src] == lab[dst]).float().sum().item() / 2.0
    n_clusters = int(lab.max().item()) + 1
    deg_sum_sq = sum(deg[lab == c].sum().item() ** 2 for c in range(n_clusters))
    return (internal / m) - (deg_sum_sq / (4 * m ** 2))


def unsupervised_score(emb, edge_index, num_nodes, n_clusters, seed, sample_size):
    Z = F.normalize(emb, dim=1).detach().cpu().numpy()
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed).fit(Z)
    idx = np.random.choice(len(Z), min(sample_size, len(Z)), replace=False)
    try:
        sil = silhouette_score(Z[idx], km.labels_[idx])
    except Exception:
        sil = -1.0
    mod = compute_modularity(edge_index, km.labels_, num_nodes)
    return 0.5 * sil + 0.5 * mod


# ============================================================
# 5. SINGLE-TRIAL TRAINING -- reduced budget, prunable
# ============================================================
def run_trial(data, n_clusters, hp, trial=None, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    x, ei = data.x, data.edge_index
    n = x.size(0)

    model = MiniModel(
        in_dim=data.num_features, hidden_dim=hp['hidden_dim'], n_clusters=n_clusters,
        n_layers=2, momentum=hp['momentum'], temp=hp['temp'],
        neighbor_weight=hp['neighbor_weight'], coassign_floor_mult=hp['coassign_floor_mult'],
    ).to(DEVICE)

    candidate_ei = build_candidate_pool_approx(
        x, ei, n, ppr_alpha=hp['ppr_alpha'], ppr_hops=hp['ppr_hops'],
        push_top_m=hp['push_top_m'], push_eps=hp['push_eps'],
        knn_k=hp['knn_k'], knn_chunk_size=hp['knn_chunk_size'],
    )

    # Phase 1
    opt1 = torch.optim.Adam(model.trainable_parameters(), lr=hp['lr_p1'], weight_decay=1e-5)
    for step in range(hp['epochs_p1']):
        model.train()
        x1, ei1 = augment(x, ei, hp['drop_edge_p_1'], hp['drop_feat_p_1'])
        x2, ei2 = augment(x, ei, hp['drop_edge_p_2'], hp['drop_feat_p_2'])
        opt1.zero_grad()
        model.phase1_loss(x1, ei1, x2, ei2).backward()
        opt1.step()
        mm = hp['momentum'] + (1 - hp['momentum']) * (step / max(1, hp['epochs_p1']))
        model.update_target(mm)

    # seed cluster centers (single KMeans -- proxy objective, not the full ensemble)
    model.eval()
    with torch.no_grad():
        h0 = model.embed(x, ei)
    Z0 = F.normalize(h0, dim=-1).cpu().numpy()
    km0 = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed).fit(Z0)
    centers = km0.cluster_centers_
    centers = centers / (np.linalg.norm(centers, axis=1, keepdims=True) + 1e-8)
    model.cluster_centers.data = torch.tensor(centers, dtype=torch.float32)

    # Phase 2
    opt2 = torch.optim.Adam([
        {'params': model.online_encoder.parameters(), 'lr': hp['lr_p2'] * 0.05, 'weight_decay': 1e-5},
        {'params': [model.cluster_centers], 'lr': hp['lr_p2'], 'weight_decay': 0.0},
    ])
    eval_every = max(5, hp['epochs_p2'] // 5)
    last_score = -1e9
    for step in range(hp['epochs_p2']):
        model.train()
        h = model.online_encoder(x, ei)
        loss = model.phase2_loss(h, x, ei, candidate_ei)
        opt2.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.online_encoder.parameters(), max_norm=0.5)
        opt2.step()
        model.update_target(hp['momentum'])

        if (step + 1) % eval_every == 0 or step == hp['epochs_p2'] - 1:
            model.eval()
            with torch.no_grad():
                emb = model.embed(x, ei)
            last_score = unsupervised_score(emb, ei, n, n_clusters, seed, sample_size=hp['silhouette_sample'])
            if trial is not None:
                trial.report(last_score, step)
                if trial.should_prune():
                    raise optuna.TrialPruned()
    return last_score


# ============================================================
# 6. OBJECTIVE + SINGLE CALLING FUNCTION
#    Every operational knob is an argument here -- no editing
#    the search space or the training loop per dataset.
# ============================================================
def make_objective(data, n_clusters, epoch_frac, push_top_m, push_eps,
                    knn_chunk_size, silhouette_sample, seed):
    def objective(trial):
        hp = dict(
            hidden_dim=trial.suggest_categorical('hidden_dim', [128, 256, 512]),
            lr_p1=trial.suggest_float('lr_p1', 1e-4, 5e-3, log=True),
            lr_p2=trial.suggest_float('lr_p2', 1e-4, 5e-3, log=True),
            temp=trial.suggest_float('temp', 0.1, 1.0),
            neighbor_weight=trial.suggest_float('neighbor_weight', 0.0, 1.0),
            momentum=trial.suggest_float('momentum', 0.9, 0.999),
            drop_edge_p_1=trial.suggest_float('drop_edge_p_1', 0.0, 0.5),
            drop_feat_p_1=trial.suggest_float('drop_feat_p_1', 0.0, 0.5),
            drop_edge_p_2=trial.suggest_float('drop_edge_p_2', 0.0, 0.5),
            drop_feat_p_2=trial.suggest_float('drop_feat_p_2', 0.0, 0.5),
            ppr_alpha=trial.suggest_float('ppr_alpha', 0.05, 0.3),
            ppr_hops=trial.suggest_categorical('ppr_hops', [3, 4, 5, 6, 8]),
            knn_k=trial.suggest_categorical('knn_k', [5, 10, 15, 20]),
            coassign_floor_mult=trial.suggest_float('coassign_floor_mult', 1.0, 3.0),
            push_top_m=push_top_m, push_eps=push_eps, knn_chunk_size=knn_chunk_size,
            silhouette_sample=silhouette_sample,
        )
        base_ep1, base_ep2 = 1000, 500  # nominal full budget before epoch_frac scaling
        hp['epochs_p1'] = max(30, int(base_ep1 * epoch_frac))
        hp['epochs_p2'] = max(30, int(base_ep2 * epoch_frac))
        return run_trial(data, n_clusters, hp, trial=trial, seed=seed)
    return objective


def run_hpo_for_dataset(
    dataset_name,
    n_trials=20,              # lower than the GPU search -- CPU budget is tighter
    epoch_frac=0.3,           # fraction of nominal 1000/500 epoch budget used per trial
    push_top_m=32,            # smaller for pubmed/computers if trials are too slow
    push_eps=1e-4,
    knn_chunk_size=1024,      # smaller than the GPU default -- CPU memory bandwidth is the limit
    silhouette_sample=500,
    n_startup_trials=6,
    seed=0,
    num_threads=None,         # set e.g. os.cpu_count() to use all cores
    timeout=None,             # seconds; None = run until n_trials complete
    storage_dir='./optuna_studies',
):
    if num_threads is not None:
        torch.set_num_threads(num_threads)

    os.makedirs(storage_dir, exist_ok=True)
    data = load_dataset(dataset_name)
    n_clusters = int(data.num_classes)

    sampler = TPESampler(seed=seed, n_startup_trials=n_startup_trials)
    pruner = MedianPruner(n_warmup_steps=1, n_startup_trials=n_startup_trials)
    storage = f'sqlite:///{storage_dir}/{dataset_name}_cpu_hpo.db'

    study = optuna.create_study(
        direction='maximize', sampler=sampler, pruner=pruner,
        study_name=f'{dataset_name}_cpu_hpo', storage=storage, load_if_exists=True,
    )
    study.optimize(
        make_objective(data, n_clusters, epoch_frac, push_top_m, push_eps,
                        knn_chunk_size, silhouette_sample, seed),
        n_trials=n_trials, timeout=timeout, gc_after_trial=True,
    )

    out_path = os.path.join(storage_dir, f'best_{dataset_name}.json')
    with open(out_path, 'w') as f:
        json.dump(dict(best_params=study.best_params, best_value=study.best_value), f, indent=2)
    print(f'[{dataset_name}] best value: {study.best_value:.4f}  -> saved to {out_path}')
    return study


# ============================================================
# USAGE -- run smallest first as a timing sanity check, e.g.:
#
#   study = run_hpo_for_dataset('citeseer', n_trials=5, epoch_frac=0.2)
#   # check wall-clock time for 5 trials, then decide full n_trials/epoch_frac
#
# Recommended order (smallest to largest):
#   run_hpo_for_dataset('citeseer',  n_trials=20, epoch_frac=0.3)
#   run_hpo_for_dataset('photo',     n_trials=20, epoch_frac=0.3)
#   run_hpo_for_dataset('computers', n_trials=15, epoch_frac=0.25, push_top_m=24)
#   run_hpo_for_dataset('pubmed',    n_trials=15, epoch_frac=0.2,  push_top_m=24, knn_chunk_size=512)
# ============================================================
if __name__ == '__main__':
    run_hpo_for_dataset('cora',  n_trials=20, epoch_frac=0.3)
    run_hpo_for_dataset('physics',    n_trials=15, epoch_frac=0.3,  push_top_m=24, knn_chunk_size=512)
    run_hpo_for_dataset('cs',    n_trials=15, epoch_frac=0.3,  push_top_m=24, knn_chunk_size=512)
