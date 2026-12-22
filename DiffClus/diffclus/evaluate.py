"""Clustering evaluation: Hungarian-matched ACC, NMI, ARI, F1.

Ground-truth labels are touched ONLY here -- never during training, never
for checkpoint selection or early stopping.
"""

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score, f1_score
from scipy.optimize import linear_sum_assignment


def cluster_acc(y_true, y_pred):
    y_true = y_true.astype(np.int64)
    y_pred = y_pred.astype(np.int64)
    D = max(y_pred.max(), y_true.max()) + 1
    w = np.zeros((D, D), dtype=np.int64)
    for i in range(y_pred.size):
        w[y_pred[i], y_true[i]] += 1
    row_ind, col_ind = linear_sum_assignment(-w)
    mapping = {r: c for r, c in zip(row_ind, col_ind)}
    y_pred_mapped = np.array([mapping[p] for p in y_pred])
    return (y_pred_mapped == y_true).sum() / y_pred.size, y_pred_mapped


def evaluate_clustering(embeddings, labels, n_clusters, seed):
    """Returns (metrics_dict, predicted_labels)."""
    Z = F.normalize(embeddings, dim=1).detach().cpu().numpy()
    y_true = labels.cpu().numpy() if isinstance(labels, torch.Tensor) else labels
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed)
    y_pred = km.fit_predict(Z)
    return _metrics(y_true, y_pred)


def _metrics(y_true, y_pred):
    acc, y_pred_mapped = cluster_acc(y_true, y_pred)
    nmi = normalized_mutual_info_score(y_true, y_pred, average_method="arithmetic")
    ari = adjusted_rand_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred_mapped, average="macro")
    return dict(acc=acc, nmi=nmi, ari=ari, f1=f1), y_pred_mapped


def evaluate_transfer(train_embeddings, embeddings, labels, n_clusters, seed):
    """K-means is fitted on the embeddings of the graph the model was trained on, and only
    predicts on `embeddings` (another graph, same encoder). Returns the same as evaluate_clustering."""
    Z_train = F.normalize(train_embeddings, dim=1).detach().cpu().numpy()
    Z = F.normalize(embeddings, dim=1).detach().cpu().numpy()
    y_true = labels.cpu().numpy() if isinstance(labels, torch.Tensor) else labels
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed).fit(Z_train)
    return _metrics(y_true, km.predict(Z))
