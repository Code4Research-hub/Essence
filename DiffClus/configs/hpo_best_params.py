"""HPO-tuned hyperparameters, individually confirmed for the seven paper datasets,
plus UNTUNED defaults for the five large graphs (see UNTUNED_PARAMS below).

NOTE: 'physics' and 'pubmed' share identical momentum, drop_edge_p_2,
drop_feat_p_2, and coassign_floor_mult values. This was flagged during
development as worth double-checking (an unlikely coincidence for four
independently-searched values) but was never confirmed as a copy-paste
artifact vs. a genuine tie -- verify before treating these as final.
"""

HPO_BEST_PARAMS = {
    "cora": dict(
        hidden_dim=512, lr_p1=0.00010564020657459403, lr_p2=0.004830830525591457,
        temp=0.20923927709150553, neighbor_weight=0.6067148441632784,
        momentum=0.9752406960792864, drop_edge_p_1=0.28145659785192695,
        drop_feat_p_1=0.2517349565358249, drop_edge_p_2=0.22307472965526692,
        drop_feat_p_2=0.38302425860393835, ppr_alpha=0.18905976788846715,
        ppr_hops=5, knn_k=20, coassign_floor_mult=2.055560723210866,
    ),
    "citeseer": dict(
        hidden_dim=256, lr_p1=0.0005455820600851754, lr_p2=0.004633525096129369,
        temp=0.29491785175799873, neighbor_weight=0.5922179811742401,
        momentum=0.9314983171487523, drop_edge_p_1=0.44217995759852746,
        drop_feat_p_1=0.4213520869688244, drop_edge_p_2=0.30667749743431966,
        drop_feat_p_2=0.3878977043977138, ppr_alpha=0.21909529899599545,
        ppr_hops=8, knn_k=10, coassign_floor_mult=1.1673159761108423,
    ),
    "pubmed": dict(
        hidden_dim=128, lr_p1=0.0005769623783375012, lr_p2=0.0026897971787936737,
        temp=0.2927625349271754, neighbor_weight=0.22943692868612992,
        momentum=0.9760864740078257, drop_edge_p_1=0.26511860118064773,
        drop_feat_p_1=0.4244109411943897, drop_edge_p_2=0.4339652757750252,
        drop_feat_p_2=0.26032865554883583, ppr_alpha=0.24640654947858945,
        ppr_hops=5, knn_k=20, coassign_floor_mult=1.8854778456136487,
    ),
    "photo": dict(
        hidden_dim=128, lr_p1=0.0016102719358625976, lr_p2=0.004975281737732738,
        temp=0.4233902036099618, neighbor_weight=0.12312675384469912,
        momentum=0.9806115404178773, drop_edge_p_1=0.28351317746799076,
        drop_feat_p_1=0.4952450724611891, drop_edge_p_2=0.4120775349634508,
        drop_feat_p_2=0.2990180930111667, ppr_alpha=0.2701820709260303,
        ppr_hops=6, knn_k=5, coassign_floor_mult=2.0904776465056316,
    ),
    "computers": dict(
        hidden_dim=128, lr_p1=0.0004647978298087397, lr_p2=0.0024403342040650597,
        temp=0.3110682839450251, neighbor_weight=0.23834202118179199,
        momentum=0.9406928922416826, drop_edge_p_1=0.1716869974096998,
        drop_feat_p_1=0.3035769325780754, drop_edge_p_2=0.49255140004859727,
        drop_feat_p_2=0.19402550201143226, ppr_alpha=0.23456764244969378,
        ppr_hops=5, knn_k=20, coassign_floor_mult=1.5254662319834478,
    ),
    "cs": dict(
        hidden_dim=128, lr_p1=0.0003117428044817308, lr_p2=0.0018918229251578787,
        temp=0.28033440952576305, neighbor_weight=0.23796217293753008,
        momentum=0.9362170677812377, drop_edge_p_1=0.18962050792936241,
        drop_feat_p_1=0.3181199906443602, drop_edge_p_2=0.49279844820382507,
        drop_feat_p_2=0.20526602972205688, ppr_alpha=0.23874287334920066,
        ppr_hops=5, knn_k=20, coassign_floor_mult=1.5834726074942846,
    ),
    "physics": dict(
        hidden_dim=128, lr_p1=0.00023391730577951007, lr_p2=0.002480663755878373,
        temp=0.2649855259596471, neighbor_weight=0.22920796707757077,
        momentum=0.9760864740078257, drop_edge_p_1=0.254022893469129,
        drop_feat_p_1=0.29049061878893906, drop_edge_p_2=0.4339652757750252,
        drop_feat_p_2=0.0824952296253593, ppr_alpha=0.2488555693002032,
        ppr_hops=5, knn_k=20, coassign_floor_mult=1.8854778456136487,
    ),
}


# ---- Datasets that have NOT been tuned yet ----
# Placeholder values: the per-parameter median of the seven tuned configurations above.
# To tune one, run experiments/hyperparameter_search.py on it and move its entry, with the
# values found, into HPO_BEST_PARAMS.
UNTUNED_DATASETS = ("flickr", "ogbn-arxiv", "reddit", "ogbn-products", "mag240m")


def _median_params():
    tuned = list(HPO_BEST_PARAMS.values())      # 7 entries, so every median is a tuned value
    return {k: sorted(p[k] for p in tuned)[len(tuned) // 2] for k in tuned[0]}


UNTUNED_PARAMS = {name: _median_params() for name in UNTUNED_DATASETS if name not in HPO_BEST_PARAMS}


def get_params(name):
    """Returns (hyperparameters, tuned): tuned is False for the placeholder values."""
    if name in HPO_BEST_PARAMS:
        return dict(HPO_BEST_PARAMS[name]), True
    return dict(UNTUNED_PARAMS[name]), False
