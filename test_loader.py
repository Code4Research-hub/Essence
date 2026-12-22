"""Fast loader vs BONSAI's LIL path (scipy part), and MAG240M converter on a mock OGB-LSC object."""
import json, tempfile, numpy as np, scipy.sparse as sp
from pathlib import Path
import fast_saint_loader as fl, prepare_datasets as pdz

rng = np.random.default_rng(0)

# ---- 1) _norm_adj == BONSAI's lil path (incl. a pre-existing diagonal entry and an isolated node)
n = 400
r, c = rng.integers(0, n-5, 1500), rng.integers(0, n-5, 1500)
A = sp.coo_matrix((np.ones(3000), (np.r_[r, c], np.r_[c, r])), shape=(n, n)).tocsr(); A.data[:] = 1; A.setdiag(1); A = A.astype(np.float32)
adj = A.tolil(); adj = adj + sp.eye(adj.shape[0])
rowsum = np.array(adj.sum(1)); r_inv = np.power(rowsum, -1/2).flatten(); r_inv[np.isinf(r_inv)] = 0.0
D = sp.diags(r_inv); ref = D.dot(adj); ref = ref.dot(D); ref = ref.tocoo().astype(np.float32)
new = fl._norm_adj(A)
same = np.array_equal(ref.row, new.row) and np.array_equal(ref.col, new.col) and np.allclose(ref.data, new.data, atol=1e-7)
print("[loader] normalised adjacency identical to BONSAI's LIL path (row-major order, values):", same)

# ---- 2) mock MAG240M -> GraphSAINT layout -> fast loader arrays
class Mock:
    def __init__(s, tmp, N=30000, d=24, E=300000, C=9, lab_frac=0.08):
        s.num_papers = N
        s.paper_feat = np.lib.format.open_memmap(tmp / "f.npy", mode="w+", dtype=np.float16, shape=(N, d))
        s.paper_feat[:] = rng.standard_normal((N, d)).astype(np.float16)
        lab = np.full(N, np.nan, np.float32)
        s.L = np.sort(rng.choice(N, int(lab_frac*N), replace=False)); lab[s.L] = rng.integers(0, C, len(s.L))
        s.paper_label = lab
        # make labeled papers cite each other a bit more so the induced subgraph is non-trivial
        a = np.r_[rng.integers(0, N, E), rng.choice(s.L, 40000)]; b = np.r_[rng.integers(0, N, E), rng.choice(s.L, 40000)]
        np.save(tmp / "e.npy", np.stack([a, b]).astype(np.int64)); s._ei = np.load(tmp / "e.npy", mmap_mode="r")
        perm = rng.permutation(s.L); k = int(0.8*len(perm))
        s._split = {"train": perm[:k], "valid": perm[k:], "test-dev": np.array([], dtype=np.int64)}
    def edge_index(s, *_): return s._ei
    def get_idx_split(s): return s._split

with tempfile.TemporaryDirectory() as t:
    t = Path(t); ds = Mock(t); out = t / "out"
    pdz.mag_to_saint(ds, out, edge_chunk=100_000, feat_chunk=500)
    info = pdz.verify(out, "mag240m")
    adj2, feats, ys, (tr, va, te) = fl.load_arrays("mag240m", str(out))
    S = ds.L
    ok_feat = np.allclose(feats, ds.paper_feat[S].astype(np.float32))
    ok_lab = np.array_equal(ys, ds.paper_label[S].astype(np.int64))
    # brute-force induced + symmetrised adjacency
    pos = {int(v): i for i, v in enumerate(S)}
    e = np.asarray(ds._ei); keep = np.isin(e[0], S) & np.isin(e[1], S)
    ref = sp.coo_matrix((np.ones(keep.sum()), ([pos[int(x)] for x in e[0][keep]], [pos[int(x)] for x in e[1][keep]])), shape=(len(S), len(S))).tocsr()
    ref = ref + ref.T; ref.setdiag(0); ref.eliminate_zeros(); ref.data[:] = 1
    ok_adj = (ref != adj2).nnz == 0
    sym = (adj2 != adj2.T).nnz == 0
    print(f"[mag mock] features match: {ok_feat} | labels match: {ok_lab} | induced+symmetric adjacency matches brute force: {ok_adj} | symmetric: {sym} | no self loops: {adj2.diagonal().sum()==0}")
    print(f"           splits: train={tr.sum()} val={va.sum()} test={te.sum()} (sum={tr.sum()+va.sum()+te.sum()} / {len(S)})")
