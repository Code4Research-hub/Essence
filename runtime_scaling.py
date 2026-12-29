r"""Runtime scaling of Essence's distillation against graph size. Distillation only: no GNN is
trained, and neither BONSAI's repo nor torch is needed.

Put this file next to pipeline_ablation.py, run_distill_ablation.py, ensure_datasets.py and the
other Essence modules, then run e.g.

    python runtime_scaling.py --datasets ogbn-arxiv --root /tmp/datasets
    python runtime_scaling.py --datasets ogbn-products --frac_ratio 0.005 --repeats 1 --root /tmp/datasets
    python runtime_scaling.py --datasets ogbn-products --sizes 0.1,0.25,0.5,1,1.65 --frac_ratio 0.005 ...   # to 100M
    python runtime_scaling.py ... --resume                                # after an interruption
    python runtime_scaling.py --plot_only                                 # redo tables and figure

What is held fixed, so that only n and m change (the setting of the complexity theorem):
  * feature width: the PCA width is chosen once, on the full graph, then reused at every size
    (or --pca_dim). "auto" also decides only once whether PCA is used.
  * cluster cap: one value at every size (the usual rule min(512, n'/4) at the smallest size, or
    --max_clusters).
  * number of clusters: BIRCH's k depends on the insertion order. On ogbn-arxiv, with the same cap,
    one seed gives k = 242 and another k = 1, and the run takes 5 s or 1.5 s. The theorem holds k
    fixed, so each timed run uses the first selection seed with k >= --min_k_share * cap (default
    0.6), out of at most --max_tries. The seeds are screened before the timed run, by k only. The k
    of every screened seed is kept in runs.jsonl ("tried_k"). --min_k_share 0 switches this off.
  * connectors are off.

Budget modes (--budget_modes, default both):
  fixed   the same number of ints at every size (--frac_fixed of the full graph). The distilled graph
          keeps about the same size, so growth in time comes from n and m.
  ratio   --frac_ratio of each graph, the normal way of using the method. |S| grows with the graph.
          The default is 5%, because at 1% the smallest graph gets so few nodes that the cluster
          cap drops to 25 and BIRCH returns a single cluster.

Sizes (--sizes): a value f <= 1 is a subgraph with f*n nodes. Above 1, disjoint copies of the full
graph are added, the last one possibly partial (1.56 = the full graph plus a 56% subgraph). Copies
keep the degrees but repeat the structure, so sizes up to 1 are the stronger evidence.
Subgraphs (--sample):
  community  (default) union of whole communities found by label propagation. The average degree
             stays close to the full graph's, so n and m grow together.
  node       uniform random nodes. Keeps only about f^2 of the edges, so m grows much faster than
             n and a slope against n + m is hard to interpret. For comparison only.

Every size is run --repeats times with different seeds (subgraph and selection). The sizes are
interleaved, and one discarded warm-up run per dataset absorbs Numba's compilation. BLAS uses one
thread by default (--threads), because multi-threading speeds up large inputs more than small ones.

Outputs in --out (default results_scaling/):
  runs.jsonl            one line per run, with the time of every stage and the peak memory
  summary.csv           medians per size
  slopes.csv            log-log slopes with 95% confidence intervals, per stage
  scaling_<dataset>.png the figure
"""
from __future__ import annotations

import os
import sys


def _threads(argv) -> str:
    for i, a in enumerate(argv):
        if a == "--threads" and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith("--threads="):
            return a.split("=", 1)[1]
    return "1"


if _threads(sys.argv) != "0":                             # must be set before numpy is imported
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_v] = _threads(sys.argv)

import argparse
import contextlib
import gc
import io
import json
import platform
import tempfile
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from numba import njit
from scipy import stats

import pipeline_ablation as pa
from budget import FULL_DTYPE, estimate_node_budget, max_clusters_rule, node_costs, size
from ensure_datasets import ensure_dataset
from fast_saint_loader import load_arrays
from feature_reduce import fit_reducer
from ranking import clean_adj
from run_distill import get_splits
from run_distill_ablation import RUNNER_DEFAULTS

DATASETS = ("ogbn-arxiv", "flickr", "reddit", "ogbn-products")
LARGE = ("ogbn-products",)

# pipeline step -> stage of the paper's cost table. "assemble" is the output step.
STAGES = {"Feature reduction": ("reduce",), "Propagation": ("wl",), "Clustering": ("birch", "cluster"),
          "Mass and quotas": ("mass+quota",), "Coreness and ranking": ("rank",),
          "Trees and ledger": ("select",), "Setup and assembly": ("setup", "assemble")}


# ------------------------------------------------------------------ graphs of growing size
@njit(cache=True)
def _label_propagation(indptr, indices, order, cap, sweeps):
    r"""Asynchronous label propagation; a community stops accepting nodes at `cap` members."""
    n = indptr.shape[0] - 1
    lab = np.arange(n)
    members = np.ones(n, np.int64)
    cnt = np.zeros(n, np.int64)
    for _ in range(sweeps):
        for v in order:
            old = lab[v]
            for j in range(indptr[v], indptr[v + 1]):
                cnt[lab[indices[j]]] += 1
            best = old
            top = cnt[old]
            for j in range(indptr[v], indptr[v + 1]):
                c = lab[indices[j]]
                if cnt[c] > top and members[c] < cap:
                    top = cnt[c]
                    best = c
            for j in range(indptr[v], indptr[v + 1]):
                cnt[lab[indices[j]]] = 0
            if best != old:
                members[old] -= 1
                members[best] += 1
                lab[v] = best
    return lab


def _disjoint_union(mats) -> sp.csr_matrix:
    r"""Block-diagonal CSR, filled in place (scipy's block_diag goes through COO and needs far more memory)."""
    n, nnz = sum(a.shape[0] for a in mats), sum(a.nnz for a in mats)
    dt = np.int32 if max(n, nnz) < 2**31 - 1 else np.int64
    indptr, indices = np.zeros(n + 1, dt), np.empty(nnz, dt)
    i = e = 0
    for a in mats:
        indptr[i + 1:i + a.shape[0] + 1] = a.indptr[1:].astype(dt) + dt(e)
        indices[e:e + a.nnz] = a.indices
        indices[e:e + a.nnz] += dt(i)
        i, e = i + a.shape[0], e + a.nnz
    return sp.csr_matrix((np.ones(nnz, np.float32), indices, indptr), shape=(n, n))


def _scale(x, mu, sd, chunk: int = 200_000) -> np.ndarray:
    out = np.empty(x.shape, np.float32)                   # by chunks: no float64 copy of the features
    for i in range(0, len(x), chunk):
        out[i:i + chunk] = (x[i:i + chunk] - mu) / sd
    return out


class GraphFamily:
    r"""Graphs of any relative size built from one dataset (features unscaled, A clean and symmetric)."""

    def __init__(self, name: str, root: str, sample: str):
        self.on_disk = name in LARGE
        if self.on_disk:                                  # stored symmetric: skip the transpose and labels
            self.x = np.load(f"{root}/{name}/feats.npy", mmap_mode="r")
            train = np.asarray(json.loads(Path(f"{root}/{name}/role.json").read_text())["tr"])
            self.A = self._to_disk(clean_adj(sp.load_npz(f"{root}/{name}/adj_full.npz")))
        else:
            adj, self.x, _, (train, _, _) = load_arrays(name, root)
            adj = clean_adj(adj)
            self.A = clean_adj(adj.maximum(adj.T))
        self.n = self.A.shape[0]
        self.sample = sample
        mu, sd = self.x[train].mean(0, dtype=np.float64), self.x[train].std(0, dtype=np.float64)
        sd[sd == 0] = 1.0
        # BONSAI's StandardScaler (fitted on the dataset's own training nodes), applied in the reduce step
        self.scaler = lambda x: _scale(x, mu, sd)
        if sample == "community":
            order = np.random.default_rng(0).permutation(self.n)
            lab = _label_propagation(self.A.indptr, self.A.indices, order, max(1, self.n // 20), 10)
            self.community = np.unique(lab, return_inverse=True)[1]

    def _to_disk(self, A):
        r"""The same matrix backed by temporary files, so the source graph takes no memory of its own
        while a larger or smaller graph is being timed. get() always returns arrays in memory."""
        self._tmp = tempfile.TemporaryDirectory(prefix="runtime_scaling-")
        arrays = []
        for k in ("data", "indices", "indptr"):
            np.save(f"{self._tmp.name}/{k}.npy", getattr(A, k))
            arrays.append(np.load(f"{self._tmp.name}/{k}.npy", mmap_mode="r"))
        return sp.csr_matrix(tuple(arrays), shape=A.shape, copy=False)

    def get(self, f: float, seed: int):
        r"""(x, A) at relative size f."""
        if f > 1:
            parts = [(self.x, self.A)] * int(f)
            if f > int(f):
                parts.append(self.get(f - int(f), seed))
            return np.concatenate([p[0] for p in parts]), _disjoint_union([p[1] for p in parts])
        if f == 1:
            return (np.array(self.x), self.A.copy()) if self.on_disk else (self.x, self.A)
        rng = np.random.default_rng(1000 + seed)
        if self.sample == "node":
            order = rng.permutation(self.n)
        else:                                             # whole communities, in random order
            order = np.argsort(rng.permutation(self.community.max() + 1)[self.community], kind="stable")
        keep = np.sort(order[:int(round(f * self.n))])
        return self.x[keep], self.A[keep][:, keep].tocsr()


# ------------------------------------------------------------------ one timed run
class _CountingBuilder(pa.PPRTreeBuilder):
    r"""Counts the trees grown (R in the theorem), including the ones that did not fit."""
    grown = 0

    def build(self, *a, **k):
        type(self).grown += 1
        return super().build(*a, **k)


def _reset_peak() -> None:
    r"""Restart the kernel's peak-memory counter (Linux). Where that is not allowed, the peak is the
    largest so far in the process."""
    with contextlib.suppress(OSError):
        Path("/proc/self/clear_refs").write_text("5")


def _peak_gb() -> float:
    try:
        line = next(q for q in Path("/proc/self/status").read_text().splitlines() if q.startswith("VmHWM"))
        return int(line.split()[1]) / 1e6
    except (OSError, StopIteration):
        return pa._rss_gb()


def screen_seeds(x, A, dataset, cfg, prescale, seeds, min_k):
    r"""First seed whose BIRCH clustering has k >= min_k (else the one with the largest k), and the k of
    every seed tried. Same calls as steps 0-2 of pa.distill, not timed."""
    pool = np.asarray(get_splits(x.shape[0])["train"])
    xs = pa.reduce_step(x, cfg, node_costs(x, dataset), pool, prescale)[0]
    z = pa.wl_aggregate(xs, A, h=cfg.h, norm=cfg.norm)[pool]
    del xs
    tried = {}
    for seed in seeds:
        kmax = int(max(2, min(cfg.max_clusters, len(pool) // 2)))
        tried[seed] = pa.birch_cluster(z, max_clusters=kmax, branching=cfg.branching, seed=seed,
                                       stats=cfg.stats, n0=cfg.n0).k
        if tried[seed] >= min_k:
            break
    return max(tried, key=tried.get), tried


def timed_run(x, A, dataset, target, cfg, prescale) -> dict:
    n, d = x.shape
    m_dir = int(A.nnz)
    frac = (target + 0.5) / (size(n, m_dir, d, FULL_DTYPE[dataset]) / 2)     # +0.5: safe against int()
    _CountingBuilder.grown = 0
    pa.PPRTreeBuilder = _CountingBuilder
    gc.collect()
    _reset_peak()
    with contextlib.redirect_stdout(io.StringIO()):       # assemble() prints
        rep = pa.distill(x, A, get_splits(n)["train"], dataset, frac, m_dir, cfg=cfg, verbose=False,
                         prescale=prescale)["report"]
    t = rep["time_s"]
    stages = {s: sum(t.get(k, 0.0) for k in keys) for s, keys in STAGES.items()}
    assert abs(sum(stages.values()) - rep["time_total_s"]) < 1e-6, t
    return {"n": n, "m": m_dir // 2, "size": n + m_dir // 2, "avg_degree": m_dir / n,
            "max_degree": int(np.diff(A.indptr).max()), "target_ints": rep["target_ints"],
            "ints": rep["ints"], "target_ge_whole": rep["target_ge_whole"], "n_selected": rep["n_selected"],
            "n_roots": rep["n_roots"], "trees_grown": _CountingBuilder.grown, "k_clusters": rep["k_clusters"],
            "max_clusters": cfg.max_clusters, "reduction": rep["reduction_note"],
            "peak_rss_gb": _peak_gb(), "total_s": rep["time_total_s"], "stages_s": stages}


# ------------------------------------------------------------------ the experiment
def dense_ints(fam: GraphFamily, f: float, dataset: str, m: int) -> float:
    n = fam.n * f if f > 1 else round(f * fam.n)
    return size(int(n), m, fam.x.shape[1], FULL_DTYPE[dataset]) / 2


def run_dataset(args, dataset: str, sizes, log: Path) -> None:
    ensure_dataset(dataset, args.root)
    fam = GraphFamily(dataset, args.root, args.sample)
    d = fam.x.shape[1]
    print(f"== {dataset}: {fam.n:,} nodes, {fam.A.nnz // 2:,} undirected edges, {d} features")

    base = {k: v for k, v in RUNNER_DEFAULTS.items() if k != "seed"}
    base.update(budget="bonsai", connect=False, h_tree=args.h_tree, k_ppr=args.k_ppr)
    raw_cost = float(node_costs(fam.x, dataset).mean())
    node_cost, overhead = raw_cost, 0
    base["reduce"] = "none"
    if args.reduce != "none":                             # decide once, on the full graph
        red = fit_reducer(fam.scaler(fam.x), "pca", dim=args.pca_dim, energy=base["pca_energy"],
                          max_dim=base["pca_max_dim"])
        if args.reduce == "pca" or red.node_cost() < raw_cost:
            base.update(reduce="pca", pca_dim=red.d_out)
            node_cost, overhead = red.node_cost(), red.storage_ints()
    print(f"   feature width at every size: {base['pca_dim'] or d} ({'PCA' if base['reduce'] == 'pca' else 'raw'})")

    full_budget = int(args.frac_fixed * dense_ints(fam, 1, dataset, fam.A.nnz))
    plans = {}
    for mode in args.budget_modes:
        x0, A0 = fam.get(min(sizes), 0)
        t0 = full_budget if mode == "fixed" else int(args.frac_ratio * dense_ints(fam, min(sizes), dataset, A0.nnz))
        nodes0 = estimate_node_budget(max(t0 - overhead, 0), np.full(len(x0), node_cost))
        if t0 - overhead < 8 * node_cost:
            sys.exit(f"{dataset}, {mode} budget: at size {min(sizes)} the budget is {t0} ints, of which the PCA "
                     f"transform takes {overhead}. Raise --frac_{mode}, lower --pca_dim or start from a larger size.")
        plans[mode] = args.max_clusters or max_clusters_rule(nodes0)
        print(f"   {mode} budget: cluster cap {plans[mode]} at every size")

    def one(f, mode, rep, screen=True):
        x, A = fam.get(f, rep)
        target = full_budget if mode == "fixed" else int(args.frac_ratio * dense_ints(fam, f, dataset, A.nnz))
        cfg = pa.AblConfig(**base, seed=rep)
        cfg.max_clusters = plans[mode]
        tried = {}
        if screen and args.min_k_share > 0:
            seeds = [rep + i * args.repeats for i in range(args.max_tries)]
            cfg.seed, tried = screen_seeds(x, A, dataset, cfg, fam.scaler, seeds, args.min_k_share * plans[mode])
        r = timed_run(x, A, dataset, target, cfg, fam.scaler)
        assert not tried or r["k_clusters"] == tried[cfg.seed], (r["k_clusters"], tried)
        return {"seed": cfg.seed, "tried_k": tried, **r}

    settings = lambda mode: {"frac": args.frac_fixed if mode == "fixed" else args.frac_ratio, "sample": args.sample,
                             "width": base["pca_dim"] or d, "threads": args.threads, "max_clusters": plans[mode]}
    done = set()
    for r in (json.loads(q) for q in log.open()) if log.exists() else ():
        if r["dataset"] == dataset and r["budget_mode"] in plans:
            old = {k: r[k] for k in settings(r["budget_mode"])}
            if old != settings(r["budget_mode"]):         # never mix two experiments in one fit
                sys.exit(f"{log} was made with other settings: {old} instead of {settings(r['budget_mode'])}")
            done.add((r["repeat"], r["f"], r["budget_mode"]))
    if done:
        print(f"   {len(done)} runs already in {log}")
    print("   warm-up run (discarded)", flush=True)
    one(min(sizes), args.budget_modes[0], 0, screen=False)
    for rep in range(args.repeats):
        for f in sizes:
            for mode in args.budget_modes:
                if (rep, f, mode) in done:
                    continue
                r = one(f, mode, rep)
                r = {"dataset": dataset, "budget_mode": mode, "f": f, "repeat": rep,
                     **settings(mode), "cpu": platform.processor() or platform.machine(), **r}
                with log.open("a") as fh:
                    fh.write(json.dumps(r) + "\n")
                print(f"   rep {rep}  size {f:<5g} {mode:<5}  n {r['n']:>9,}  m {r['m']:>11,}  "
                      f"|S| {r['n_selected']:>6,}  R {r['trees_grown']:>7,}  k {r['k_clusters']:>3} "
                      f"(seed {len(r['tried_k']) or 1})  {r['total_s']:8.2f} s  {r['peak_rss_gb']:5.1f} GB", flush=True)
                if r["k_clusters"] < args.min_k_share * plans[mode]:
                    print(f"   WARNING: none of {len(r['tried_k'])} seeds reached k >= {args.min_k_share:g} * cap")
                if r["target_ge_whole"]:
                    print("   WARNING: the budget is not smaller than this graph; use a smaller --frac_fixed "
                          "or --frac_ratio")


# ------------------------------------------------------------------ summary
def loglog_slope(x, t):
    r"""Slope of log t on log x with its 95% confidence interval, and R^2."""
    x, t = np.asarray(x, float), np.asarray(t, float)
    if len(x) < 3 or np.ptp(x) == 0 or (t <= 0).any():
        return (float("nan"),) * 4
    r = stats.linregress(np.log(x), np.log(t))
    h = stats.t.ppf(0.975, len(x) - 2) * r.stderr
    return r.slope, r.slope - h, r.slope + h, r.rvalue ** 2


def summarize(out: Path) -> None:
    runs = [json.loads(s) for s in (out / "runs.jsonl").open()]
    summary, slopes = [], []
    for ds in dict.fromkeys(r["dataset"] for r in runs):
        by_mode = {}
        for mode in dict.fromkeys(r["budget_mode"] for r in runs if r["dataset"] == ds):
            rs = [r for r in runs if r["dataset"] == ds and r["budget_mode"] == mode]
            pts = []
            for f in sorted({r["f"] for r in rs}):
                g = [r for r in rs if r["f"] == f]
                med = lambda key: float(np.median([key(r) for r in g]))
                p = {"dataset": ds, "budget_mode": mode, "size": f, "runs": len(g),
                     **{k: med(lambda r: r[k]) for k in ("n", "m", "avg_degree", "max_degree", "n_selected",
                                                         "trees_grown", "k_clusters", "peak_rss_gb", "total_s")},
                     "min_s": min(r["total_s"] for r in g), "max_s": max(r["total_s"] for r in g),
                     **{s: med(lambda r: r["stages_s"][s]) for s in STAGES}}
                pts.append(p)
            summary += pts
            by_mode[mode] = (rs, pts)
            print(f"\n{ds}, {mode} budget: log-log slope [95% CI]")
            print("   clusters found, by size: " + ", ".join(f"{p['size']:g}: {p['k_clusters']:.0f}" for p in pts))
            low = sum(max(0, len(r["tried_k"]) - 1) for r in rs)
            print(f"   runs: {len(rs)}; seeds skipped because BIRCH found too few clusters: {low}")
            print(f"   {'stage':<22}{'against n + m':>24}{'against n':>24}   share of time at the largest size")
            for s in ["Total", *STAGES]:
                y = [r["total_s"] if s == "Total" else r["stages_s"][s] for r in rs]
                a, b = loglog_slope([r["size"] for r in rs], y), loglog_slope([r["n"] for r in rs], y)
                share = 1.0 if s == "Total" else pts[-1][s] / pts[-1]["total_s"]
                slopes.append({"dataset": ds, "budget_mode": mode, "stage": s,
                               **{f"{k}_{v}": w for v, z in (("n_plus_m", a), ("n", b))
                                  for k, w in zip(("slope", "ci_low", "ci_high", "r2"), z)},
                               "share_at_largest": share})
                fmt = lambda z: f"{z[0]:.2f} [{z[1]:.2f}, {z[2]:.2f}]"
                print(f"   {s:<22}{fmt(a):>24}{fmt(b):>24}   {100 * share:5.1f}%")
        plot(ds, by_mode, out / f"scaling_{ds}.png")
    for name, rows in (("summary.csv", summary), ("slopes.csv", slopes)):
        with open(out / name, "w") as fh:
            fh.write(",".join(rows[0]) + "\n")
            for r in rows:
                fh.write(",".join(f"{v:.6g}" if isinstance(v, float) else str(v) for v in r.values()) + "\n")
    print(f"\nwritten to {out}/: runs.jsonl, summary.csv, slopes.csv, scaling_<dataset>.png")


def plot(ds: str, by_mode: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    plt.rcParams.update({"font.size": 8, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False})
    # every stage but "Setup and assembly" (1-3% of the time; it is in the tables)
    shown = {"Total": ("black", "o", 2.0), "Clustering": ("#0072B2", "s", 1.2),
             "Mass and quotas": ("#3A8FBF", "X", 1.2),
             "Feature reduction": ("#D55E00", "^", 1.2), "Propagation": ("#009E73", "D", 1.2),
             "Coreness and ranking": ("#8C5A83", "v", 1.2), "Trees and ledger": ("#8A6D00", "P", 1.2)}
    title = {"fixed": "Fixed budget", "ratio": "Budget proportional to the graph"}
    si = FuncFormatter(lambda v, _: f"{v / 1e6:g}M" if v >= 1e6 else f"{v / 1e3:g}k")
    fig, axes = plt.subplots(1, len(by_mode), figsize=(3.5 * len(by_mode) + 0.2, 3.4), sharey=True, squeeze=False,
                             layout="constrained")
    for ax, (mode, (rs, pts)) in zip(axes[0], by_mode.items()):
        xs = np.array([p["n"] + p["m"] for p in pts])
        for s, (c, mk, lw) in shown.items():
            key = "total_s" if s == "Total" else s
            ax.plot(xs, [p[key] for p in pts], color=c, marker=mk, ms=4, lw=lw, label=s)
        for r in rs:                                      # every single run behind the median
            ax.plot(r["size"], r["total_s"], ".", color="0.6", ms=3, zorder=1)
        ax.plot(xs, 1.3 * max(p["total_s"] / v for p, v in zip(pts, xs)) * xs, color="0.45", ls="--", lw=1, label="Slope 1 (linear)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ticks = [a * 10 ** e for e in range(3, 10) for a in (1, 2, 5)]
        ax.set_xticks([t for t in ticks if 0.8 * xs[0] <= t <= 1.2 * xs[-1]])
        ax.xaxis.set_major_formatter(si)
        ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_xlabel("Graph size, nodes + edges")
        ax.set_title(title[mode], loc="left")
        ax.margins(0.06)
    axes[0, 0].set_ylabel("Time (s)")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncols=4 if len(by_mode) > 1 else 2)
    fig.savefig(path, dpi=400)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    csv = lambda t: (lambda s: [t(v) for v in s.split(",") if v.strip()])
    ap.add_argument("--datasets", type=csv(str), default=["ogbn-arxiv"], help=f"comma list from {DATASETS}")
    ap.add_argument("--sizes", type=csv(float), default=[0.1, 0.18, 0.32, 0.56, 1.0],
                    help="comma list of sizes relative to the dataset; above 1 adds copies")
    ap.add_argument("--frac_fixed", type=float, default=0.005,
                    help="fixed budget, as a ratio of the FULL graph (BONSAI's budget formula)")
    ap.add_argument("--frac_ratio", type=float, default=0.05, help="ratio budget, as a ratio of EACH graph")
    ap.add_argument("--budget_modes", type=csv(str), default=["fixed", "ratio"])
    ap.add_argument("--sample", default="community", choices=["community", "node"])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--threads", type=int, default=1, help="BLAS threads; 0 = leave the system default")
    ap.add_argument("--reduce", default="auto", choices=["auto", "pca", "none"])
    ap.add_argument("--pca_dim", type=int, default=None, help="default: 95%% energy on the full graph")
    ap.add_argument("--max_clusters", type=int, default=None)
    ap.add_argument("--min_k_share", type=float, default=0.6, help="smallest k / cap for a run to count")
    ap.add_argument("--max_tries", type=int, default=12, help="selection seeds screened per run to reach it")
    ap.add_argument("--h_tree", type=int, default=RUNNER_DEFAULTS["h_tree"])
    ap.add_argument("--k_ppr", type=int, default=RUNNER_DEFAULTS["k_ppr"])
    ap.add_argument("--root", default="datasets")
    ap.add_argument("--out", default="results_scaling")
    ap.add_argument("--resume", action="store_true", help="keep the runs in --out and do only the missing ones")
    ap.add_argument("--plot_only", action="store_true", help="tables and figure from an existing runs.jsonl")
    args = ap.parse_args()
    for name in args.datasets:
        if name not in DATASETS:
            ap.error(f"unknown dataset {name!r}: choose from {', '.join(DATASETS)} (cora, citeseer and pubmed are "
                     "too small for a scaling test)")
    if args.repeats < 1 or args.max_tries < 1:
        ap.error("--repeats and --max_tries must be at least 1")
    if set(args.budget_modes) - {"fixed", "ratio"}:
        ap.error("--budget_modes takes fixed and/or ratio")
    sizes = sorted(set(args.sizes))
    if len(sizes) < 3 or sizes[0] <= 0:
        ap.error("--sizes needs at least three values above 0")

    out = Path(args.out)
    log = out / "runs.jsonl"
    if not args.plot_only:
        out.mkdir(parents=True, exist_ok=True)
        if log.exists() and not args.resume:
            ap.error(f"{log} already exists: choose another --out, or use --resume or --plot_only")
        for name in args.datasets:
            run_dataset(args, name, sizes, log)
    summarize(out)


if __name__ == "__main__":
    main()
