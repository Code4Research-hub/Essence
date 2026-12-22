r"""Compile every ablation / baseline result into one PDF of tables (independent of the runner).

    python compile_results.py                                  # reads results_ablation/results.jsonl
    python compile_results.py --results results_ablation --out ablation_tables.pdf
    python compile_results.py --results run1/results.jsonl,run2/results.jsonl   # several grids

It reads whatever has been run so far, so just re-run it after every new dataset or ratio.
New datasets, ratios, budgets, seeds, ablations and methods are picked up automatically, and nothing is hard-coded to
the current grid. If a cell was run more than once (same dataset, frac, budget, seed, ablation, method), the LAST
record wins. If no results.jsonl exists in a folder, the per-cell *.json files written by the runner are read.

PDF layout
  1. Overview: what was found (datasets, ratios, budgets, seeds, number of records).
  2. Summary per budget definition: one row per (dataset, ratio). Columns: ARBOR (full) and every baseline found.
  3. For every budget, dataset and ratio: one table per tier (Tier 1, 2, 3, then any other ablation names),
     each with the ARBOR `full` reference row on top. Columns:
       test acc   mean +- std over SELECTION seeds (each seed = mean of the GCN runs)
       Δ full     difference to the `full` row of the same table
       val acc    mean +- std over seeds (only if the runner was called with --log_val)
       seeds      number of selection seeds
       nodes / labelled / edges   mean size of the condensed graph
       ratio      realised size / whole graph (consistent accounting)
     The best test accuracy in a table is bold. The row with the best val acc gets a "†" (select on val, report test).
     With 1 seed the ± is the GCN-run std instead, marked "*".
     Infeasible cells (runner "error", e.g. a PCA transform larger than the budget) are shown as "infeasible".
Only matplotlib and numpy are needed.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
from collections import OrderedDict, defaultdict
from datetime import datetime

import numpy as np

TIERS = OrderedDict([
    ("Tier 1: baselines and core components", [
        "random", "degree", "pagerank", "random+trees", "degree+trees", "pagerank+trees",
        "no_trees", "trees_h1", "trees_h2", "cluster_single", "cluster_kmeans",
        "rank_random", "rank_feat_only", "graph_train"]),
    ("Tier 2: mass/quota, WL step, feature reduction, assembly", [
        "mass_hard", "mass_uniform", "no_floor", "norm_rw", "norm_sym", "wl_h0",
        "reduce_none", "reduce_pca", "reduce_rp", "pca_fit_train", "connect"]),
    ("Tier 3: sensitivity", [
        "wl_h2", "trees_k1", "trees_k3", "gamma_0.5", "floor_min5", "order_none", "rank_degree",
        "cluster_birch_l2", "stats_cf", "trees_s_aware", "pool_all", "kcore", "kcore+trees"]),
])
BASELINES = ["random", "degree", "pagerank", "kcore", "random+trees", "degree+trees", "pagerank+trees", "kcore+trees"]
KEY = ("dataset", "frac", "budget", "seed", "ablation", "method")
ROWS_PER_PAGE = 26


# ----------------------------------------------------------------------------- loading
def _files(spec: str):
    out = []
    for p in [s for s in spec.split(",") if s.strip()]:
        if os.path.isdir(p):
            j = os.path.join(p, "results.jsonl")
            if os.path.exists(j):
                out.append(("jsonl", j))
            else:
                out += [("json", f) for f in sorted(glob.glob(os.path.join(p, "*.json")))]
        elif p.endswith(".jsonl"):
            out.append(("jsonl", p))
        elif os.path.exists(p):
            out.append(("json", p))
    return out


def load(spec: str) -> list[dict]:
    recs = OrderedDict()
    bad = 0
    for kind, path in _files(spec):
        lines = open(path).read().splitlines() if kind == "jsonl" else [open(path).read()]
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                bad += 1                                   # e.g. a line cut off by a killed run
                continue
            if not all(k in r for k in KEY):
                bad += 1
                continue
            r["frac"] = float(r["frac"])
            k = tuple(r[k] for k in KEY)
            recs.pop(k, None)
            recs[k] = r                                    # last record wins
    if bad:
        print(f"warning: skipped {bad} unreadable/incomplete record(s)")
    return list(recs.values())


def row_name(r) -> str:
    m, a = r["method"], r["ablation"]
    if m == "ours":
        return a
    return m if a == "full" else f"{m} [{a}]"


# ----------------------------------------------------------------------------- aggregation
def _ms(vals):
    v = np.asarray([x for x in vals if x is not None and not (isinstance(x, float) and math.isnan(x))], float)
    if len(v) == 0:
        return None, None, 0
    return float(v.mean()), float(v.std()), len(v)


def aggregate(recs):
    r"""-> {(budget, dataset, frac): {row_name: stats}}"""
    groups = defaultdict(lambda: defaultdict(list))
    for r in recs:
        groups[(r["budget"], r["dataset"], r["frac"])][row_name(r)].append(r)
    out = {}
    for g, rows in groups.items():
        out[g] = {}
        for name, rs in rows.items():
            ok = [r for r in rs if "error" not in r]
            st = {"n": len(ok), "errors": len(rs) - len(ok), "error_msg": next((r["error"] for r in rs if "error" in r), "")}
            if ok:
                accs = [r.get("acc") for r in ok]
                st["acc"], st["acc_sd"], st["n_acc"] = _ms(accs)
                if st["n_acc"] == 1:                       # one selection seed: show GCN-run std
                    st["acc_sd"] = next((r.get("std") for r in ok if r.get("acc") is not None), None)
                    st["single"] = True
                st["val"], st["val_sd"], st["n_val"] = _ms([r.get("val_acc") for r in ok])
                for f in ("n_selected", "n_target_nodes", "n_edges", "realized_ratio_consistent"):
                    st[f] = _ms([r.get(f) for r in ok])[0]
                st["seeds"] = sorted({r["seed"] for r in ok})
            out[g][name] = st
    return out


# ----------------------------------------------------------------------------- formatting
def pct(x):
    return "–" if x is None else f"{100 * x:.2f}"


def pm(m, s, star=False):
    if m is None:
        return "–"
    t = f"{100 * m:.2f}"
    if s is not None:
        t += f" ± {100 * s:.2f}"
    return t + ("*" if star else "")


def num(x, nd=0):
    return "–" if x is None else f"{x:,.{nd}f}"


def tier_rows(stats: dict):
    r"""[(tier title, [row names])], every tier led by 'full'; unknown names go to 'Other'."""
    known = {n for names in TIERS.values() for n in names}
    # a baseline under an ablation ("random [graph_train]") goes right after that ablation's row
    combo = defaultdict(list)
    for n in sorted(stats):
        if n.endswith("]") and " [" in n and n.split(" [", 1)[1][:-1] in known:
            combo[n.split(" [", 1)[1][:-1]].append(n)
    known |= {n for v in combo.values() for n in v}
    out = []
    for title, names in TIERS.items():
        rows = []
        for n in names:
            rows += ([n] if n in stats else []) + combo.get(n, [])
        if rows:
            out.append((title, (["full"] if "full" in stats else []) + rows))
    other = sorted(n for n in stats if n not in known and n != "full")
    if other:
        out.append(("Other ablations / combinations", (["full"] if "full" in stats else []) + other))
    if not out and "full" in stats:
        out.append(("ARBOR", ["full"]))
    return out


def table_cells(stats: dict, names: list[str]):
    has_val = any(stats[n].get("n_val") for n in names if stats[n].get("n"))
    cols = ["ablation / method", "test acc", "Δ full"] + (["val acc"] if has_val else []) + \
           ["seeds", "nodes", "labelled", "edges", "ratio %"]
    ref = stats.get("full", {}).get("acc")
    feas = [n for n in names if stats[n].get("acc") is not None]
    best_t = max(feas, key=lambda n: stats[n]["acc"]) if feas else None
    vfeas = [n for n in feas if stats[n].get("val") is not None]
    best_v = max(vfeas, key=lambda n: stats[n]["val"]) if vfeas else None
    rows, bold = [], []
    for n in names:
        s = stats[n]
        label = n + (" †" if n == best_v else "")
        if not s.get("n"):
            rows.append([label, "infeasible"] + [""] * (len(cols) - 2))
            bold.append(False)
            continue
        d = "" if ref is None or s.get("acc") is None or n == "full" else f"{100 * (s['acc'] - ref):+.2f}"
        row = [label, pm(s.get("acc"), s.get("acc_sd"), s.get("single", False)), d]
        if has_val:
            row.append(pm(s.get("val"), s.get("val_sd") if (s.get("n_val") or 0) > 1 else None))
        row += [str(len(s["seeds"])), num(s["n_selected"]), num(s["n_target_nodes"]), num(s["n_edges"]),
                pct(s["realized_ratio_consistent"])]
        rows.append(row)
        bold.append(n == best_t)
    return cols, rows, bold


# ----------------------------------------------------------------------------- drawing
def draw_page(pdf, title, subtitle, cols, rows, bold=None, col_w=None, note=None):
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(11.69, 8.27))                    # A4 landscape
    fig.text(0.04, 0.95, title, fontsize=14, weight="bold", va="top")
    if subtitle:
        fig.text(0.04, 0.915, subtitle, fontsize=9.5, color="#444", va="top")
    ax = fig.add_axes([0.04, 0.08, 0.92, 0.80])
    ax.axis("off")
    if rows:
        h = min(0.8, 0.034 * (len(rows) + 1)) / 0.80
        tb = ax.table(cellText=rows, colLabels=cols, loc="upper left", cellLoc="center",
                      colLoc="center", colWidths=col_w, bbox=[0, 1 - h, 1, h])
        tb.auto_set_font_size(False)
        tb.set_fontsize(8.5)
        for (i, j), cell in tb.get_celld().items():
            cell.set_edgecolor("#bbbbbb")
            cell.set_linewidth(0.5)
            if i == 0:
                cell.set_facecolor("#e8e8e8")
                cell.set_text_props(weight="bold")
            elif i % 2 == 0:
                cell.set_facecolor("#f7f7f7")
            if j == 0 and i > 0:
                cell.set_text_props(ha="left")
                cell._loc = "left"
            if bold and i > 0 and bold[i - 1]:
                cell.set_text_props(weight="bold")
    if note:
        fig.text(0.04, 0.035, note, fontsize=7.5, color="#555", va="bottom", wrap=True)
    pdf.savefig(fig)
    plt.close(fig)


def _chunks(rows, bold):
    for i in range(0, max(len(rows), 1), ROWS_PER_PAGE):
        yield i // ROWS_PER_PAGE, rows[i:i + ROWS_PER_PAGE], (bold or [])[i:i + ROWS_PER_PAGE]


NOTE = ("test acc: mean ± std over selection seeds (each seed = mean of the GCN runs); * = one seed, ± is the GCN-run std. "
        "Bold = best test acc in the table; † = best val acc (choose on val, report test). Δ full = test acc minus ARBOR full. "
        "ratio = realised size / whole graph (consistent accounting).")


def frac_label(f):
    return f"{100 * f:g}%"


def compile_pdf(recs, out_path, source=""):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.backends.backend_pdf import PdfPages
    agg = aggregate(recs)
    budgets = sorted({g[0] for g in agg})
    datasets = sorted({g[1] for g in agg})
    with PdfPages(out_path) as pdf:
        # 1. overview
        ov = []
        for b in budgets:
            for d in datasets:
                fr = sorted({g[2] for g in agg if g[0] == b and g[1] == d})
                if not fr:
                    continue
                rs = [r for r in recs if r["budget"] == b and r["dataset"] == d]
                ov.append([b, d, ", ".join(frac_label(f) for f in fr),
                           ", ".join(map(str, sorted({r["seed"] for r in rs}))),
                           str(len({row_name(r) for r in rs})), str(len(rs)),
                           str(sum("error" in r for r in rs))])
        draw_page(pdf, "ARBOR ablation results",
                  f"{len(recs)} records from {source}   ·   compiled {datetime.now():%Y-%m-%d %H:%M}",
                  ["budget", "dataset", "ratios", "selection seeds", "rows (ablations+methods)", "records", "infeasible"],
                  ov, col_w=[0.11, 0.12, 0.27, 0.13, 0.15, 0.1, 0.12],
                  note="Re-run this script after new runs: everything in the results file(s) is picked up automatically.")
        # 2. summary per budget
        for b in budgets:
            keys = sorted([g for g in agg if g[0] == b], key=lambda g: (g[1], g[2]))
            bls = [m for m in BASELINES if any(m in agg[g] for g in keys)]
            cols = ["dataset", "ratio", "ARBOR (full)"] + bls
            rows, bold = [], []
            for g in keys:
                st = agg[g]
                vals = {n: st[n].get("acc") for n in ["full"] + bls if n in st}
                best = max((v for v in vals.values() if v is not None), default=None)
                cells = [g[1], frac_label(g[2])]
                for n in ["full"] + bls:
                    s = st.get(n)
                    if s is None:
                        cells.append("–")
                    elif not s.get("n"):
                        cells.append("infeasible")
                    else:
                        c = pm(s.get("acc"), s.get("acc_sd"), s.get("single", False))
                        cells.append(("▲ " if s.get("acc") == best and best is not None else "") + c)
                rows.append(cells)
                bold.append(False)
            w = [0.1, 0.06] + [0.84 / (len(cols) - 2)] * (len(cols) - 2)
            for p, rr, bb in _chunks(rows, bold):
                draw_page(pdf, f"Summary: ARBOR vs baselines, budget = {b}" + (f" (cont. {p + 1})" if p else ""),
                          "Test accuracy (%) at equal byte budget. ▲ = best in the row.", cols, rr, bb, col_w=w,
                          note=NOTE)
        # 3. detail tables
        for b in budgets:
            for d in datasets:
                for f in sorted({g[2] for g in agg if g[0] == b and g[1] == d}):
                    st = agg[(b, d, f)]
                    for title, names in tier_rows(st):
                        cols, rows, bold = table_cells(st, names)
                        w = [0.22, 0.13, 0.07] + ([0.13] if "val acc" in cols else []) + [0.06, 0.08, 0.08, 0.08, 0.08]
                        w = [x / sum(w) for x in w]
                        for p, rr, bb in _chunks(rows, bold):
                            draw_page(pdf, f"{d}  ·  ratio {frac_label(f)}  ·  budget {b}",
                                      title + (f" (cont. {p + 1})" if p else ""), cols, rr, bb, col_w=w, note=NOTE)
    return out_path


def write_csv(recs, path):
    r"""Same aggregates as the PDF, one line per (budget, dataset, frac, row) - handy for LaTeX."""
    agg = aggregate(recs)
    with open(path, "w") as f:
        f.write("budget,dataset,frac,row,n_seeds,test_mean,test_std,val_mean,val_std,nodes,labelled,edges,ratio,infeasible\n")
        for (b, d, fr), st in sorted(agg.items()):
            for n, s in st.items():
                g = lambda k: "" if s.get(k) is None else f"{s[k]:.6g}"
                f.write(",".join([b, d, f"{fr:g}", n, str(len(s.get("seeds", []))), g("acc"), g("acc_sd"),
                                  g("val"), g("val_sd"), g("n_selected"), g("n_target_nodes"), g("n_edges"),
                                  g("realized_ratio_consistent"), str(s["errors"])]) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results_ablation",
                    help="results folder or .jsonl file(s), comma separated (default results_ablation)")
    ap.add_argument("--out", default="ablation_tables.pdf")
    ap.add_argument("--csv", nargs="?", const="ablation_tables.csv", default=None,
                    help="also write the aggregated table as CSV (default name ablation_tables.csv)")
    args = ap.parse_args()
    recs = load(args.results)
    if not recs:
        raise SystemExit(f"no results found in {args.results}")
    compile_pdf(recs, args.out, source=args.results)
    if args.csv:
        write_csv(recs, args.csv)
    ds = sorted({(r["dataset"], r["frac"], r["budget"]) for r in recs})
    print(f"{len(recs)} records, {len(ds)} (dataset, ratio, budget) groups -> {args.out}")
    for d, f, b in ds:
        print(f"  {d:<14} {frac_label(f):>7}  {b}")


if __name__ == "__main__":
    main()
