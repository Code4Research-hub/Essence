r"""Download and prepare the large datasets on first use.

run_distill.py and run_distill_ablation.py call ensure_dataset(name, root) before loading. If
<root>/<name>/ already holds the four GraphSAINT files (adj_full.npz, feats.npy, class_map.json,
role.json), nothing is downloaded. Can also be run by hand:

    python ensure_datasets.py flickr ogbn-arxiv --root /tmp/datasets

    dataset         source                                             download
    flickr          GraphSAINT's files (DGL mirror, then Google Drive)  26 MB
    reddit          GraphSAINT's files (Google Drive)                   ~1.2 GB
    ogbn-arxiv      OGB, converted like GraphSAINT's ogbn_converter.py  ~80 MB
    ogbn-products   OGB, converted by prepare_products.py               ~1.4 GB
    cora/citeseer/pubmed   left to PyTorch Geometric, as before
    mag240m         not downloaded (167 GB): prepare it by hand

reddit has no fallback on purpose. DGL's reddit.zip and PyG's `Reddit` are a different, denser graph
(114.6M directed edges; GraphSAINT's has 23.2M), so results on it would not be comparable.

A dataset is built in a temporary folder next to its destination, checked against the published
node, edge, feature and class counts, and only then moved into place.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import scipy.sparse as sp

FILES = ("adj_full.npz", "feats.npy", "class_map.json", "role.json")
SELF_LOADING = ("cora", "citeseer", "pubmed")          # PyG's Planetoid downloads these

# stored adjacency entries, i.e. directed edges (ogbn-arxiv is stored one way, as in GraphSAINT)
EXPECTED = {
    "flickr":        {"nodes": 89_250, "edges": 899_756, "feats": 500, "classes": 7},
    "reddit":        {"nodes": 232_965, "edges": 23_213_838, "feats": 602, "classes": 41},
    "ogbn-arxiv":    {"nodes": 169_343, "edges": 1_166_243, "feats": 128, "classes": 40},
    "ogbn-products": {"nodes": 2_449_029, "edges": None, "feats": 100, "classes": 47},
}

# Google Drive ids of GraphSAINT's own files, as used by PyG's Flickr and Reddit2 datasets
DRIVE = {
    "flickr": {"adj_full.npz": "1crmsTbd1-2sEXsGwa2IKnIB7Zd3TmUsy",
               "feats.npy": "1join-XdvX3anJU_MLVtick7MgeAQiWIZ",
               "class_map.json": "1uxIkbtg5drHTsKt-PAsZZ4_yJmgFmle9",
               "role.json": "1htXCtuktuCW8TR8KiKfrFDAxUgekQoV7"},
    "reddit": {"adj_full.npz": "1sncK996BM5lpuDf75lDFqCiDZyErc1c2",
               "feats.npy": "1ZsHaJ0ussP1W722krmEIp_8pwKAoi5b3",
               "class_map.json": "1JF3Pjv9OboMNYs2aXRQGbJbc4t_nDd5u",
               "role.json": "1nJIKd77lcAGU4j-kVNx_AIGEkveIKz3A"},
}
DRIVE_URL = "https://drive.usercontent.google.com/download?id={}&export=download&confirm=t"
FLICKR_ZIP = "https://dgl-data.s3.amazonaws.com/dataset/flickr.zip"
OGB_URL = "http://snap.stanford.edu/ogb/data/nodeproppred/{}.zip"          # address used by the ogb package


# ------------------------------------------------------------------ download
def _download(url: str, dest: Path, tries: int = 4) -> None:
    r"""Fetch url into dest. Resumes after a dropped connection and checks the final size."""
    part = dest.with_name(dest.name + ".part")
    print(f"[datasets] downloading {dest.name} from {url.split('/')[2]}", flush=True)
    for attempt in range(1, tries + 1):
        try:
            have = part.stat().st_size if part.exists() else 0
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            if have:
                req.add_header("Range", f"bytes={have}-")
            with urllib.request.urlopen(req, timeout=60) as r:
                if "text/html" in r.headers.get("Content-Type", ""):
                    raise RuntimeError(f"{url} returned a web page instead of the file. On Google Drive this "
                                       "usually means its daily download quota is used up; try again later.")
                if have and r.status != 206:            # the server ignored the range: start over
                    have = 0
                length = r.headers.get("Content-Length")
                total = have + int(length) if length else None
                got, shown = have, time.time()
                with open(part, "ab" if have else "wb") as f:
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
                        got += len(chunk)
                        if time.time() - shown > 15:
                            shown = time.time()
                            print(f"[datasets]   {got / 1e6:.0f} MB" + (f" of {total / 1e6:.0f}" if total else ""),
                                  flush=True)
            if total is not None and got != total:
                raise OSError(f"connection closed after {got} of {total} bytes")
            os.replace(part, dest)
            return
        except urllib.error.HTTPError as e:
            if e.code == 416:                           # the partial file doesn't match: start over
                part.unlink(missing_ok=True)
            elif e.code < 500 and e.code != 429:
                raise
            err = e
        except OSError as e:                            # includes URLError, timeouts, resets
            err = e
        if attempt == tries:
            raise err
        print(f"[datasets]   {err}; retrying ({attempt}/{tries - 1})", flush=True)
        time.sleep(3 * attempt)


# ------------------------------------------------------------------ one builder per source
def _from_drive(name: str, work: Path, out: Path) -> None:
    for fname, fid in DRIVE[name].items():
        _download(DRIVE_URL.format(fid), out / fname)


def _from_zip(url: str, work: Path, out: Path) -> None:
    _download(url, work / "data.zip")
    with zipfile.ZipFile(work / "data.zip") as z:
        for fname in FILES:
            with z.open(fname) as src, open(out / fname, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)


def _ogb_raw(short: str, work: Path) -> Path:
    r"""Download and unpack one OGB node dataset; returns the folder that holds raw/ and split/."""
    _download(OGB_URL.format(short), work / f"{short}.zip")
    with zipfile.ZipFile(work / f"{short}.zip") as z:
        z.extractall(work / "ogb")
    (work / f"{short}.zip").unlink()
    return next((work / "ogb").rglob("raw")).parent


def _arxiv(work: Path, out: Path) -> None:
    r"""Same output as GraphSAINT's ogbn_converter.py: directed bool CSR, raw features, time split.
    BONSAI's loader and fast_saint_loader make the graph undirected when they read it."""
    import pandas as pd
    from prepare_products import write_saint
    raw = _ogb_raw("arxiv", work)
    rd = lambda p, dt: pd.read_csv(raw / p, header=None, dtype=dt).to_numpy()
    feats = rd("raw/node-feat.csv.gz", np.float32)
    labels = rd("raw/node-label.csv.gz", np.int64).reshape(-1)
    src, dst = rd("raw/edge.csv.gz", np.int64).T
    n = len(feats)
    adj = sp.coo_matrix((np.ones(len(src), np.bool_), (src, dst)), shape=(n, n)).tocsr()
    adj.sort_indices()
    split = {k: rd(f"split/time/{k}.csv.gz", np.int64) for k in ("train", "valid", "test")}
    write_saint(out, adj, feats, labels, split)


def _products(work: Path, out: Path) -> None:
    from prepare_products import raw_to_saint, verify
    raw = _ogb_raw("products", work)
    print("[datasets] converting ogbn-products (a few minutes)", flush=True)
    verify(raw_to_saint(raw, out.parent))               # writes <out.parent>/ogbn-products


BUILDERS = {
    "flickr": [lambda w, o: _from_zip(FLICKR_ZIP, w, o), lambda w, o: _from_drive("flickr", w, o)],
    "reddit": [lambda w, o: _from_drive("reddit", w, o)],
    "ogbn-arxiv": [_arxiv],
    "ogbn-products": [_products],
}


# ------------------------------------------------------------------ checks
def _readable(path: Path) -> bool:
    r"""Cheap test (no full read) that a file is present and not cut off."""
    try:
        if path.suffix == ".npz":
            with zipfile.ZipFile(path) as z:            # the index sits at the end of the file
                return {"indices.npy", "indptr.npy", "data.npy", "shape.npy"} <= set(z.namelist())
        if path.suffix == ".npy":
            np.load(path, mmap_mode="r")                # fails if shorter than its header says
            return True
        with open(path, "rb") as f:
            f.seek(max(0, path.stat().st_size - 16))
            return f.read().rstrip().endswith(b"}")
    except (OSError, ValueError, EOFError, zipfile.BadZipFile):
        return False


def _check(name: str, folder: Path) -> None:
    adj = sp.load_npz(folder / "adj_full.npz")
    feats = np.load(folder / "feats.npy", mmap_mode="r")
    labels = json.loads((folder / "class_map.json").read_text())
    roles = json.loads((folder / "role.json").read_text())
    got = {"nodes": adj.shape[0], "edges": adj.nnz, "feats": feats.shape[1], "classes": len(set(labels.values()))}
    bad = {k: (got[k], v) for k, v in EXPECTED[name].items() if v is not None and got[k] != v}
    n = got["nodes"]
    if bad or len(feats) != n or len(labels) != n or sum(len(roles[k]) for k in ("tr", "va", "te")) > n:
        raise RuntimeError(f"the downloaded {name} is not the expected graph; (found, expected): {bad or got}")
    print(f"[datasets] {name}: {n:,} nodes, {got['edges']:,} stored edges, {got['feats']} features, "
          f"{got['classes']} classes", flush=True)


# ------------------------------------------------------------------ entry point
def ensure_dataset(name: str, root="datasets") -> None:
    r"""Make sure <root>/<name>/ is usable. Existing readable files are never replaced."""
    if name in SELF_LOADING:
        return
    folder = Path(root) / name
    missing = [f for f in FILES if not _readable(folder / f)]
    if not missing:
        return
    if name not in BUILDERS:
        raise FileNotFoundError(
            f"{name}: {', '.join(missing)} missing or unreadable in {folder}. {name} is not downloaded "
            "automatically" + (" (167 GB). Prepare it with prepare_datasets.mag_to_saint." if name == "mag240m" else "."))
    print(f"[datasets] {name}: {', '.join(missing)} not found in {folder}, preparing the dataset", flush=True)
    Path(root).mkdir(parents=True, exist_ok=True)
    errors = []
    for build in BUILDERS[name]:
        with tempfile.TemporaryDirectory(prefix=f".{name}-", dir=root) as tmp:
            work, out = Path(tmp), Path(tmp) / "out" / name
            out.mkdir(parents=True)
            try:
                build(work, out)
                _check(name, out)
            except Exception as e:                      # try the next source, if there is one
                errors.append(f"{type(e).__name__}: {e}")
                print(f"[datasets]   failed: {errors[-1]}", flush=True)
                continue
            folder.mkdir(exist_ok=True)
            for f in FILES:
                if not _readable(folder / f):           # re-checked: another run may have finished first
                    if (folder / f).exists():
                        os.replace(folder / f, folder / f"{f}.unreadable")
                    os.replace(out / f, folder / f)
            print(f"[datasets] {name}: ready in {folder}", flush=True)
            return
    raise RuntimeError(f"could not prepare {name}:\n  " + "\n  ".join(errors)
                       + f"\nYou can also put {', '.join(FILES)} into {folder} yourself.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="+", choices=[*BUILDERS, *SELF_LOADING, "mag240m"], metavar="dataset")
    ap.add_argument("--root", default="datasets", help="same --root you pass to the runners")
    args = ap.parse_args()
    for name in args.names:
        ensure_dataset(name, args.root)


if __name__ == "__main__":
    main()
