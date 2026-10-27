"""Reviewer baseline: reference-based annotation with CellTypist on EXACTLY the same clusters as the LLM.

For each cohort we rebuild the cell subset and Leiden clusters exactly as the markers stage does
(same filters, seed, subsample and settings; checked against markers/<D>.json), run CellTypist with
majority voting over OUR clusters, map its labels to the 8 classes and score with llmanno.scoring.score
(same purity filter, same truth). Runs on the CPU only; no LLM, no data leave the server.

  pip install --user celltypist          (once; installs into ~/.local, the shared env is not changed)
  python -u scripts/reference_mapping.py --list-models           # show brain/cortex models
  python -u scripts/reference_mapping.py [--model Adult_Human_PrefrontalCortex.pkl] [--datasets D7 D8 ...]

Writes <out>/test_scores_celltypist.csv, <out>/annotations/celltypist/<D>.json and prints a paired
comparison with the final pipeline.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from llmanno.cli import _cfg, _out                      # noqa: E402
from llmanno.markers import _looks_like_counts, load_clusters   # noqa: E402
from llmanno.scoring import score                       # noqa: E402
from llmanno.standardize import standardize             # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config/full12.yaml")
ap.add_argument("--model", default="Adult_Human_PrefrontalCortex.pkl", help="CellTypist model name or .pkl path")
ap.add_argument("--datasets", nargs="*", default=None)
ap.add_argument("--final", default="results_full12_extpanel", help="final-pipeline results for the comparison")
ap.add_argument("--list-models", action="store_true")
ap.add_argument("--rescore", nargs="*", default=[], help="re-map + re-score these cohorts from saved annotations (no CellTypist run)")
args = ap.parse_args()

import celltypist                                       # noqa: E402
from celltypist import models                           # noqa: E402

if args.list_models:
    d = models.models_description()
    m = d[d.apply(lambda r: any(k in " ".join(map(str, r)).lower() for k in ("brain", "cortex", "neur", "hippoc")), axis=1)]
    print(m.to_string())
    sys.exit()

if Path(args.model).exists():
    model = models.Model.load(str(Path(args.model).resolve()))   # a path with "/" skips the online index
else:
    try:
        model = models.Model.load(args.model)
    except Exception:
        models.download_models(model=[args.model])
        model = models.Model.load(args.model)
feat = set(model.features)
print(f"CellTypist model {args.model}: {len(model.cell_types)} labels, {len(feat)} genes")

cfg = _cfg(args.config)
mp = cfg["optimize"]["min_cluster_purity"]
mcfg = cfg["markers"]
seed = cfg["project"]["seed"]
out = _out(cfg)
(out / "annotations" / "celltypist").mkdir(parents=True, exist_ok=True)


def rebuild(d, info):
    """Same cell subset and clusters as llmanno.cli.cmd_markers + markers.cluster_and_markers."""
    import anndata as ad
    import scanpy as sc
    full = ad.read_h5ad(info["path"], backed="r")
    keep = np.ones(full.n_obs, dtype=bool)
    for col, val in (info.get("obs_filter") or {}).items():
        keep &= full.obs[col].astype(str).isin([str(v) for v in np.atleast_1d(val)]).to_numpy()
    keep &= full.obs[info["label_key"]].notna().to_numpy()
    if info.get("label_agree_with"):
        a1 = full.obs[info["label_key"]].astype(str).map(standardize)
        a2 = full.obs[info["label_agree_with"]].astype(str).map(standardize)
        keep &= (a1 == a2).to_numpy()
    idx = np.where(keep)[0]
    if len(idx) > mcfg["max_cells"]:
        idx = np.sort(np.random.default_rng(seed).choice(idx, mcfg["max_cells"], replace=False))
    a = full[idx].to_memory()
    full.file.close()
    if a.n_obs > mcfg["max_cells"]:        # second subsample inside cluster_and_markers (normally a no-op)
        rng = np.random.default_rng(seed)
        a = a[np.sort(rng.choice(a.n_obs, mcfg["max_cells"], replace=False))]
    a = a.copy()
    counts = None
    if _looks_like_counts(a.X):
        counts = a.X.copy()      # raw counts kept for CellTypist (real genes only, see below)
        sc.pp.normalize_total(a, target_sum=1e4)
        sc.pp.log1p(a)
    a.raw = a
    a.obs["_truth"] = a.obs[info["label_key"]].astype(str).map(standardize)
    sc.pp.highly_variable_genes(a, n_top_genes=min(mcfg["n_hvg"], a.n_vars - 1))
    h = a[:, a.var.highly_variable].copy()
    sc.pp.scale(h, max_value=10)
    n_pcs = min(mcfg["n_pcs"], h.n_vars - 1, h.n_obs - 1)
    sc.pp.pca(h, n_comps=n_pcs, random_state=seed)
    sc.pp.neighbors(h, n_pcs=n_pcs, random_state=seed)
    sc.tl.leiden(h, resolution=mcfg["leiden_resolution"], random_state=seed,
                 flavor="igraph", n_iterations=2, directed=False)
    a.obs["leiden"] = h.obs["leiden"].values
    sizes = a.obs["leiden"].value_counts()
    kept = a.obs["leiden"].isin(sizes[sizes >= mcfg["min_cluster_size"]].index).to_numpy()
    a = a[kept].copy()
    a.obs["leiden"] = ("c" + a.obs["leiden"].astype(str)).astype("category")
    # expression for CellTypist: log1p(normalized to 1e4), all genes; map R-mangled names (MT.CO1 -> MT-CO1)
    wl = info.get("gene_whitelist") or mcfg.get("gene_whitelist")
    if counts is not None and wl:
        # count-matrix cohorts (scTE-processed) also count transposable elements / non-gene features; normalizing
        # by a total that includes them deflates real genes (most in neurons). Keep official gene symbols only.
        import anndata as ad
        wl = set(Path(wl).read_text().split())
        x = ad.AnnData(X=counts[kept].astype(np.float32), obs=a.obs[[]].copy(), var=a.raw.var[[]].copy())
        x.var_names = [g if g in wl else g.replace(".", "-") for g in x.var_names]
        x.var_names_make_unique()
        keep = x.var_names.isin(list(wl))
        print(f"   counts input: kept {int(keep.sum())} of {x.n_vars} features (official genes); "
              f"{1 - float(x[:, keep].X.sum()) / float(x.X.sum()):.1%} of counts were non-gene features")
        x = x[:, keep].copy()
        sc.pp.normalize_total(x, target_sum=1e4)
        sc.pp.log1p(x)
    else:
        x = a.raw.to_adata()
        x.var_names = [g if (g in feat or g.replace(".", "-") not in feat) else g.replace(".", "-") for g in x.var_names]
        x.var_names_make_unique()
        x = to_log1p_cp10k(x)
    x.obs["leiden"] = a.obs["leiden"].values
    return x


def to_log1p_cp10k(x):
    """CellTypist needs log1p(counts normalized to 10,000 per cell). Cohorts arrive as raw counts or as
    log-normalized data with another scale; convert either way (counts -> normalize+log1p; log data ->
    expm1 -> renormalize to 1e4 -> log1p)."""
    import scanpy as sc
    from scipy import sparse
    X = x.X
    first = X[:1000].toarray() if sparse.issparse(X) else np.array(X[:1000], copy=True)
    tot = np.expm1(first).sum(1)
    if np.allclose(np.median(tot), 1e4, rtol=0.02):
        return x
    if first.min() < 0:
        raise ValueError("expression has negative values (scaled data); CellTypist needs counts or log-normalized data")
    if np.allclose(first, np.round(first)) or first.max() > 30:   # counts (integer, or too large for log1p data)
        kind = "counts -> normalize + log1p"
        sc.pp.normalize_total(x, target_sum=1e4)
    else:                     # log-normalized on another scale
        kind = "log-normalized -> expm1 + renormalize + log1p"
        x.X = x.X.expm1() if sparse.issparse(x.X) else np.expm1(x.X)
        sc.pp.normalize_total(x, target_sum=1e4)
    sc.pp.log1p(x)
    print(f"   expression input: max {first.max():.1f}, median expm1 total {np.median(tot):.3g}: {kind}")
    return x


CT_RULES = [(r"^(micro|macro|mg)\b", "Mic"), (r"^(pc|peri|smc|vlmc|fib)\b", "VLMC/Per"), (r"^endo\b", "End"),
            (r"^inn\b", "Inh"), (r"^exn\b", "Exc"), (r"^(t|b|nk)\b", "Unknown")]


def ct_map(raw):
    """CellTypist PFC labels ('Micro P2RY12 APBB1IP', 'PC P2RY14 GRM8', 'InN ADARB2 ...') -> 8 classes."""
    import re
    s = str(raw).strip().lower()
    for pat, cls in CT_RULES:
        if re.search(pat, s):
            return cls
    return standardize(raw)


rows, unmapped = [], {}
for d in args.rescore:
    info = cfg["datasets"][d]
    ann = pd.DataFrame(json.loads((out / "annotations" / "celltypist" / f"{d}.json").read_text()))
    ann["pred"] = ann["raw"].map(ct_map)
    for r in ann.loc[ann["pred"].isin(["Unknown", "Neuron"]), "raw"]:
        unmapped[r] = unmapped.get(r, 0) + 1
    ann.to_json(out / "annotations" / "celltypist" / f"{d}.json", orient="records", indent=1)
    s = score(ann, mp)
    rows.append({"dataset": d, "name": info["name"], "prompt": "CellTypist", "model": Path(args.model).name,
                 "genes_shared": None, "clusters_identical": True, **s})
    print(f"{d} re-scored: CellTypist macro-F1 {s.get('macro_f1', float('nan')):.3f}  accuracy {s.get('accuracy', float('nan')):.3f}")

todo = [d for d in (args.datasets if args.datasets is not None else [] if args.rescore else list(cfg["datasets"]))
        if d not in args.rescore]
for d in todo:
    info = cfg["datasets"][d]
    ref, _ = load_clusters(out / "markers" / f"{d}.json")
    x = rebuild(d, info)
    n_obs = x.obs["leiden"].value_counts()
    same = set(n_obs.index) == set(ref["cluster"]) and all(
        int(n_obs[c]) == int(n) for c, n in zip(ref["cluster"], ref["n_cells"]) if c in n_obs.index)
    print(f"{d}: {x.n_obs} cells, {len(n_obs)} clusters; identical to markers stage: {same}", flush=True)
    if not same:
        print(f"   WARNING {d}: clusters differ from markers/{d}.json; scored on matching cluster ids only")
    shared = len(feat & set(x.var_names))
    pr = celltypist.annotate(x, model=model, majority_voting=True, over_clustering="leiden")
    lab = pr.predicted_labels
    per = (pd.DataFrame({"leiden": x.obs["leiden"].values, "mv": lab["majority_voting"].astype(str).values})
             .groupby("leiden", observed=True)["mv"].agg(lambda s: s.value_counts().index[0]))
    ann = ref[["cluster", "n_cells", "truth", "purity"]].copy()
    ann["raw"] = ann["cluster"].map(per).fillna("Unassigned")
    ann["pred"] = ann["raw"].map(ct_map)
    ann["repeat_agreement"] = 1.0
    for r in ann.loc[ann["pred"].isin(["Unknown", "Neuron"]), "raw"]:
        unmapped[r] = unmapped.get(r, 0) + 1
    ann.to_json(out / "annotations" / "celltypist" / f"{d}.json", orient="records", indent=1)
    s = score(ann, mp)
    rows.append({"dataset": d, "name": info["name"], "prompt": "CellTypist", "model": Path(args.model).name,
                 "genes_shared": shared, "clusters_identical": same, **s})
    print(f"   CellTypist macro-F1 {s.get('macro_f1', float('nan')):.3f}  accuracy {s.get('accuracy', float('nan')):.3f}"
          f"  ({shared} of {len(feat)} model genes present)", flush=True)

t = pd.DataFrame(rows)
old = out / "test_scores_celltypist.csv"
if old.exists():      # keep cohorts not redone in this run
    prev = pd.read_csv(old)
    t = pd.concat([prev[~prev["dataset"].isin(t["dataset"])], t], ignore_index=True)
t["_o"] = t["dataset"].str[1:].astype(int); t = t.sort_values("_o").drop(columns="_o")
t.to_csv(old, index=False)
print(f"\nwritten {out / 'test_scores_celltypist.csv'}")
if unmapped:
    print("CellTypist labels not mapped to the 8 classes (counted as wrong):", unmapped)
print(f"\nCellTypist mean over {len(t)} cohorts: macro-F1 {t.macro_f1.mean():.3f}  accuracy {t.accuracy.mean():.3f}")

# paired comparison with the final pipeline (held-out score of each cohort, main + swap)
fs = sorted(Path(args.final).glob("test_scores_*_check.csv"))
fs = [f for f in fs if "loco" not in f.name]
if fs:
    from scipy.stats import wilcoxon
    fin = pd.concat(pd.read_csv(f) for f in fs)
    fin = fin[fin["prompt"].astype(str).str.startswith("optimized")].groupby("dataset")["macro_f1"].mean()
    m = t.set_index("dataset")["macro_f1"].to_frame("CellTypist").join(fin.rename("Final pipeline"), how="inner")
    m["diff"] = m["Final pipeline"] - m["CellTypist"]
    print("\n" + m.round(3).to_string())
    if len(m) >= 5:
        p = wilcoxon(m["Final pipeline"], m["CellTypist"]).pvalue
        print(f"\nFinal pipeline vs CellTypist: {m['Final pipeline'].mean():.3f} vs {m['CellTypist'].mean():.3f}, "
              f"diff {m['diff'].mean():+.3f}, better in {(m['diff'] > 0).sum()}/{len(m)}, "
              f"worse in {(m['diff'] < 0).sum()}/{len(m)}, paired Wilcoxon P = {p:.2g}")
