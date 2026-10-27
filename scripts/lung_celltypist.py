"""Second tissue (lung): reference mapping with CellTypist on EXACTLY the same clusters as the LLM pipeline.

Same idea as scripts/reference_mapping.py (brain): rebuild each study's cells and Leiden clusters as the markers
stage did (checked against results_hlca/markers/<L>.json), run CellTypist with majority voting over OUR clusters,
map its labels to the 14 lung classes and score with the same purity filter and truth. CPU only, no LLM.

Models (CellTypist, downloaded once into ~/.celltypist):
  Cells_Lung_Airway.pkl   lung + airway atlas from a separate study (primary comparison)  [check: not HLCA core]
  Human_Lung_Atlas.pkl    trained on the HLCA core itself, i.e. on these same 11 studies -> optimistic upper bound
  python -u scripts/lung_celltypist.py --model Cells_Lung_Airway.pkl --tag airway
  python -u scripts/lung_celltypist.py --model Human_Lung_Atlas.pkl --tag hlca
Writes results_hlca/test_scores_celltypist_<tag>.csv and prints a paired comparison with the final pipeline.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from llmanno.cli import _cfg, _out                      # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config/hlca.yaml")
ap.add_argument("--model", default="Cells_Lung_Airway.pkl", help="CellTypist model name or .pkl path")
ap.add_argument("--tag", default="airway")
ap.add_argument("--datasets", nargs="*", default=None)
args = ap.parse_args()

cfg = _cfg(args.config)                                  # level: lung -> lung classes, rules, scoring
assert cfg.get("level") == "lung", "lung config expected"
from llmanno import standardize as st                    # noqa: E402  (switched to lung by _cfg)
from llmanno.markers import _looks_like_counts, load_clusters   # noqa: E402
from llmanno.scoring import score                        # noqa: E402

import celltypist                                        # noqa: E402
from celltypist import models                            # noqa: E402

if Path(args.model).exists():
    model = models.Model.load(str(Path(args.model).resolve()))
else:
    try:
        model = models.Model.load(args.model)
    except Exception:
        models.download_models(model=[args.model])
        model = models.Model.load(args.model)
feat = set(model.features)
print(f"CellTypist model {args.model}: {len(model.cell_types)} labels, {len(feat)} genes")

mp = cfg["optimize"]["min_cluster_purity"]
mcfg, seed, out = cfg["markers"], cfg["project"]["seed"], _out(cfg)

EXTRA = [(r"\bb (memory|naive)", "B/plasma"), (r"muscle smooth|\bsmooth\b", "Smooth muscle"), (r"\bt ?reg", "T/NK"),
         (r"\bmyofib", "Fibroblast"), (r"\bfibro", "Fibroblast"), (r"\bmacro|\bmac\b|\bam\b", "Macrophage"),
         (r"\bmono", "Monocyte"), (r"\bpericyte|\bperi\b", "Unscored"), (r"\blymph ?ec\b", "Endothelial")]


def ct_map(raw):
    """CellTypist lung labels ('Fibro_alveolar', 'Macro_alveolar', 'EC_cap', 'Mono_c', ...) -> 14 lung classes."""
    s = str(raw).replace("_", " ").strip()
    c = st.standardize(s)
    if c != "Unknown":
        return c
    for pat, cls in EXTRA:
        if re.search(pat, s.lower()):
            return cls
    return "Unknown"


def to_log1p_cp10k(x):
    """CellTypist needs log1p(normalized to 10,000). HLCA X is log-normalized on another scale -> expm1, renormalize."""
    import scanpy as sc
    from scipy import sparse
    first = x.X[:1000].toarray() if sparse.issparse(x.X) else np.array(x.X[:1000], copy=True)
    tot = np.expm1(first).sum(1)
    if np.allclose(np.median(tot), 1e4, rtol=0.02):
        return x
    if np.allclose(first, np.round(first)) or first.max() > 30:
        sc.pp.normalize_total(x, target_sum=1e4)
    else:
        x.X = x.X.expm1() if sparse.issparse(x.X) else np.expm1(x.X)
        sc.pp.normalize_total(x, target_sum=1e4)
    sc.pp.log1p(x)
    return x


def rebuild(info):
    """Same cells and clusters as llmanno.cli.cmd_markers + markers.cluster_and_markers (log-normalized input)."""
    import anndata as ad
    import scanpy as sc
    full = ad.read_h5ad(info["path"], backed="r")
    keep = full.obs[info["label_key"]].notna().to_numpy()
    idx = np.where(keep)[0]
    if len(idx) > mcfg["max_cells"]:
        idx = np.sort(np.random.default_rng(seed).choice(idx, mcfg["max_cells"], replace=False))
    a = full[idx].to_memory(); full.file.close()
    if a.n_obs > mcfg["max_cells"]:
        a = a[np.sort(np.random.default_rng(seed).choice(a.n_obs, mcfg["max_cells"], replace=False))]
    a = a.copy()
    if _looks_like_counts(a.X):
        sc.pp.normalize_total(a, target_sum=1e4); sc.pp.log1p(a)
    a.raw = a
    sc.pp.highly_variable_genes(a, n_top_genes=min(mcfg["n_hvg"], a.n_vars - 1))
    h = a[:, a.var.highly_variable].copy()
    sc.pp.scale(h, max_value=10)
    n_pcs = min(mcfg["n_pcs"], h.n_vars - 1, h.n_obs - 1)
    sc.pp.pca(h, n_comps=n_pcs, random_state=seed)
    sc.pp.neighbors(h, n_pcs=n_pcs, random_state=seed)
    sc.tl.leiden(h, resolution=mcfg["leiden_resolution"], random_state=seed, flavor="igraph", n_iterations=2, directed=False)
    a.obs["leiden"] = h.obs["leiden"].values
    sizes = a.obs["leiden"].value_counts()
    a = a[a.obs["leiden"].isin(sizes[sizes >= mcfg["min_cluster_size"]].index).to_numpy()].copy()
    a.obs["leiden"] = ("c" + a.obs["leiden"].astype(str)).astype("category")
    x = to_log1p_cp10k(a.raw.to_adata())
    x.obs["leiden"] = a.obs["leiden"].values
    return x


rows, raw_map = [], {}
for d in (args.datasets or list(cfg["datasets"])):
    info = cfg["datasets"][d]
    ref, _ = load_clusters(out / "markers" / f"{d}.json")
    x = rebuild(info)
    n_obs = x.obs["leiden"].value_counts()
    same = set(n_obs.index) == set(ref["cluster"]) and all(
        int(n_obs[c]) == int(n) for c, n in zip(ref["cluster"], ref["n_cells"]) if c in n_obs.index)
    shared = len(feat & set(x.var_names))
    pr = celltypist.annotate(x, model=model, majority_voting=True, over_clustering="leiden")
    per = (pd.DataFrame({"leiden": x.obs["leiden"].values, "mv": pr.predicted_labels["majority_voting"].astype(str).values})
           .groupby("leiden", observed=True)["mv"].agg(lambda s: s.value_counts().index[0]))
    ann = ref[["cluster", "n_cells", "truth", "purity"]].copy()
    ann["raw"] = ann["cluster"].map(per).fillna("Unassigned")
    ann["pred"] = ann["raw"].map(ct_map)
    ann["repeat_agreement"] = 1.0
    for r, p in zip(ann["raw"], ann["pred"]):
        raw_map[r] = p
    (out / "annotations" / f"celltypist_{args.tag}").mkdir(parents=True, exist_ok=True)   # per-cluster labels (extra_cpu.py)
    ann[["cluster", "raw", "pred"]].to_json(out / "annotations" / f"celltypist_{args.tag}" / f"{d}.json", orient="records", indent=1)
    s = score(ann, mp)
    rows.append({"dataset": d, "name": info["name"], "prompt": f"CellTypist ({args.tag})", "model": Path(args.model).name,
                 "genes_shared": shared, "clusters_identical": same, **s})
    print(f"{d} {info['name']}: {len(n_obs)} clusters (identical to markers stage: {same}); "
          f"CellTypist macro-F1 {s['macro_f1']:.3f}, accuracy {s['accuracy']:.3f} ({shared}/{len(feat)} model genes)", flush=True)

t = pd.DataFrame(rows)
t.to_csv(out / f"test_scores_celltypist_{args.tag}.csv", index=False)
print("\nCellTypist label -> lung class (check):")
for c, g in pd.Series(raw_map).groupby(lambda r: raw_map[r]):
    print(f"  {c:14s} {', '.join(sorted(g.index))}")

fin = []
for h in ("main", "swap"):
    f = out / f"test_scores_{h}_check.csv"
    if f.exists():
        x = pd.read_csv(f); fin.append(x[x.prompt == "optimized+check"])
if fin:
    from scipy.stats import wilcoxon
    fin = pd.concat(fin).set_index("dataset")["macro_f1"]
    m = t.set_index("dataset")["macro_f1"].to_frame("CellTypist").join(fin.rename("Final pipeline"), how="inner")
    m["diff"] = m["Final pipeline"] - m["CellTypist"]
    print("\n" + m.round(3).to_string())
    p = wilcoxon(m["Final pipeline"], m["CellTypist"]).pvalue if (m["diff"] != 0).any() else float("nan")
    print(f"\nLung, {args.model}: final pipeline {m['Final pipeline'].mean():.3f} vs CellTypist {m['CellTypist'].mean():.3f}; "
          f"better in {(m['diff'] > 0).sum()}/{len(m)}, worse in {(m['diff'] < 0).sum()}/{len(m)}, paired Wilcoxon P = {p:.2g}")
