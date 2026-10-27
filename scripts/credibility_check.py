"""Objective credibility check (LICT strategy III; Ye et al., Commun Biol 2025) for CellAPO AND expert labels.

LICT asks the LLM for representative marker genes of a predicted cell type and calls the label credible if
at least 4 of those genes are expressed in at least 80% of the cluster's nuclei. Because the check uses only
the data, it can judge expert labels too: when CellAPO and the author label disagree, which one does the
data support?

Here: the local LLM (Qwen3-32B, same server as the pipeline) is asked ONCE per class for 10 canonical markers
of that class in adult human prefrontal cortex snRNA-seq (8 calls in total; no cluster data in the prompt).
For every held-out cluster (main split D7-D12, swap split D1-D6) the clusters are rebuilt exactly as in the
markers stage (same filters, seed, subsample, HVG/PCA/kNN/Leiden; checked against markers/<D>.json) and the
fraction of nuclei expressing each proposed gene (count or log value > 0) is computed. Credibility is
scored for the CellAPO label and the author (majority) label at several thresholds, because snRNA-seq
detects fewer transcripts than the scRNA-seq data LICT used:
  expressed in >= 80% (LICT) / 60% / 50% / 30% of nuclei, at least 4 of the 10 genes.
Never changes any label; reference labels are used only to compare.

  python -u scripts/credibility_check.py [config]     default config/full12_extpanel.yaml (Qwen3-32B served)
Writes <out>/supp/credibility_markers.json (LLM marker lists), credibility_clusters.csv (per cluster, stays
on the server), credibility_summary.csv (aggregate). Prints only aggregate tables.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from llmanno.cli import _cfg, _client, _out, _split
from llmanno.markers import _looks_like_counts, load_clusters
from llmanno.prompts import CLASS_NAMES
from llmanno.standardize import CLASSES, standardize

cfg = _cfg(sys.argv[1] if len(sys.argv) > 1 else "config/full12_extpanel.yaml")
out = _out(cfg)
mp = cfg["optimize"]["min_cluster_purity"]
mcfg = cfg["markers"]
seed = cfg["project"]["seed"]
SUP = out / "supp"
SUP.mkdir(exist_ok=True)
FRACS = (0.8, 0.6, 0.5, 0.3)
MIN_GENES = 4
N_MARKERS = 10

# ---------- 1. LLM-proposed markers, one call per class (no data in the prompt) ----------
SYS = "You are an expert in human brain single-cell transcriptomics."
USER = ("List the {n} most reliable canonical marker genes of {name} in adult human prefrontal cortex "
        "single-nucleus RNA-seq data: genes that are expressed in most nuclei of this cell type. "
        "Answer with a JSON list of {n} official HGNC gene symbols only, for example [\"GENE1\", \"GENE2\"].")


def parse_genes(text):
    m = re.search(r"\[[^\[\]]*\]", text, re.S)
    if m:
        try:
            g = [str(x).strip().upper() for x in json.loads(m.group(0))]
            return [x for x in g if re.fullmatch(r"[A-Z0-9][A-Z0-9\-\.]*", x)][:N_MARKERS]
        except Exception:
            pass
    return re.findall(r"\b[A-Z][A-Z0-9\-]{1,14}\b", text)[:N_MARKERS]


mk_file = SUP / "credibility_markers.json"
all_ids = list(cfg["datasets"])
if mk_file.exists():
    MK = json.loads(mk_file.read_text())
    print("re-using LLM marker lists from", mk_file)
else:
    client = _client(cfg, all_ids)
    asks = [(SYS, USER.format(n=N_MARKERS, name=CLASS_NAMES[c]), 0) for c in CLASSES]
    MK = {c: parse_genes(t) for c, t in zip(CLASSES, client.complete_many(asks))}
    mk_file.write_text(json.dumps(MK, indent=1))
    print("LLM usage:", client.usage)
print("LLM-proposed markers per class:")
for c, g in MK.items():
    print(f"  {c:10s} {', '.join(g)}")
GENES = sorted({g for v in MK.values() for g in v})


# ---------- 2. rebuild clusters exactly as the markers stage ----------
def rebuild(info):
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
    if a.n_obs > mcfg["max_cells"]:
        rng = np.random.default_rng(seed)
        a = a[np.sort(rng.choice(a.n_obs, mcfg["max_cells"], replace=False))]
    a = a.copy()
    if _looks_like_counts(a.X):
        sc.pp.normalize_total(a, target_sum=1e4)
        sc.pp.log1p(a)
    a.raw = a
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
    return a


def detection(a):
    """fraction of nuclei with expression > 0, per cluster x proposed gene (R-mangled names mapped)."""
    from scipy import sparse
    names = pd.Index([str(g).upper().replace(".", "-") for g in a.raw.var_names])
    cols, have = [], []
    for g in GENES:
        hit = np.where(names == g)[0]
        if len(hit):
            cols.append(int(hit[0])); have.append(g)
    X = a.raw.X[:, cols]
    X = (X > 0)
    X = X.toarray() if sparse.issparse(X) else np.asarray(X)
    df = pd.DataFrame(X.astype(np.float32), columns=have)
    df["leiden"] = a.obs["leiden"].astype(str).values
    det = df.groupby("leiden").mean()
    for g in GENES:
        if g not in det:
            det[g] = 0.0          # gene not measured in this cohort: counted as not expressed
    return det


def credible(det_row, cls, frac):
    genes = MK.get(cls, [])
    if not genes:
        return np.nan
    return int(sum(det_row.get(g, 0.0) >= frac for g in genes) >= MIN_GENES)


rows = []
for half, swap in (("main", False), ("swap", True)):
    _, test_ids = _split(cfg, swap)
    for d in test_ids:
        info = cfg["datasets"][d]
        mfile = out / "markers" / f"{d}.json"
        if not mfile.exists():
            mfile = Path("results_full12/markers") / f"{d}.json"
        ref, _ = load_clusters(mfile)
        ann = pd.DataFrame(json.loads((out / "annotations" / f"{half}_check" / f"optimized_{d}.json").read_text()))
        a = rebuild(info)
        n_obs = a.obs["leiden"].value_counts()
        same = set(n_obs.index) == set(ref["cluster"]) and all(
            int(n_obs[c]) == int(n) for c, n in zip(ref["cluster"], ref["n_cells"]) if c in n_obs.index)
        print(f"{d} ({half} held-out): {a.n_obs} nuclei, {len(n_obs)} clusters; identical to markers stage: {same}", flush=True)
        det = detection(a)
        del a
        for _, r in ann.iterrows():
            c = str(r["cluster"])
            if c not in det.index:
                continue
            dr = det.loc[c].to_dict()
            row = {"dataset": d, "half": half, "cluster": c, "n_cells": r["n_cells"], "purity": r["purity"],
                   "scored": bool(r["purity"] >= mp), "truth": r["truth"], "pred": r["pred"],
                   "clusters_identical": same}
            for f in FRACS:
                row[f"cred_pred_{int(f*100)}"] = credible(dr, r["pred"], f)
                row[f"cred_truth_{int(f*100)}"] = credible(dr, r["truth"], f)
            rows.append(row)

C = pd.DataFrame(rows)
C.to_csv(SUP / "credibility_clusters.csv", index=False)
summ = []
for f in FRACS:
            k = int(f * 100)
            for grp, x in (("scored, CellAPO = author", C[C.scored & (C.pred == C.truth)]),
                           ("scored, CellAPO != author", C[C.scored & (C.pred != C.truth)]),
                           ("mixed (purity < %.1f)" % mp, C[~C.scored])):
                if not len(x):
                    continue
                p, t = x[f"cred_pred_{k}"], x[f"cred_truth_{k}"]
                summ.append({"threshold": f"{k}% of nuclei, >= {MIN_GENES} of {N_MARKERS} genes", "group": grp,
                             "clusters": len(x), "CellAPO_label_credible": p.mean(), "author_label_credible": t.mean(),
                             "both": ((p == 1) & (t == 1)).sum(), "only_CellAPO": ((p == 1) & (t == 0)).sum(),
                             "only_author": ((p == 0) & (t == 1)).sum(), "neither": ((p == 0) & (t == 0)).sum()})
S = pd.DataFrame(summ)
S.to_csv(SUP / "credibility_summary.csv", index=False)
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 20)
print(f"\nclusters rebuilt identically in {C.groupby('dataset').clusters_identical.first().sum()}/{C.dataset.nunique()} cohorts")
print("\n===== Credibility of CellAPO vs author labels (LICT check; 12 held-out cohorts) =====")
print(S.round(3).to_string(index=False))
print(f"\nwritten {SUP}/credibility_summary.csv (aggregate), credibility_clusters.csv (per cluster, keep on server)")
print("ALL DONE")
