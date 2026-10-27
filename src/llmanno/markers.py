"""Panel B — clusters and marker genes per dataset.

Input: AnnData with log1p CP10k in .X (or raw counts in layers['counts'] / .X; detected) and a
harmonized label column. Output: one record per Leiden cluster with top markers, majority
harmonized label (cluster truth) and purity.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .standardize import standardize

# genes that carry no cell-type information: mitochondrial, ribosomal, MALAT1/NEAT1 and
# unnamed clone-based lncRNAs (e.g. AC090578.1). Named lncRNAs (LINC00609) are kept.
DEFAULT_EXCLUDE = r"^(MT-|RPL\d|RPS\d|MRPL|MRPS)|^(MALAT1|NEAT1)$|^A[CLP]\d{6}\.\d+$"

# Fixed textbook marker panel (2 per class + pan-neuronal), chosen a priori, not from any cohort.
# The markers stage stores the % of nuclei expressing each gene per cluster; prompts may show it
# (prompt category "panel").
PANEL = ["SNAP25", "SLC17A7", "SATB2", "GAD1", "GAD2", "MBP", "MOBP", "PDGFRA", "CSPG4",
         "AQP4", "GJA1", "P2RY12", "CSF1R", "CLDN5", "FLT1", "PDGFRB", "DCN"]


def _looks_like_counts(X) -> bool:
    sample = X[:200].toarray() if hasattr(X, "toarray") else np.asarray(X[:200])
    return bool(np.all(np.equal(np.mod(sample, 1), 0)) and sample.max() > 20)


def cluster_and_markers(adata, label_key: str, cfg: dict, seed: int = 0,
                        strata: dict | None = None) -> pd.DataFrame:
    """strata: optional {name: obs column}, e.g. {"diagnosis": "dx", "braak": "braaksc"}; per-cluster
    cell counts for each stratum are stored for stratified accuracy (analysis stage)."""
    import scanpy as sc

    ad = adata
    if ad.n_obs > cfg["max_cells"]:
        rng = np.random.default_rng(seed)
        idx = rng.choice(ad.n_obs, cfg["max_cells"], replace=False)
        ad = ad[np.sort(idx)]
    ad = ad.copy()

    if _looks_like_counts(ad.X):
        sc.pp.normalize_total(ad, target_sum=1e4)
        sc.pp.log1p(ad)
    ad.raw = ad

    ad.obs["_truth"] = ad.obs[label_key].astype(str).map(standardize)

    sc.pp.highly_variable_genes(ad, n_top_genes=min(cfg["n_hvg"], ad.n_vars - 1))
    ad_h = ad[:, ad.var.highly_variable].copy()
    sc.pp.scale(ad_h, max_value=10)
    n_pcs = min(cfg["n_pcs"], ad_h.n_vars - 1, ad_h.n_obs - 1)
    sc.pp.pca(ad_h, n_comps=n_pcs, random_state=seed)
    sc.pp.neighbors(ad_h, n_pcs=n_pcs, random_state=seed)
    sc.tl.leiden(ad_h, resolution=cfg["leiden_resolution"], random_state=seed,
                 flavor="igraph", n_iterations=2, directed=False)
    if cfg.get("subcluster_resolution"):   # two-level clustering: split each cluster again (L2 subtypes)
        lab = ad_h.obs["leiden"].astype(str).to_numpy().copy()
        for c in ad_h.obs["leiden"].cat.categories:
            m = (ad_h.obs["leiden"] == c).to_numpy()
            if m.sum() < 4 * cfg["min_cluster_size"]:
                continue
            sub = ad_h[m].copy()
            sc.pp.neighbors(sub, use_rep="X_pca", random_state=seed)
            sc.tl.leiden(sub, resolution=cfg["subcluster_resolution"], random_state=seed,
                         flavor="igraph", n_iterations=2, directed=False)
            lab[m] = [f"{c}_{x}" for x in sub.obs["leiden"].astype(str)]
        ad_h.obs["leiden"] = pd.Categorical(lab)
    ad.obs["leiden"] = ad_h.obs["leiden"].values

    sizes = ad.obs["leiden"].value_counts()
    keep = sizes[sizes >= cfg["min_cluster_size"]].index
    ad = ad[ad.obs["leiden"].isin(keep)].copy()
    ad.obs["leiden"] = ad.obs["leiden"].cat.remove_unused_categories()

    sc.tl.rank_genes_groups(ad, "leiden", method="wilcoxon", use_raw=True)
    rg = ad.uns["rank_genes_groups"]

    X = ad.raw.X
    var_idx = {g: i for i, g in enumerate(ad.raw.var_names)}
    excl = re.compile(cfg.get("exclude_genes_regex", DEFAULT_EXCLUDE) or r"(?!x)x")
    # optional whitelist of official gene symbols (e.g. GRCh38 Cell Ranger genes). Features not in it
    # (transposable elements such as L1M4c, Ensembl IDs, unnamed loci) are dropped; R-mangled names
    # (MT.CO1, FXYD6.AS1) are mapped back to the official symbol (MT-CO1, FXYD6-AS1).
    wl = None
    if cfg.get("gene_whitelist"):
        wl = set(Path(cfg["gene_whitelist"]).read_text().split())

    def _clean(g):
        if wl is None:
            return g
        if g in wl:
            return g
        g2 = g.replace(".", "-")
        return g2 if g2 in wl else None
    # matrix column of each panel gene (matrix names may be R-mangled: MT.CO1 -> MT-CO1)
    panel_genes = list(cfg.get("panel_genes") or PANEL)
    panel_col = {}
    for name, i in var_idx.items():
        g = name if name in panel_genes else name.replace(".", "-")
        if g in panel_genes and g not in panel_col:
            panel_col[g] = i
    rows = []
    for cl in ad.obs["leiden"].cat.categories:
        n = cfg["n_markers"]
        names = [str(g) for g in rg["names"][cl]]
        lfc_all = [float(v) for v in rg["logfoldchanges"][cl]]
        clean = [_clean(g) for g in names]
        keep_i = [i for i, g in enumerate(clean) if g is not None and not excl.search(g)]
        genes = [names[i] for i in keep_i[:n]]          # names as stored in the matrix
        logfc = [lfc_all[i] for i in keep_i[:n]]
        in_cl = (ad.obs["leiden"] == cl).to_numpy()
        cols = [var_idx[g] for g in genes]
        sub = X[in_cl][:, cols]
        pct = np.asarray((sub > 0).mean(0)).ravel()
        # negative markers: most strongly depleted genes in this cluster vs. the rest
        neg = [clean[i] for i in keep_i[::-1][: cfg.get("n_negative", 5)]]
        panel = {}
        if panel_col:
            pg = [g for g in panel_genes if g in panel_col]
            pc = X[in_cl][:, [panel_col[g] for g in pg]]
            panel = {g: round(float(v), 3) for g, v in zip(pg, np.asarray((pc > 0).mean(0)).ravel())}
        truth_counts = ad.obs.loc[in_cl, "_truth"].value_counts()
        rows.append({
            "cluster": f"c{cl}",
            "n_cells": int(truth_counts.sum()),
            "markers": [clean[i] for i in keep_i[:n]],   # official symbols shown to the LLM
            "pct": [round(float(x), 3) for x in pct],
            "logfc": [round(x, 2) for x in logfc],
            "neg_markers": neg,
            "panel": panel,
            "strata": {name: {str(k): int(v) for k, v in ad.obs.loc[in_cl, col].astype(str).value_counts().items()}
                       for name, col in (strata or {}).items() if col in ad.obs},
            "truth": truth_counts.index[0],
            "purity": float(truth_counts.iloc[0] / truth_counts.sum()),
        })
    return pd.DataFrame(rows)


def save_clusters(df: pd.DataFrame, path: Path, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"meta": meta, "clusters": df.to_dict(orient="records")}, indent=1))


def load_clusters(path: Path) -> tuple[pd.DataFrame, dict]:
    obj = json.loads(Path(path).read_text())
    return pd.DataFrame(obj["clusters"]), obj["meta"]
