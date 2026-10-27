"""Split the HLCA core file into one small file per study (cohort) for the lung experiment.

Reads hlca_source lazily (backed), so the 5.9 GB file is never loaded whole: for each study in the config,
up to markers.max_cells cells are sampled (seed 0) and written to the dataset path. X is already
log-normalized (used as is); gene symbols come from var["feature_name"]. Existing files are kept.
Prints, per study, the number of cells and the label -> class table (check the mapping).

  python -u scripts/hlca_split.py [config]        default config/hlca.yaml
"""
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from llmanno.cli import _cfg
from llmanno import standardize as st   # switched to lung classes by _cfg

cfg = _cfg(sys.argv[1] if len(sys.argv) > 1 else "config/hlca.yaml")
assert cfg.get("level") == "lung", "not a lung config"
full = ad.read_h5ad(cfg["hlca_source"], backed="r")
study = full.obs["study"].astype(str)
print(f"HLCA core: {full.n_obs} cells, {full.n_vars} genes, {study.nunique()} studies")
n_max, seed = cfg["markers"]["max_cells"], cfg["project"]["seed"]
missing = [i["study"] for i in cfg["datasets"].values() if i["study"] not in set(study)]
if missing:
    sys.exit(f"studies not found: {missing}\navailable: {sorted(study.unique())}")

rows = []
for d, info in cfg["datasets"].items():
    lab_key = info["label_key"]
    idx = np.where((study == info["study"]).to_numpy())[0]
    n_all = len(idx)
    if len(idx) > n_max:
        idx = np.sort(np.random.default_rng(seed).choice(idx, n_max, replace=False))
    out = Path(info["path"])
    lab = full.obs[lab_key].iloc[idx].astype(str)
    cls = lab.map(st.standardize)
    rows.append({"dataset": d, "study": info["study"], "group": info.get("group"), "cells_total": n_all,
                 "cells_used": len(idx), **cls.value_counts().to_dict()})
    if out.exists():
        print(f"{d} {info['study']}: exists, kept ({out})")
        continue
    out.parent.mkdir(parents=True, exist_ok=True)
    a = full[idx].to_memory()
    a.var_names = pd.Index(a.var["feature_name"].astype(str)).copy()
    a.var_names_make_unique()
    keep = [c for c in (lab_key, "study", "donor_id", "sample", "tissue", "ann_level_1", "ann_level_2", "ann_level_3")
            if c in a.obs]
    a.obs = a.obs[keep].copy()
    for c in keep:
        a.obs[c] = a.obs[c].astype(str)
    a.var = a.var[[]]
    a.raw = None
    for k in list(a.obsm):
        del a.obsm[k]
    a.uns = {}
    a.layers = {}
    a.write_h5ad(out, compression="gzip")
    print(f"{d} {info['study']}: {len(idx)} of {n_all} cells -> {out}", flush=True)
    del a

full.file.close()
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
t = pd.DataFrame(rows).fillna(0)
num = [c for c in t.columns if c not in ("dataset", "study", "group")]
t[num] = t[num].astype(int)
print("\n===== cells per class (Unscored = rare/transitional types, Unknown = not mapped) =====")
print(t.to_string(index=False))
allab = pd.Series(ad.read_h5ad(cfg["hlca_source"], backed="r").obs[cfg["datasets"]["L1"]["label_key"]].astype(str).unique())
m = pd.DataFrame({"label": allab, "class": allab.map(st.standardize)}).sort_values(["class", "label"])
print("\n===== label -> class map (check it) =====")
for c, g in m.groupby("class"):
    print(f"{c:14s} {', '.join(g.label)}")
