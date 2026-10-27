"""E6 - Marker selection and ranking (Xiao et al., Brief Bioinform 2025: significant markers ranked by log2 fold
change worked best). The frozen CellAPO prompt (30 markers, statistics, panel) is applied to its held-out cohorts
with the 30 markers chosen from the cluster's top-200 Wilcoxon markers (results_m200, same clusters) in 4 ways:
  Wilcoxon score (our default) | log2 fold change | % of nuclei expressing | log2 FC among genes expressed in >= 25%.
Statistics move with their genes. Constrained re-query as in the test stage. Test only.
  python -u scripts/e6_marker_ranking.py config/full12_m200.yaml results_full12_extpanel
Writes results_full12_extpanel/paperstyle/e6_marker_ranking.csv; prints a summary.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from llmanno.annotate import annotate
from llmanno.cli import _cfg, _client, _load, _split
from llmanno.prompts import PromptSpec
from paperstyle_common import score

cfg = _cfg(sys.argv[1] if len(sys.argv) > 1 else "config/full12_m200.yaml")
BEST = Path(sys.argv[2] if len(sys.argv) > 2 else "results_full12_extpanel")
mp, nrep = cfg["optimize"]["min_cluster_purity"], cfg["llm"]["n_repeats"]
OUT = Path("results_full12_extpanel/paperstyle"); OUT.mkdir(parents=True, exist_ok=True)


def pnum(x):
    try:
        return float(x)
    except Exception:
        return np.nan


def rerank(df, how):
    df = df.copy().reset_index(drop=True)
    M, P, L = [], [], []
    for _, r in df.iterrows():
        m, p, l = list(r["markers"]), [pnum(x) for x in r["pct"]], [pnum(x) for x in r["logfc"]]
        idx = list(range(len(m)))
        if how == "log2FC":
            idx = sorted(idx, key=lambda i: -np.nan_to_num(l[i], nan=-9))
        elif how == "% expressing":
            idx = sorted(idx, key=lambda i: -np.nan_to_num(p[i], nan=-9))
        elif how == "log2FC, >= 25% expressing":
            thr = 0.25 if np.nanmax(p) <= 1 else 25
            ok = [i for i in idx if np.nan_to_num(p[i], nan=0) >= thr]
            idx = sorted(ok, key=lambda i: -np.nan_to_num(l[i], nan=-9)) + [i for i in idx if i not in ok]
        M.append([m[i] for i in idx]); P.append([r["pct"][i] for i in idx]); L.append([r["logfc"][i] for i in idx])
    df["markers"], df["pct"], df["logfc"] = M, P, L
    return df


rows = []
for half, swap in (("main", False), ("swap", True)):
    _, test_ids = _split(cfg, swap)
    sd = json.loads((BEST / f"best_prompt_macro_f1_{half}.json").read_text())
    spec = PromptSpec(**sd)
    client = _client(cfg, test_ids); data = _load(cfg, test_ids)
    for d in test_ids:
        for how in ("Wilcoxon score", "log2FC", "% expressing", "log2FC, >= 25% expressing"):
            df = data[d] if how == "Wilcoxon score" else rerank(data[d], how)
            rows.append({"dataset": d, "half": half, "ranking": how, **score(annotate(df, client, spec, nrep, resolve=True), mp)})
        print(f"{d} done", flush=True)
T = pd.DataFrame(rows); T.to_csv(OUT / "e6_marker_ranking.csv", index=False)
print("\n===== E6: marker selection / ranking for the frozen CellAPO prompt (12 held-out cohorts) =====")
print(T.groupby("ranking")[["macro_f1", "accuracy"]].agg(["mean", "std"]).round(3).to_string())
print("usage:", client.usage); print("ALL DONE")
