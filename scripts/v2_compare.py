"""Pool the two splits of CellAPO v2 and compare with v1 (paired over the 12 held-out cohorts).
  python -u scripts/v2_compare.py"""
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon

O = Path("results_full12_extpanel/v2")
T = pd.concat([pd.read_csv(O / f"test_v2_{h}.csv") for h in ("main", "swap") if (O / f"test_v2_{h}.csv").exists()])
print("===== CellAPO v2 vs v1, held-out cohorts, prompt only (re-query on) =====")
print(T.groupby("prompt", sort=False)[["macro_f1", "accuracy"]].agg(["mean", "std"]).round(3).to_string())
W = T.pivot_table(index="dataset", columns="prompt", values="macro_f1")
for p in [c for c in W.columns if c != "v1 CellAPO prompt"]:
    d = (W[p] - W["v1 CellAPO prompt"]).dropna()
    pv = wilcoxon(d).pvalue if (d != 0).any() else float("nan")
    print(f"{p} vs v1: {d.mean():+.3f}, better {int((d > 0).sum())}/{len(d)}, worse {int((d < 0).sum())}, P = {pv:.3g}")
for h in ("main", "swap"):
    f = O / f"best_prompt_v2_{h}.json"
    if f.exists():
        print(f"best v2 prompt ({h}):", f.read_text().replace("\n", ""))
T.to_csv(O / "test_v2_both.csv", index=False)
print("ALL DONE")
