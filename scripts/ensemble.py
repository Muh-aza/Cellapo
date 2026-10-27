"""LLM ensemble (no new LLM calls): majority vote of several LLMs, all given the SAME final prompt
(extended + panel, tuned on Qwen3-32B only), per held-out cluster. Ties go to the first model listed.

  python scripts/ensemble.py
Pre-specified ensembles (fixed before looking at the result, to avoid choosing on test data):
  large3   = Qwen3-32B + Llama-3.3-70B + Qwen3-14B
  large4   = large3 + gpt-oss-120b          (if its transfer run exists)
Also prints every single model for reference. 12 held-out cohorts (main + swap halves), ask-again on.
"""
import glob
import json
import os
from collections import Counter

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from llmanno.scoring import score

MODELS = {"Qwen3-32B": "results_full12_extpanel", "Llama-3.3-70B": "results_transfer_llama70b",
          "Qwen3-14B": "results_transfer_qwen14b", "gpt-oss-120b": "results_transfer_gptoss120b",
          "Qwen3-8B": "results_transfer_qwen8b"}
MODELS = {k: v for k, v in MODELS.items() if glob.glob(f"{v}/annotations/swap_resolve/optimized_D*.json")}
ENS = {"large3": ["Qwen3-32B", "Llama-3.3-70B", "Qwen3-14B"],
       "large4": ["Qwen3-32B", "Llama-3.3-70B", "Qwen3-14B", "gpt-oss-120b"]}
ENS = {k: v for k, v in ENS.items() if all(m in MODELS for m in v)}


def load(d, half, cohort):
    f = f"{d}/annotations/{half}_resolve/optimized_{cohort}.json"
    return pd.DataFrame(json.load(open(f))).set_index("cluster") if os.path.exists(f) else None


rows = []
for half, ids in (("main", range(7, 13)), ("swap", range(1, 7))):
    for i in ids:
        c = f"D{i}"
        ann = {m: load(d, half, c) for m, d in MODELS.items()}
        ann = {m: a for m, a in ann.items() if a is not None}
        if "Qwen3-32B" not in ann:
            continue
        base = ann["Qwen3-32B"]
        for m, a in ann.items():
            rows.append({"dataset": c, "method": m, **score(a.reset_index(), 0.6)})
        for name, ms in ENS.items():
            if not all(m in ann for m in ms):
                continue
            e = base.copy()
            e["pred"] = [Counter(ann[m].loc[k, "pred"] for m in ms).most_common(1)[0][0]
                         if len({ann[m].loc[k, "pred"] for m in ms}) < len(ms)
                         else ann[ms[0]].loc[k, "pred"] for k in e.index]
            rows.append({"dataset": c, "method": f"ensemble {name}", **score(e.reset_index(), 0.6)})

t = pd.DataFrame(rows)
for metric in ("macro_f1", "accuracy"):
    w = t.pivot_table(index="dataset", columns="method", values=metric)
    w = w.loc[sorted(w.index, key=lambda x: int(x[1:]))]
    print(f"\n===== {metric} (held-out, + ask-again) =====")
    print(w.round(3).to_string())
    print("mean:", w.mean().round(3).sort_values(ascending=False).to_dict())
    for col in [c for c in w.columns if c != "Qwen3-32B"]:
        x = w[["Qwen3-32B", col]].dropna()
        d = (x[col] - x["Qwen3-32B"]).values
        if len(d) >= 6 and np.any(d != 0):
            print(f"  {col} vs Qwen3-32B alone ({len(d)} cohorts): wins {(d > 0).sum()}, ties {(d == 0).sum()}, "
                  f"mean {d.mean():+.3f}, p = {wilcoxon(d).pvalue:.4f}")
t.to_csv("results_full12_extpanel/ensemble_scores.csv", index=False)
print("\ntable: results_full12_extpanel/ensemble_scores.csv")
