"""Brain -> lung transfer: do the prompt design choices optimized on BRAIN work on LUNG without re-tuning?

The two brain-optimized prompt specifications (final search space, main and swap split) are applied to all
11 lung studies. Component choices are kept; tissue words follow the lung level (lung instruction, context,
examples, panel), exactly as for the lung search. Constrained re-query as in the test stage. Compared with
the default prompt and the lung-optimized prompt (results_hlca test scores) on the same studies.

  python -u scripts/lung_transfer.py [config]      default config/hlca.yaml (Qwen3-32B served)
Writes results_hlca/transfer_brain_to_lung.csv
"""
import json
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon

from llmanno.annotate import annotate
from llmanno.cli import _cfg, _client, _load, _out, _split
from llmanno.prompts import PromptSpec
from llmanno.scoring import score

cfg = _cfg(sys.argv[1] if len(sys.argv) > 1 else "config/hlca.yaml")
out = _out(cfg)
mp, nrep = cfg["optimize"]["min_cluster_purity"], cfg["llm"]["n_repeats"]
BRAIN = Path(sys.argv[2] if len(sys.argv) > 2 else "results_full12_extpanel")
ids = list(cfg["datasets"])
client = _client(cfg, ids)
data = _load(cfg, ids)
specs = {f"brain-optimized ({h})": json.loads((BRAIN / f"best_prompt_macro_f1_{h}.json").read_text())
         for h in ("main", "swap") if (BRAIN / f"best_prompt_macro_f1_{h}.json").exists()}
rows = []
for d in ids:
    for label, sd in specs.items():
        s = score(annotate(data[d], client, PromptSpec(**sd), nrep, resolve=True), mp)
        rows.append({"dataset": d, "name": cfg["datasets"][d]["name"], "prompt": label, **s})
    print(d, "done", flush=True)
T = pd.DataFrame(rows)
# lung-optimized and default prompts: each study scored when it was held out (main or swap test)
for h in ("main", "swap"):
    f = out / f"test_scores_{h}_resolve.csv"
    if f.exists():
        t = pd.read_csv(f)
        T = pd.concat([T, t[t.prompt.isin(["default", "optimized", "baseline"])].replace(
            {"prompt": {"optimized": "lung-optimized", "baseline": "GPTCelltype prompt", "default": "default"}})])
T.to_csv(out / "transfer_brain_to_lung.csv", index=False)
print("\n===== Brain -> lung transfer, 11 lung studies, constrained re-query =====")
print(T.groupby("prompt")[["macro_f1", "accuracy"]].mean().round(3).sort_values("macro_f1").to_string())
w = T.pivot_table(index="dataset", columns="prompt", values="macro_f1")
for a in specs:
    for b in ("default", "lung-optimized"):
        if a in w and b in w:
            dd = (w[a] - w[b]).dropna()
            if len(dd) and (dd != 0).any():
                print(f"{a} vs {b}: better {(dd > 0).sum()}/{len(dd)}, mean {dd.mean():+.3f}, P = {wilcoxon(dd).pvalue:.4f}")
print("brain-optimized specs:", json.dumps(specs))
print("usage:", client.usage)
