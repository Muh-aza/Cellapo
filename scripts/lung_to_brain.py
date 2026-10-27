"""A7 · Lung -> brain transfer (the reverse of scripts/lung_transfer.py).

The two LUNG-optimized prompt specifications (results_hlca, main and swap split) are applied, without re-tuning,
to all 12 brain cohorts. Component choices are kept; tissue words follow the brain level (brain instruction,
context, examples, panel). Constrained re-query as in the test stage; no consistency check. Compared with the
default prompt and the brain-optimized prompt on the same cohorts (each cohort scored when it was held out).

  python -u scripts/lung_to_brain.py              (Qwen3-32B served; ~1,000 LLM calls)
Writes <brain out>/transfer_lung_to_brain.csv
"""
import json
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from llmanno.annotate import annotate                      # noqa: E402
from llmanno.cli import _cfg, _client, _load, _out         # noqa: E402
from llmanno.prompts import PromptSpec                     # noqa: E402
from llmanno.scoring import score                          # noqa: E402

cfg = _cfg(sys.argv[1] if len(sys.argv) > 1 else "config/full12_extpanel.yaml")
LUNG = Path(sys.argv[2] if len(sys.argv) > 2 else "results_hlca")
out = _out(cfg)
mp, nrep = cfg["optimize"]["min_cluster_purity"], cfg["llm"]["n_repeats"]
ids = list(cfg["datasets"])
client = _client(cfg, ids)
data = _load(cfg, ids)
specs = {f"lung-optimized ({h})": json.loads((LUNG / f"best_prompt_macro_f1_{h}.json").read_text())
         for h in ("main", "swap") if (LUNG / f"best_prompt_macro_f1_{h}.json").exists()}
if not specs:
    sys.exit(f"no lung best prompts in {LUNG}")
rows = []
for d in ids:
    for label, sd in specs.items():
        s = score(annotate(data[d], client, PromptSpec(**sd), nrep, resolve=True), mp)
        rows.append({"dataset": d, "name": cfg["datasets"][d]["name"], "prompt": label, **s})
    print(d, "done", flush=True)
T = pd.DataFrame(rows)
for h in ("main", "swap"):
    f = out / f"test_scores_{h}_resolve.csv"
    if f.exists():
        t = pd.read_csv(f)
        T = pd.concat([T, t[t.prompt.isin(["default", "optimized", "baseline"])].replace(
            {"prompt": {"optimized": "brain-optimized", "baseline": "GPTCelltype prompt"}})])
T.to_csv(out / "transfer_lung_to_brain.csv", index=False)
print("\n===== Lung -> brain transfer, 12 brain cohorts, constrained re-query =====")
print(T.groupby("prompt")[["macro_f1", "accuracy"]].mean().round(3).sort_values("macro_f1").to_string())
w = T.pivot_table(index="dataset", columns="prompt", values="macro_f1")
for a in specs:
    for b in ("default", "brain-optimized"):
        if a in w and b in w:
            dd = (w[a] - w[b]).dropna()
            if len(dd) and (dd != 0).any():
                print(f"{a} vs {b}: better {(dd > 0).sum()}/{len(dd)}, mean {dd.mean():+.3f}, P = {wilcoxon(dd).pvalue:.4f}")
print("lung-optimized specs:", json.dumps(specs))
print("usage:", client.usage)
