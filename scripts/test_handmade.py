"""Two reviewer checks, run after the main test.

1) Fair comparison: a "best hand-made" prompt that gets ALL the information the optimizer could use
   (20 markers with % and logFC, depleted genes, tissue + technology context, the fixed class list,
   3 worked examples), with sensible fixed style choices. Fixed a priori, never tuned. If the optimized
   prompt still wins, the gain comes from the search, not just from giving the LLM more information.
2) Label quality: optimized vs default with and without D1/D2 (single label transfer, no consensus).

  python -u scripts/test_handmade.py [config]      (default config/full12.yaml; ask-again on, as in our method)
Writes <out>/test_scores_{main,swap}_handmade.csv and annotations/<half>_resolve/handmade_D*.json
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from llmanno.cli import _cfg, _client, _load, _out, _score_table, _split
from llmanno.prompts import PromptSpec

HANDMADE = PromptSpec(instruction="expert", n_markers=20, expr_stats="pct_logfc_neg", context="tissue_tech",
                      label_set="closed", reasoning="direct", few_shot=3, self_check="none", fmt="json")


def stats(d):
    rng = np.random.default_rng(0)
    boot = [rng.choice(d, len(d)).mean() for _ in range(10000)]
    p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    return (f"wins {int((d > 0).sum())}/{len(d)}, mean {d.mean():+.3f} "
            f"[95% CI {np.percentile(boot, 2.5):+.3f}, {np.percentile(boot, 97.5):+.3f}], Wilcoxon p = {p:.4f}")


cfg = _cfg(sys.argv[1] if len(sys.argv) > 1 else "config/full12.yaml")
out = _out(cfg)
print("hand-made prompt:", HANDMADE)
parts = []
for half, swap in (("main", False), ("swap", True)):
    _, test_ids = _split(cfg, swap)
    client = _client(cfg, test_ids)
    tab = _score_table(cfg, _load(cfg, test_ids), client, HANDMADE, "handmade", f"{half}_resolve", resolve=True)
    tab.to_csv(out / f"test_scores_{half}_handmade.csv", index=False)
    print(f"[{half}] usage:", client.usage)
    parts += [tab, pd.read_csv(out / f"test_scores_{half}_resolve.csv")]

t = pd.concat(parts)
for metric in ("macro_f1", "accuracy"):
    w = t.pivot_table(index="dataset", columns="prompt", values=metric)
    w = w.loc[sorted(w.index, key=lambda x: int(x[1:]))]
    print(f"\n===== {metric} per held-out cohort (all prompts with ask-again) =====")
    print(w[[c for c in ("baseline", "default", "handmade", "optimized") if c in w]].round(3).to_string())
    print("mean:", w.mean().round(3).to_dict())
    print(f"1) optimized vs hand-made ({metric}):           " + stats((w["optimized"] - w["handmade"]).values))
    print(f"   hand-made vs default ({metric}):             " + stats((w["handmade"] - w["default"]).values))
    k = w.drop(index=[d for d in ("D1", "D2") if d in w.index])
    print(f"2) optimized vs default, without D1/D2 ({metric}): " + stats((k["optimized"] - k["default"]).values))
