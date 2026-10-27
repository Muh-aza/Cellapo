"""Four analyses of the optimization method itself (final search space, Qwen3-32B).

  A. Component choices  - which setting of each prompt component the best prompts use, across the 2 splits,
                          TPE seeds 1-2, random-search seeds 0-2 and the 12 leave-one-cohort-out runs.  (no LLM)
  B. Prompt length      - tuning macro-F1 against prompt length (tokens, ~chars/4) for every trial of the
                          main and swap searches; Pareto front: shortest prompt within 0.02 of the best. (no LLM)
  C. Trial budget       - held-out macro-F1 of the best-so-far prompt after 10, 25, 50 and 100 trials.  (LLM, test only)
  D. Tuning vs held-out - 30 trials per split sampled evenly over the tuning-score range, scored on the
                          held-out cohorts; Spearman correlation and the gap.                           (LLM, test only)
C and D use constrained re-query, like the test stage, and never change the tuning.

  python -u scripts/method_analyses.py [config] [--offline]     default config/full12_extpanel.yaml
Writes <out>/method_{components,length,budget,tuning_vs_heldout}.csv
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from llmanno.cli import _cfg, _out, _split
from llmanno.prompts import PromptSpec, render

args = [a for a in sys.argv[1:] if not a.startswith("--")]
OFFLINE = "--offline" in sys.argv
cfg = _cfg(args[0] if args else "config/full12_extpanel.yaml")
out = _out(cfg)
mp = cfg["optimize"]["min_cluster_purity"]
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
FIELDS = list(PromptSpec().__dict__)


def hist(half):
    return json.loads((out / f"optimize_history_macro_f1_{half}.json").read_text())


# ---------- A. component choices ----------
runs = {}
for half in ("main", "swap"):
    runs[f"TPE seed 0 {half}"] = out / f"best_prompt_macro_f1_{half}.json"
for s in (1, 2):
    runs[f"TPE seed {s} main"] = Path(f"{out}_seed{s}") / "best_prompt_macro_f1_main.json"
for s in (0, 1, 2):
    runs[f"Random seed {s} main"] = Path(f"{out}_random_s{s}") / "best_prompt_macro_f1_main.json"
for d in cfg["datasets"]:
    runs[f"LOCO {d}"] = out / f"best_prompt_macro_f1_loco_{d}.json"
best = {k: json.loads(p.read_text()) for k, p in runs.items() if p.exists()}
A = pd.DataFrame(best).T[FIELDS]
A.to_csv(out / "method_components.csv")
print(f"===== A. Component choices in {len(A)} optimized prompts =====")
rows = []
for f in FIELDS:
    c = Counter(A[f].astype(str))
    top, n = c.most_common(1)[0]
    rows.append({"component": f, "most chosen": top, "share": f"{n}/{len(A)}",
                 "other choices": ", ".join(f"{k} ({v})" for k, v in c.most_common()[1:])})
print(pd.DataFrame(rows).to_string(index=False))

# ---------- B. prompt length ----------
from llmanno.cli import _load
tune_main, _ = _split(cfg, False)
ref = pd.concat(_load(cfg, tune_main).values()).head(60)   # 60 tuning clusters as a length reference


def n_tokens(spec):
    L = []
    for r in ref.itertuples(index=False):
        st = {k: getattr(r, k) for k in ("pct", "logfc", "neg_markers", "panel") if hasattr(r, k)}
        sy, us = render(spec, r.markers, **st)
        L.append(len(sy) + len(us))
    return round(float(np.mean(L)) / 4)


rows = []
for half in ("main", "swap"):
    for h in hist(half):
        rows.append({"half": half, "trial": h["trial"], "tuning_macro_f1": h["objective"],
                     "prompt_tokens": n_tokens(PromptSpec(**h["spec"]))})
B = pd.DataFrame(rows)
B.to_csv(out / "method_length.csv", index=False)
print("\n===== B. Prompt length vs tuning macro-F1 =====")
for half, x in B.groupby("half"):
    top = x.tuning_macro_f1.max()
    near = x[x.tuning_macro_f1 >= top - 0.02].sort_values("prompt_tokens").iloc[0]
    bestrow = x.sort_values(["tuning_macro_f1", "prompt_tokens"], ascending=[False, True]).iloc[0]
    print(f"{half}: best {top:.3f} at {bestrow.prompt_tokens} tokens; shortest within 0.02: "
          f"{near.tuning_macro_f1:.3f} at {near.prompt_tokens} tokens (trial {near.trial}); "
          f"Spearman length vs score rho = {spearmanr(x.prompt_tokens, x.tuning_macro_f1)[0]:.2f}")

if OFFLINE:
    sys.exit(0)

# ---------- C + D: held-out scoring of selected trials ----------
from llmanno.annotate import annotate
from llmanno.cli import _client
from llmanno.scoring import score

nrep = cfg["llm"]["n_repeats"]
budget, corr = [], []
for half, swap in (("main", False), ("swap", True)):
    _, test_ids = _split(cfg, swap)
    client = _client(cfg, test_ids)
    data = _load(cfg, test_ids)
    H = hist(half)
    memo = {}

    def heldout(spec_dict):
        k = json.dumps(spec_dict, sort_keys=True)
        if k not in memo:
            spec = PromptSpec(**spec_dict)
            memo[k] = float(np.mean([score(annotate(data[d], client, spec, nrep, resolve=True), mp)["macro_f1"]
                                     for d in test_ids]))
        return memo[k]

    for n in (10, 25, 50, 100):
        b = max(H[:n], key=lambda h: h["objective"])
        budget.append({"half": half, "trials": n, "best_trial": b["trial"], "tuning_macro_f1": b["objective"],
                       "heldout_macro_f1": heldout(b["spec"])})
        print(budget[-1], flush=True)
    srt = sorted(H, key=lambda h: h["objective"])
    pick = sorted({int(round(i)) for i in np.linspace(0, len(srt) - 1, 30)})
    for i in pick:
        h = srt[i]
        corr.append({"half": half, "trial": h["trial"], "tuning_macro_f1": h["objective"],
                     "heldout_macro_f1": heldout(h["spec"])})
    print(f"{half}: {len(pick)} sampled trials scored", flush=True)

C = pd.DataFrame(budget); C.to_csv(out / "method_budget.csv", index=False)
D = pd.DataFrame(corr); D.to_csv(out / "method_tuning_vs_heldout.csv", index=False)
print("\n===== C. Trial budget (held-out macro-F1 of best-so-far prompt) =====")
print(C.pivot_table(index="trials", columns="half", values=["tuning_macro_f1", "heldout_macro_f1"]).round(3).to_string())
print("\n===== D. Tuning vs held-out score, sampled trials =====")
for half, x in D.groupby("half"):
    rho, p = spearmanr(x.tuning_macro_f1, x.heldout_macro_f1)
    print(f"{half}: n = {len(x)}, Spearman rho = {rho:.2f} (P = {p:.1e}); mean gap tuning - held-out "
          f"{(x.tuning_macro_f1 - x.heldout_macro_f1).mean():+.3f}")
print("usage:", client.usage)
