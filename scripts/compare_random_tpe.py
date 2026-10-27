"""Random search vs TPE in the final search space (main split, 3 seeds each).

Tuning score  = best macro-F1 on D1-D6 during the search (optimize_history_macro_f1_main.json).
Held-out score = macro-F1 of the 'optimized' prompt on D7-D12 with constrained re-query
(test_scores_main_resolve.csv), before the marker-consistency check.
Writes results_full12_extpanel_random_s0/random_vs_tpe_final.csv and prints a summary.
"""
import json
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon

RUNS = {("TPE", 0): "results_full12_extpanel", ("TPE", 1): "results_full12_extpanel_seed1",
        ("TPE", 2): "results_full12_extpanel_seed2",
        ("Random", 0): "results_full12_extpanel_random_s0", ("Random", 1): "results_full12_extpanel_random_s1",
        ("Random", 2): "results_full12_extpanel_random_s2"}

rows, per = [], []
for (m, s), d in RUNS.items():
    h, t = Path(d) / "optimize_history_macro_f1_main.json", Path(d) / "test_scores_main_resolve.csv"
    if not (h.exists() and t.exists()):
        print(f"missing: {m} seed {s} ({d})")
        continue
    hist = json.loads(h.read_text())
    obj = [x["objective"] for x in hist]
    best_trial = next(i for i, v in enumerate(obj) if v == max(obj))
    tab = pd.read_csv(t)
    opt = tab[tab.prompt == "optimized"]
    rows.append({"search": m, "seed": s, "trials": len(obj), "tuning_best": max(obj), "trial_of_best": best_trial,
                 "heldout_macro_f1": opt.macro_f1.mean(), "heldout_accuracy": opt.accuracy.mean()})
    per += [{"search": m, "seed": s, "dataset": r.dataset, "macro_f1": r.macro_f1} for r in opt.itertuples()]

res = pd.DataFrame(rows)
out = Path("results_full12_extpanel_random_s0")
out.mkdir(exist_ok=True)
res.to_csv(out / "random_vs_tpe_final.csv", index=False)
pd.DataFrame(per).to_csv(out / "random_vs_tpe_final_per_cohort.csv", index=False)
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 20)
print(res.round(3).to_string(index=False))
print("\nMean over seeds:")
print(res.groupby("search")[["tuning_best", "heldout_macro_f1", "heldout_accuracy", "trial_of_best"]].agg(["mean", "std"]).round(3))
p = pd.DataFrame(per)
if set(p.search) == {"TPE", "Random"}:
    w = p.groupby(["search", "dataset"]).macro_f1.mean().unstack(0).dropna()
    if len(w) >= 5 and (w.TPE != w.Random).any():
        print(f"\nPer cohort (seed mean), TPE better in {(w.TPE > w.Random).sum()}/{len(w)}, "
              f"paired Wilcoxon P = {wilcoxon(w.TPE, w.Random).pvalue:.3f}")
