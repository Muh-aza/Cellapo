"""Robustness of the final method (no LLM calls; reads saved results only).
  a  Leave-one-cohort-out: tune on 11 cohorts, test the left-out one (final search space, + re-query)
  b  Optimizer seed: seeds 0/1/2, tune D1-D6, test D7-D12
  c  Clustering resolution: final pipeline (tuned at Leiden 1.0, no re-tuning) on clusters from Leiden 0.5 / 1.0 / 2.0, 12 held-out cohorts
  python scripts/robustness.py          -> results_full12/figures/fig8_robustness.png/.pdf, results_full12_extpanel/robustness.csv
Panels whose runs are not finished are drawn with what exists and marked in the printout."""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figterms import relabel

R = "results_full12"; X = R + "_extpanel"; F = f"{R}/figures"; os.makedirs(F, exist_ok=True)
plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
COL = {"baseline": "#9aa5b1", "default": "#5b8def", "optimized": "#a8521a"}
num = lambda d: int(str(d)[1:])


def stats(d):
    from scipy.stats import wilcoxon
    d = np.asarray(d, float); rng = np.random.default_rng(0)
    boot = [rng.choice(d, len(d)).mean() for _ in range(10000)]
    p = wilcoxon(d).pvalue if len(d) >= 6 and np.any(d != 0) else float("nan")
    return f"wins {int((d > 0).sum())}/{len(d)}, mean {d.mean():+.3f} [95% CI {np.percentile(boot, 2.5):+.3f}, {np.percentile(boot, 97.5):+.3f}], Wilcoxon p = {p:.4f}"


def read(fs):
    fs = [f for f in fs if os.path.exists(f)]
    return pd.concat([pd.read_csv(f) for f in fs]) if fs else None


out = []
fig, ax = plt.subplots(1, 3, figsize=(13, 3.4), gridspec_kw={"width_ratios": [3.2, 1.3, 1.3]})

# a: LOCO
t = read(glob.glob(f"{X}/test_scores_loco_D*_resolve.csv"))
if t is not None:
    w = t.pivot_table(index="dataset", columns="prompt", values="macro_f1")
    w = w.loc[sorted(w.index, key=num), [c for c in COL if c in w]]
    w.plot.bar(ax=ax[0], color=[COL[c] for c in w], width=0.8, rot=0)
    ax[0].set_ylim(0, 1.05); ax[0].set_ylabel("macro-F1 (held-out)"); ax[0].set_xlabel("Left-out cohort")
    ax[0].set_title(f"Leave-one-cohort-out ({len(w)} of 12 cohorts)")
    ax[0].legend(frameon=False, fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    print(f"== a. LOCO, final search space ({len(w)} of 12 cohorts) ==\n" + w.round(3).T.to_string())
    print("mean: " + str(w.mean().round(3).to_dict()))
    for o in ("default", "baseline"):
        if o in w: print(f"  optimized vs {o}: " + stats(w.optimized - w[o]))
    first = read(glob.glob(f"{R}/test_scores_loco_D*_resolve.csv"))
    if first is not None:
        f1 = first[first.prompt == "optimized"].set_index("dataset").macro_f1
        both = pd.concat([w.optimized.rename("final"), f1.rename("first")], axis=1).dropna()
        print(f"  final vs first search space, same cohorts ({len(both)}): " + stats(both["final"] - both["first"]))
    out += [{"test": "LOCO", "setting": c, "macro_f1": w[c].mean(), "n": len(w)} for c in w]

# b: seeds
rows = []
for s, d in ((0, X), (1, X + "_seed1"), (2, X + "_seed2")):
    t = read([f"{d}/test_scores_main_resolve.csv"])
    h = f"{d}/optimize_history_macro_f1_main.json"
    tune = max(x["objective"] for x in json.load(open(h))) if os.path.exists(h) else np.nan
    if t is not None:
        t = t[t.prompt == "optimized"]
        rows += [{"seed": f"seed {s}", "dataset": r.dataset, "macro_f1": r.macro_f1, "tune": tune} for r in t.itertuples()]
if rows:
    s = pd.DataFrame(rows); m = s.groupby("seed", sort=False).macro_f1.mean()
    ax[1].bar(range(len(m)), m.values, color="#a8521a", width=0.6)
    for i, k in enumerate(m.index):
        y = s[s.seed == k].macro_f1.values
        ax[1].scatter(np.full(len(y), i) + np.linspace(-0.15, 0.15, len(y)), y, s=10, color="k", zorder=3)
        ax[1].text(i, 1.02, f"{m[k]:.2f}", ha="center", fontsize=8)
    ax[1].set_xticks(range(len(m)), m.index); ax[1].set_ylim(0, 1.08); ax[1].set_ylabel("macro-F1 (held-out D7–D12)")
    ax[1].set_title("Optimizer seed")
    print("\n== b. Seeds (held-out D7-D12, + re-query) ==\n" + s.pivot_table(index="seed", columns="dataset", values="macro_f1", sort=False).round(3).to_string())
    print("mean per seed: " + str(m.round(3).to_dict()) + f"   s.d. across seeds: {m.std():.3f}")
    print("best tuning score per seed: " + str(s.groupby('seed', sort=False).tune.first().round(3).to_dict()))
    out += [{"test": "seed", "setting": k, "macro_f1": v, "n": int((s.seed == k).sum())} for k, v in m.items()]
    if len(m) < 3: print("  (seeds still running: " + ", ".join(sorted({'seed 1', 'seed 2'} - set(m.index))) + ")")

# c: clustering resolution
rows = []
for name, d in (("Leiden 0.5", "results_res05"), ("Leiden 1.0\n(tuned)", X), ("Leiden 2.0", "results_res20")):
    t = read(glob.glob(f"{d}/test_scores_[ms]*_check.csv"))
    if t is not None:
        rows.append({"resolution": name, "macro_f1": t.macro_f1.mean(), "accuracy": t.accuracy.mean(), "n": t.dataset.nunique()})
if rows:
    c = pd.DataFrame(rows).set_index("resolution")
    c[["macro_f1", "accuracy"]].plot.bar(ax=ax[2], color=["#a8521a", "#e8a465"], width=0.75, rot=0)
    for b in ax[2].containers: ax[2].bar_label(b, fmt="%.2f", fontsize=7)
    ax[2].set_ylim(0, 1.08); ax[2].set_xlabel(""); ax[2].set_ylabel("mean over held-out cohorts")
    ax[2].set_title("Clustering resolution"); ax[2].legend(frameon=False, fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    print("\n== c. Clustering resolution (final pipeline, held-out cohorts) ==\n" + c.round(3).to_string())
    out += [{"test": "resolution", "setting": k, "macro_f1": r.macro_f1, "accuracy": r.accuracy, "n": r.n} for k, r in c.iterrows()]

for a, l in zip(ax, "abc"):
    a.text(-0.12 if l == "a" else -0.3, 1.08, l, transform=a.transAxes, fontsize=12, fontweight="bold")
relabel(fig); plt.tight_layout()
for e in ("png", "pdf"): fig.savefig(f"{F}/fig8_robustness.{e}", bbox_inches="tight")
pd.DataFrame(out).to_csv(f"{X}/robustness.csv", index=False)
print(f"\nfigure: {F}/fig8_robustness.png   table: {X}/robustness.csv")
