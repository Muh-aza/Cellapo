"""Make all paper figures that the available results allow.
Usage: python scripts/make_figures.py [results_dir]   (default results_full12)
Skips any figure whose input files do not exist yet; rerun later to add them."""
import glob, json, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

R = sys.argv[1] if len(sys.argv) > 1 else "results_full12"
F = f"{R}/figures"; os.makedirs(F, exist_ok=True)
plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
COL = {"baseline": "#9aa5b1", "default": "#5b8def", "optimized": "#d9822b"}
ORDER = ["baseline", "default", "optimized"]
made = []

from figterms import relabel
def save(name):
    relabel(plt.gcf()); plt.tight_layout(); plt.savefig(f"{F}/{name}.png", bbox_inches="tight"); plt.savefig(f"{F}/{name}.pdf", bbox_inches="tight"); plt.close("all"); made.append(name)

def bars(t, title, name):
    w = t.pivot_table(index="name", columns="prompt", values="macro_f1")
    w = w[[c for c in ORDER if c in w]]
    ax = w.plot.bar(figsize=(max(6, 0.9 * len(w) + 2), 3.6), color=[COL[c] for c in w.columns], width=0.8)
    ax.set_ylim(0, 1.05); ax.set_ylabel("macro-F1 (held-out)"); ax.set_xlabel(""); ax.set_title(title)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1)); plt.xticks(rotation=30, ha="right")
    save(name)

# Fig 2: held-out main (+ swap) per cohort, and the mean
parts = [pd.read_csv(f).assign(split=h) for h in ("main", "swap") if os.path.exists(f := f"{R}/test_scores_{h}_resolve.csv")]
if parts:
    t = pd.concat(parts)
    bars(t, "Annotation performance on each unseen cohort, by prompt", "fig2a_heldout_per_cohort")
    m = t.groupby("prompt")[["macro_f1", "accuracy", "partial_credit"]].mean().reindex(ORDER).dropna()
    ax = m.T.plot.bar(figsize=(5, 3.3), color=[COL[c] for c in m.index], width=0.8)
    ax.set_ylim(0, 1.12); ax.set_ylabel("mean over held-out cohorts"); plt.xticks(rotation=0)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1)); ax.set_title("Prompt optimization improves annotation of unseen cohorts")
    for c in ax.containers: ax.bar_label(c, fmt="%.2f", fontsize=7)
    save("fig2b_heldout_mean")

# Fig 3: optimization trajectory, all seeds
hs = {"seed 0": f"{R}/optimize_history_macro_f1_main.json"}
hs.update({f"seed {s}": f"{R}_seed{s}/optimize_history_macro_f1_main.json" for s in (1, 2)})
hs = {k: v for k, v in hs.items() if os.path.exists(v)}
if hs:
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    for i, (k, f) in enumerate(hs.items()):
        o = pd.Series([x["objective"] for x in json.load(open(f))])
        ax.scatter(o.index, o, s=6, alpha=0.35, color=f"C{i}")
        ax.plot(o.cummax(), lw=2, color=f"C{i}", label=f"{k} (best {o.max():.3f})")
    ax.set_xlabel("trial"); ax.set_ylabel("macro-F1 (tuning cohorts)"); ax.legend(frameon=False)
    ax.set_title("Bayesian (TPE) search: best prompt score over trials"); save("fig3_trajectory_seeds")

# Fig 4a: category importance (optimizer)   Fig 4b: held-out ablation
f = f"{R}/analysis/main/A1_category_importance.csv"
if os.path.exists(f):
    a = pd.read_csv(f, index_col=0).set_index("category")["importance"].sort_values()
    ax = a.plot.barh(figsize=(5.5, 3.2), color="#d9822b"); ax.set_xlabel("spread of mean macro-F1 across options")
    ax.set_ylabel(""); ax.set_title("Influence of each prompt component on tuning performance"); save("fig4a_category_importance")
f = f"{R}/ablation_main.csv"
if os.path.exists(f):
    t = pd.read_csv(f); best = t[t.category == "best"].macro_f1.iloc[0]; t = t[t.category != "best"]
    m = t.groupby("category")["drop_vs_best"].mean().sort_values()
    col = ["#d9822b" if c in ("n_markers", "few_shot", "expr_stats") else "#5b8def" if c in ("reasoning", "instruction", "self_check") else "#9aa5b1" for c in m.index]
    ax = m.plot.barh(figsize=(5.5, 3.2), color=col); ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("mean drop in held-out macro-F1 when changed"); ax.set_ylabel("")
    ax.set_title(f"Ablation: performance loss when one component is changed (best = {best:.2f})"); save("fig4b_ablation")
    mk = t[t.category == "n_markers"][["option", "macro_f1"]].copy()
    mk = pd.concat([mk, pd.DataFrame({"option": [None], "macro_f1": [best]})])
    import ast
    bestspec = json.load(open(f"{R}/best_prompt_macro_f1_main.json"))
    mk["option"] = mk["option"].fillna(str(bestspec["n_markers"])).astype(int)
    mk = mk.sort_values("option")
    fig, ax = plt.subplots(figsize=(3.4, 3)); ax.plot(mk.option, mk.macro_f1, "o-", color="#d9822b")
    ax.set_xlabel("number of marker genes"); ax.set_ylabel("held-out macro-F1"); ax.set_title("Effect of the number of marker genes")
    save("fig4c_marker_dose_response")

# Fig 5: leave-one-cohort-out
fs = glob.glob(f"{R}/test_scores_loco_D*_resolve.csv")
if fs:
    bars(pd.concat(pd.read_csv(x) for x in fs), f"Leave-one-cohort-out validation ({len(fs)} cohorts)", "fig5_loco")

# Fig 6: per cell type, AD vs control
for name, fn, title in []:   # fig6 is now made by make_figures2.py from the ask-again annotations (all 12 cohorts)
    f = f"{R}/analysis/main/{fn}.csv"
    if os.path.exists(f):
        a = pd.read_csv(f, index_col=0); a = a[[c for c in ORDER if c in a]]
        ax = a.plot.bar(figsize=(6, 3.2), color=[COL[c] for c in a.columns], width=0.8)
        ax.set_ylim(0, 1.05); ax.set_xlabel(""); ax.set_title(title); plt.xticks(rotation=0)
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1)); save(name)

print("made:", ", ".join(made) if made else "nothing yet"); print("folder:", F)
