"""Append section 9 (new results, Oct 12-13) to notebooks/all_results.ipynb. Idempotent: does nothing if
section 9 is already there. Close the notebook tab in VS Code first ("Don't Save"), then run:
  python scripts/add_nb_new.py
Reads saved results only; no LLM calls.
"""
import json
import sys

NB = sys.argv[1] if len(sys.argv) > 1 else "notebooks/all_results.ipynb"
TAG = "## 9 · New results"

CELLS = [
("markdown", """## 9 · New results (Oct 12–13): method analyses, label-free, Qwen3-8B, lung (HLCA), brain → lung transfer
All read saved results only (no LLM calls). Each part is skipped quietly if its files are missing."""),
("code", r'''import matplotlib.pyplot as plt, numpy as np
from scipy.stats import spearmanr, wilcoxon, mannwhitneyu
X = "results_full12_extpanel"
def rd(f): return pd.read_csv(f) if os.path.exists(f) else None
def mean_tab(t): return t.groupby("prompt", sort=False)[["macro_f1", "accuracy"]].mean().round(3)
def paired(t, a, b):
    w = t.pivot_table(index="dataset", columns="prompt", values="macro_f1")
    if a in w and b in w:
        d = (w[a] - w[b]).dropna()
        if len(d) and (d != 0).any():
            print(f"{a} vs {b}: better {(d > 0).sum()}/{len(d)}, mean {d.mean():+.3f}, Wilcoxon P = {wilcoxon(d).pvalue:.4f}")
print("ok")'''),
("markdown", "### 9a · Which setting of each prompt component do the optimized prompts choose?\nAll optimized prompts of the final search space: TPE seeds 0–2, random search seeds 0–2, 12 leave-one-cohort-out runs."),
("code", r'''A = rd(f"{X}/method_components.csv")
if A is not None:
    A = A.set_index(A.columns[0]); rows = []
    for c in A.columns:
        vc = A[c].astype(str).value_counts()
        rows.append({"component": c, "most chosen": vc.index[0], "share": f"{vc.iloc[0]}/{len(A)}",
                     "other choices": ", ".join(f"{k} ({v})" for k, v in vc.iloc[1:].items())})
    display(Markdown(f"**{len(A)} optimized prompts**")); display(pd.DataFrame(rows))'''),
("markdown", "### 9b · Prompt length vs tuning score, and 9c · how many trials are needed"),
("code", r'''B = rd(f"{X}/method_length.csv")
if B is not None:
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    for i, (h, x) in enumerate(B.groupby("half")):
        top = x.tuning_macro_f1.max(); near = x[x.tuning_macro_f1 >= top - 0.02].sort_values("prompt_tokens").iloc[0]
        ax[i].scatter(x.prompt_tokens, x.tuning_macro_f1, s=8, alpha=0.6)
        ax[i].scatter([near.prompt_tokens], [near.tuning_macro_f1], s=40, c="red", label="shortest within 0.02 of best")
        ax[i].set(title=f"{h}: Spearman rho = {spearmanr(x.prompt_tokens, x.tuning_macro_f1)[0]:.2f}",
                  xlabel="prompt length (tokens)", ylabel="tuning macro-F1"); ax[i].legend(fontsize=7)
        print(f"{h}: best {top:.3f}; shortest within 0.02: {near.tuning_macro_f1:.3f} at {near.prompt_tokens} tokens")
    plt.tight_layout(); plt.show()
C = rd(f"{X}/method_budget.csv")
if C is not None:
    display(Markdown("**Trial budget**: held-out macro-F1 of the best prompt found after N trials"))
    display(C.pivot_table(index="trials", columns="half", values=["tuning_macro_f1", "heldout_macro_f1"]).round(3))'''),
("markdown", "### 9d · Does a better tuning score mean a better held-out score?\n30 trials per split, spread over the tuning-score range, scored on the held-out cohorts."),
("code", r'''D = rd(f"{X}/method_tuning_vs_heldout.csv")
if D is not None:
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    for h, x in D.groupby("half"):
        rho, p = spearmanr(x.tuning_macro_f1, x.heldout_macro_f1)
        ax.scatter(x.tuning_macro_f1, x.heldout_macro_f1, s=12, label=f"{h}: rho {rho:.2f} (P {p:.1e})")
        print(f"{h}: n = {len(x)}, Spearman rho = {rho:.2f}, P = {p:.1e}, mean gap tuning - held-out {(x.tuning_macro_f1 - x.heldout_macro_f1).mean():+.3f}")
    lo = min(D.tuning_macro_f1.min(), D.heldout_macro_f1.min()); ax.plot([lo, 1], [lo, 1], "k:", lw=0.8)
    ax.set(xlabel="tuning macro-F1", ylabel="held-out macro-F1"); ax.legend(fontsize=7); plt.tight_layout(); plt.show()'''),
("markdown", "### 9e · Robustness: reworded instruction, sampling at temperature 0.7, and confidence\nTest only, no constrained re-query (same for every condition)."),
("code", r'''W = rd(f"{X}/method_wording.csv")
if W is not None:
    display(Markdown("**Wording** (mean macro-F1, 12 held-out cohorts)"))
    display(W.pivot_table(index="wording", columns="prompt", values="macro_f1").round(3))
S = rd(f"{X}/method_sampling.csv")
if S is not None:
    display(Markdown("**Sampling** (optimized prompt; temperature 0 vs 0.7 single samples and 5-sample majority vote)"))
    display(S[["temp0", "temp07_single_mean", "temp07_single_min", "temp07_majority5", "sample_agreement"]].mean().round(3).to_frame("mean"))
K = rd(f"{X}/method_confidence.csv")
if K is not None:
    k = K[(K.purity >= 0.6) & K.confidence.notna()].copy()
    k = k[k.truth.isin(["Exc", "Inh", "Oli", "OPC", "Ast", "Mic", "End", "VLMC/Per"])]; k["correct"] = k.pred == k.truth
    if k.correct.nunique() == 2:
        u = mannwhitneyu(k.loc[k.correct, "confidence"], k.loc[~k.correct, "confidence"])
        print(f"Confidence: {len(k)} clusters, accuracy {k.correct.mean():.3f}; mean confidence correct "
              f"{k.loc[k.correct, 'confidence'].mean():.2f} vs wrong {k.loc[~k.correct, 'confidence'].mean():.2f}; "
              f"AUROC {u.statistic / (k.correct.sum() * (~k.correct).sum()):.2f} (P = {u.pvalue:.1e})")
        for th in (0.7, 0.8, 0.9):
            f = k.confidence < th
            print(f"  flag confidence < {th}: {f.mean():.1%} flagged, {(f & ~k.correct).sum()}/{(~k.correct).sum()} errors caught, "
                  f"accuracy of the rest {k.loc[~f, 'correct'].mean():.3f}")'''),
("markdown", "### 9f · Label-free optimization (no reference labels during tuning) vs supervised\nCore search space, constrained re-query, 12 held-out cohorts."),
("code", r'''t = [rd(f"results_full12_labelfree/test_scores_{h}_resolve.csv") for h in ("main", "swap")]
t = [x for x in t if x is not None]
if t:
    t = pd.concat(t); display(mean_tab(t))
    paired(t, "optimized_label_free", "default"); paired(t, "optimized_label_free", "optimized")'''),
("markdown", "### 9g · Qwen3-8B with its own optimized prompt (same final method, same clusters)\nThe prompt transferred from Qwen3-32B gave Qwen3-8B no gain (0.53 → 0.52)."),
("code", r'''def model_scores(d, model):
    t = []
    for h in ("main", "swap"):
        r, c = rd(f"{d}/test_scores_{h}_resolve.csv"), rd(f"{d}/test_scores_{h}_check.csv")
        if r is not None: t.append(r)
        if c is not None: t.append(c[c.prompt.str.contains("check")])
    if not t: return None
    t = pd.concat(t); t["model"] = model; return t
q8, q32 = model_scores("results_full12_extpanel_qwen8b", "Qwen3-8B"), model_scores(X, "Qwen3-32B")
if q8 is not None:
    display(Markdown("**Qwen3-8B, 12 held-out cohorts**")); display(mean_tab(q8))
    paired(q8, "optimized", "default"); paired(q8, "optimized", "baseline")
    both = pd.concat([x for x in (q8, q32) if x is not None])
    m = both.groupby(["prompt", "model"], sort=False).macro_f1.mean().unstack()
    m.plot.bar(figsize=(6, 3.2), ylabel="macro-F1 (12 held-out cohorts)", rot=0); plt.ylim(0, 1); plt.tight_layout(); plt.show()
    display(m.round(3))'''),
("markdown", "### 9h · Second tissue: human lung (HLCA core, public), 11 studies by lab, 14 classes\nTune on group A (L1–L4) → test on group B (L5–L11), then swap. Same final method, Qwen3-32B."),
("code", r'''lung = model_scores("results_hlca", "Qwen3-32B")
if lung is not None:
    display(mean_tab(lung)); paired(lung, "optimized", "default"); paired(lung, "optimized", "baseline")
    w = lung.pivot_table(index=["dataset", "name"], columns="prompt", values="macro_f1")
    w = w.reindex(sorted(w.index, key=lambda i: int(i[0][1:])))
    display(Markdown("**Per study (macro-F1, each study scored when held out)**")); display(w.round(3))
    w.droplevel(1).plot(marker="o", figsize=(7, 3.2), ylabel="macro-F1", rot=0); plt.ylim(0, 1); plt.tight_layout(); plt.show()
if os.path.exists("hlca_markers_log.txt"):
    print("".join(l for l in open("hlca_markers_log.txt") if "median purity" in l))'''),
("markdown", "### 9i · Brain → lung transfer: brain-optimized prompt design applied to lung without re-tuning"),
("code", r'''T = rd("results_hlca/transfer_brain_to_lung.csv")
if T is not None:
    m = T.groupby("prompt")[["macro_f1", "accuracy"]].mean().round(3).sort_values("macro_f1"); display(m)
    for a in [p for p in T.prompt.unique() if p.startswith("brain")]:
        paired(T, a, "default"); paired(T, a, "lung-optimized")
    m.macro_f1.plot.barh(figsize=(6, 2.6), xlabel="macro-F1 (11 lung studies)"); plt.xlim(0, 1); plt.tight_layout(); plt.show()'''),
("markdown", "### 9j · Key numbers in one table (for the slides, manuscript and report)"),
("code", r'''rows = []
def add(name, t, p):
    if t is not None and p in set(t.prompt):
        x = t[t.prompt == p]; rows.append({"result": name, "macro_f1": x.macro_f1.mean(), "accuracy": x.accuracy.mean(), "n": len(x)})
add("Qwen3-8B default", q8, "default"); add("Qwen3-8B own optimized", q8, "optimized"); add("Qwen3-8B final pipeline", q8, "optimized+check")
add("Lung GPTCelltype prompt", lung, "baseline"); add("Lung default", lung, "default"); add("Lung optimized", lung, "optimized"); add("Lung final pipeline", lung, "optimized+check")
if T is not None:
    for p in [p for p in T.prompt.unique() if p.startswith("brain")]: add(f"Lung, {p}", T, p)
display(pd.DataFrame(rows).round(3))'''),
]


def cell(kind, src):
    lines = src.split("\n")
    s = [l + "\n" for l in lines[:-1]] + [lines[-1]]
    c = {"cell_type": kind, "metadata": {}, "source": s}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


nb = json.load(open(NB))
if any(TAG in "".join(c.get("source", [])) for c in nb["cells"]):
    print("already")
else:
    nb["cells"] += [cell(k, s) for k, s in CELLS]
    json.dump(nb, open(NB, "w"), indent=1)
    print(f"ok: {len(CELLS)} cells added, notebook now {len(nb['cells'])} cells")
