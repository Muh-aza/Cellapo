"""Extra figures and tables (no LLM calls): ask-again, extended search, confusion, panel, L2, DSPy.
Usage: python scripts/make_figures2.py [results_dir]   (default results_full12)
Writes <results>/figures/fig7*.png/.pdf; skips anything whose inputs are not ready yet."""
import glob, json, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = sys.argv[1] if len(sys.argv) > 1 else "results_full12"
E, P, D, L2 = R + "_ext", R + "_panel", R + "_dspy", "results_l2v2"
F = f"{R}/figures"; os.makedirs(F, exist_ok=True)
plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
CL = ["Exc", "Inh", "Oli", "OPC", "Ast", "Mic", "End", "VLMC/Per"]
L2C = ["L2/3 IT", "L4/5 IT", "L6 IT", "L5 ET", "L5/6 NP", "L6 CT", "L6b", "PVALB", "Chandelier", "SST", "VIP", "LAMP5",
       "PAX6", "Ast", "Oli", "OPC", "Mic", "End", "Per", "SMC", "Fib", "T cell", "CAM"]
made, skipped = [], []


from figterms import relabel
def save(name):
    relabel(plt.gcf()); plt.tight_layout(); plt.savefig(f"{F}/{name}.png", bbox_inches="tight"); plt.savefig(f"{F}/{name}.pdf", bbox_inches="tight"); plt.close("all"); made.append(name)


def csv(*fs):
    fs = [f for f in fs if os.path.exists(f)]
    return pd.concat([pd.read_csv(f) for f in fs]) if fs else None


def ann(pattern, classes):
    fs = sorted(glob.glob(pattern))
    if not fs:
        return None
    a = pd.concat([pd.DataFrame(json.load(open(f))) for f in fs], ignore_index=True)
    return a[(a.purity >= 0.6) & a.truth.isin(classes)]


def stats(d):
    from scipy.stats import wilcoxon
    rng = np.random.default_rng(0)
    boot = [rng.choice(d, len(d)).mean() for _ in range(10000)]
    p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    return f"wins {int((d > 0).sum())}/{len(d)}, mean gain {d.mean():+.3f} [95% CI {np.percentile(boot, 2.5):+.3f}, {np.percentile(boot, 97.5):+.3f}], Wilcoxon p = {p:.4f}"


# fig2c HEADLINE: default vs hand-made vs our searches; final = extended + panel. 12 cohorts, + ask-again
X = R + "_extpanel"
def col(files, prompt, metric):
    t = csv(*files)
    return None if t is None else t[t.prompt == prompt].set_index("dataset")[metric]
HH = ("main", "swap")
H = {}
for m in ("macro_f1", "accuracy"):
    parts = {"default": col([f"{R}/test_scores_{h}_resolve.csv" for h in HH], "default", m),
             "best hand-made": col([f"{R}/test_scores_{h}_handmade.csv" for h in HH], "handmade", m),
             "optimized (main search)": col([f"{R}/test_scores_{h}_resolve.csv" for h in HH], "optimized", m),
             "optimized (extended)": col([f"{E}/test_scores_{h}_resolve.csv" for h in HH], "optimized", m),
             "optimized (extended + panel)": col([f"{X}/test_scores_{h}_resolve.csv" for h in HH], "optimized", m),
             "final: + panel check": col([f"{X}/test_scores_{h}_check.csv" for h in HH], "optimized+check", m)}
    parts = {k2: v for k2, v in parts.items() if v is not None}
    if len(parts) >= 2:
        H[m] = pd.DataFrame(parts).dropna()
if H:
    print("\n== HEADLINE: held-out cohorts, all prompts + ask-again ==")
    for m, w in H.items():
        print(f"\n{m}  ({len(w)} cohorts)\n" + w.mean().round(3).to_string())
        fin = [c for c in w.columns if "optimized" in c or "final" in c][-1]
        for other in [c for c in w.columns if c != fin]:
            if len(w) >= 6: print(f"  {fin} vs {other}: " + stats((w[fin] - w[other]).values))
    mm = pd.DataFrame({m: w.mean() for m, w in H.items()})
    ax = mm.T.plot.bar(figsize=(7, 3.3), color=["#5b8def", "#9aa5b1", "#f6dcc2", "#f2c9a0", "#e8a465", "#a8521a"][: mm.shape[0]], width=0.86)
    for c in ax.containers: ax.bar_label(c, fmt="%.2f", fontsize=6)
    ax.set_ylim(0, 1.05); ax.set_ylabel("mean over 12 held-out cohorts"); ax.set_xlabel(""); plt.xticks(rotation=0)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1), fontsize=7); ax.set_title("Stepwise gains of the annotation pipeline on 12 unseen cohorts")
    save("fig2c_headline")
else:
    skipped.append("fig2c headline")

# fig6a/6b: per cell type and disease strata, all 3 prompts with ask-again, all 12 held-out cohorts
ORD = ["baseline", "default", "main search", "final method"]
COLS = {"baseline": "#9aa5b1", "default": "#5b8def", "main search": "#e8b07a", "final method": "#a8521a"}
A = {"baseline": ann(f"{R}/annotations/[ms]*_resolve/baseline_D*.json", CL),
     "default": ann(f"{R}/annotations/[ms]*_resolve/default_D*.json", CL),
     "main search": ann(f"{R}/annotations/[ms]*_resolve/optimized_D*.json", CL),
     "final method": ann(f"{R}_extpanel/annotations/[ms]*_check/optimized_D*.json", CL)}
A = {p: a for p, a in A.items() if a is not None and len(a)}
if A:
    t = pd.DataFrame({p: a.assign(ok=a.truth == a.pred).groupby("truth").ok.mean() for p, a in A.items()})
    t = t.reindex([c for c in CL if c in t.index]); n = A[list(A)[-1]].truth.value_counts()
    ax = t.plot.bar(figsize=(6.5, 3.2), color=[COLS[c] for c in t.columns], width=0.8)
    ax.set_xticklabels([f"{c}\n(n={n.get(c, 0)})" for c in t.index], rotation=0)
    ax.set_ylim(0, 1.05); ax.set_ylabel("cluster accuracy"); ax.set_xlabel(""); ax.set_title("Annotation accuracy per major cell class (12 unseen cohorts)")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1)); save("fig6a_per_cell_type")
    print("\n== Accuracy per cell type (12 cohorts, + ask-again) ==\n" + t.round(2).to_string())
    def DX(v):   # cohorts name diagnoses differently; harmonize, drop other dementias / unknown
        v = str(v).strip().lower()
        if "mci" in v or "mild cognitive" in v: return "MCI"
        if "alzheimer" in v or v in ("ad", "ad dementia"): return "AD"
        if any(k in v for k in ("control", "unaffected", "healthy", "nci", "no cognitive")) or v in ("ct", "ctrl", "non-ad", "nonad"): return "Control"
        return None
    rows = []
    for p, a in A.items():
        for r in a.itertuples():
            st = r.strata if isinstance(getattr(r, "strata", None), dict) else {}
            for k2 in ("diagnosis", "braak"):
                for v, c in (st.get(k2) or {}).items():
                    v = DX(v) if k2 == "diagnosis" else str(v)
                    if v: rows.append({"prompt": p, "stratum": k2, "value": v, "n": c, "ok": c * (r.truth == r.pred)})
    if rows:
        d = pd.DataFrame(rows).groupby(["stratum", "value", "prompt"])[["n", "ok"]].sum()
        d = (d.ok / d.n).unstack("prompt")[[p for p in ORD if p in A]]
        print("\n== Cell-weighted accuracy by diagnosis / Braak stage (+ ask-again) ==\n" + d.round(3).to_string())
        if "diagnosis" in d.index.get_level_values(0):
            x = d.loc["diagnosis"].reindex([v for v in ("Control", "MCI", "AD") if v in d.loc["diagnosis"].index]); ax = x.plot.bar(figsize=(5, 3), color=[COLS[c] for c in x.columns], width=0.8)
            ax.set_ylim(0, 1.05); ax.set_xlabel(""); plt.xticks(rotation=0); ax.set_title("Annotation accuracy by clinical diagnosis")
            ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1)); save("fig6b_diagnosis")
else:
    skipped.append("fig6 per cell type")

# fig7a: ask-again, before vs after (main + swap, mean over held-out cohorts)
b, a = csv(f"{R}/test_scores_main.csv", f"{R}/test_scores_swap.csv"), csv(f"{R}/test_scores_main_resolve.csv", f"{R}/test_scores_swap_resolve.csv")
if b is not None and a is not None:
    order = [p for p in ("baseline", "default", "optimized") if p in set(b.prompt) & set(a.prompt)]
    m = pd.DataFrame({"before": b.groupby("prompt").macro_f1.mean(), "after ask-again": a.groupby("prompt").macro_f1.mean()}).loc[order]
    ax = m.plot.bar(figsize=(4.6, 3.2), color=["#bcc6d0", "#d9822b"], width=0.75)
    for c in ax.containers: ax.bar_label(c, fmt="%.2f", fontsize=7)
    ax.set_ylim(0, 1.05); ax.set_ylabel("macro-F1 (held-out, 12 cohorts)"); ax.set_xlabel(""); plt.xticks(rotation=0)
    ax.set_title("Constrained re-query of out-of-vocabulary predictions"); ax.legend(frameon=False, fontsize=7)
    save("fig7a_ask_again")
    print("\n== Ask-again (mean macro-F1 over held-out cohorts) ==\n" + m.round(3).to_string())
else:
    skipped.append("fig7a ask-again")

# fig7b: extended search, dose-response of n_markers and few_shot on held-out cohorts
f = f"{E}/ablation_main.csv"
if os.path.exists(f) and os.path.exists(f"{E}/best_prompt_macro_f1_main.json"):
    t = pd.read_csv(f); ref = t[t.category == "best"].macro_f1.iloc[0]; best = json.load(open(f"{E}/best_prompt_macro_f1_main.json"))
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.8), sharey=True)
    for ax, cat, lab in zip(axes, ("n_markers", "few_shot"), ("number of marker genes", "number of worked examples")):
        s = pd.concat([t[t.category == cat][["option", "macro_f1"]], pd.DataFrame([{"option": best[cat], "macro_f1": ref}])])
        s["option"] = s.option.astype(int); s = s.sort_values("option")
        ax.plot(s.option, s.macro_f1, "o-", color="#d9822b"); ax.set_xticks(s.option); ax.set_xlabel(lab)
        for x, y in zip(s.option, s.macro_f1): ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=7)
    axes[0].set_ylabel("macro-F1 (held-out D7–D12)"); axes[0].set_ylim(0.5, 0.95)
    fig.suptitle("Sensitivity to marker-gene number and in-context examples (other components fixed)", fontsize=9)
    save("fig7b_dose_response")
else:
    skipped.append("fig7b dose-response")

# fig7c: extended vs main search, per held-out cohort (needs main + swap of both)
m0, e0 = csv(f"{R}/test_scores_main.csv", f"{R}/test_scores_swap.csv"), csv(f"{E}/test_scores_main.csv", f"{E}/test_scores_swap.csv")
if m0 is not None and e0 is not None:
    w = pd.DataFrame({"main search": m0[m0.prompt == "optimized"].set_index("dataset").macro_f1,
                      "extended search": e0[e0.prompt == "optimized"].set_index("dataset").macro_f1,
                      "default": e0[e0.prompt == "default"].set_index("dataset").macro_f1}).dropna()
    w = w.loc[sorted(w.index, key=lambda x: int(x[1:]))]
    ax = w[["default", "main search", "extended search"]].plot.bar(figsize=(7, 3), color=["#5b8def", "#e8b07a", "#d9822b"], width=0.8)
    ax.set_ylim(0, 1.05); ax.set_ylabel("macro-F1 (held-out)"); ax.set_xlabel(""); plt.xticks(rotation=0)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1)); ax.set_title(f"Extended vs main search space, per unseen cohort (n = {len(w)})")
    save("fig7c_extended_per_cohort")
    print(f"\n== Extended search, {len(w)} held-out cohorts ==\n" + w.mean().round(3).to_string())
    if len(w) >= 6:
        print("extended vs default:     " + stats((w["extended search"] - w["default"]).values))
        print("extended vs main search: " + stats((w["extended search"] - w["main search"]).values))
else:
    skipped.append("fig7c extended per cohort")

# fig7d: confusion matrix, optimized prompt + ask-again, all held-out clusters
a = ann(f"{R}_extpanel/annotations/[ms]*_check/optimized_D*.json", CL)
if a is None or not len(a): a = ann(f"{R}/annotations/[ms]*_resolve/optimized_D*.json", CL)
if a is not None and len(a):
    cols = CL + sorted(set(a.pred) - set(CL))
    cm = pd.crosstab(a.truth, a.pred).reindex(index=[c for c in CL if c in set(a.truth)], columns=cols, fill_value=0)
    cm = cm.loc[:, cm.sum(axis=0) > 0]; frac = cm.div(cm.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(0.55 * cm.shape[1] + 2, 0.5 * cm.shape[0] + 1.2))
    ax.imshow(frac.values, cmap="Oranges", vmin=0, vmax=1)
    ax.set_xticks(range(cm.shape[1]), cm.columns, rotation=45, ha="right"); ax.set_yticks(range(cm.shape[0]), cm.index)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm.values[i, j]: ax.text(j, i, cm.values[i, j], ha="center", va="center", fontsize=7, color="white" if frac.values[i, j] > 0.6 else "black")
    ax.set_xlabel("LLM answer"); ax.set_ylabel("true class"); ax.set_title("Confusion matrix of the final method (held-out clusters, 12 cohorts)")
    save("fig7d_confusion")
else:
    skipped.append("fig7d confusion")

# fig7e: per-class accuracy, main run vs panel run (optimized + ask-again, held-out)
rows = {}
halves = [h for h in ("main", "swap") if glob.glob(f"{P}/annotations/{h}_resolve/optimized_D*.json")]   # same cohorts for both
for name, d, suf in (("main search", R, "_resolve"), ("+ panel option", P, "_resolve"), ("final method (+ panel check)", X, "_check")):
    a = ann(f"{d}/annotations/[{''.join(sorted(set(h[0] for h in halves)))}]*{suf}/optimized_D*.json", CL) if halves else None
    if a is not None and len(a): rows[name] = a.assign(ok=a.truth == a.pred).groupby("truth").ok.mean()
if len(rows) >= 2:
    t = pd.DataFrame(rows).reindex([c for c in CL if c in pd.DataFrame(rows).index])
    ax = t.plot.bar(figsize=(5.5, 3), color=["#e8b07a", "#7a4fd9", "#a8521a"][:len(rows)], width=0.8)
    ax.set_ylim(0, 1.05); ax.set_ylabel("cluster accuracy (held-out)"); ax.set_xlabel(""); plt.xticks(rotation=0)
    ax.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1, 1)); ax.set_title("Canonical marker panel and marker-consistency check: accuracy per class")
    save("fig7e_panel_per_class")
    print("\n== Accuracy per class: main vs panel ==\n" + t.round(2).to_string())
    pm = csv(*[f"{R}/test_scores_{h}_resolve.csv" for h in halves]); pp = csv(*[f"{P}/test_scores_{h}_resolve.csv" for h in halves])
    if pm is not None and pp is not None:
        w = pd.DataFrame({"main run": pm[pm.prompt == "optimized"].set_index("dataset").macro_f1,
                          "with panel": pp[pp.prompt == "optimized"].set_index("dataset").macro_f1}).dropna()
        print(f"\n== Panel vs main run, macro-F1 per held-out cohort (+ ask-again) ==\n" + w.loc[sorted(w.index, key=lambda x: int(x[1:]))].round(3).T.to_string())
        if len(w) >= 6: print("panel vs main run: " + stats((w["with panel"] - w["main run"]).values))
    for h in halves:
        for name, d in (("main run", R), ("with panel", P)):
            a = ann(f"{d}/annotations/{h}_resolve/optimized_D*.json", ["Inh"])
            if a is not None and len(a): print(f"Inh clusters correct, {h} half, {name}: {int((a.pred == 'Inh').sum())}/{len(a)}")
    for h in halves:
        b = f"{P}/best_prompt_macro_f1_{h}.json"
        if os.path.exists(b): print(f"best prompt ({h}) uses panel: {json.load(open(b)).get('panel')}")
else:
    skipped.append("fig7e panel")

# fig7f: L2 subtypes v2, per-subtype accuracy (optimized + ask-again)
a = ann(f"{L2}/annotations/[ms]*_resolve/optimized_D*.json", L2C)
if a is not None and len(a):
    t = a.assign(ok=a.truth == a.pred).groupby("truth").agg(n=("ok", "size"), acc=("ok", "mean")).reindex([c for c in L2C if c in set(a.truth)])
    ax = t.acc.plot.bar(figsize=(8, 3), color="#d9822b", width=0.8)
    for i, (n, v) in enumerate(zip(t.n, t.acc)): ax.text(i, v + 0.02, f"n={n}", ha="center", fontsize=6)
    ax.set_ylim(0, 1.1); ax.set_ylabel("cluster accuracy (held-out)"); ax.set_xlabel(""); plt.xticks(rotation=60, ha="right")
    ax.set_title("Subtype-level (L2) annotation accuracy, held-out cohorts D3 and D6")
    save("fig7f_l2_subtypes")
    s = csv(f"{L2}/test_scores_main_resolve.csv", f"{L2}/test_scores_swap_resolve.csv")
    if s is not None: print("\n== L2 v2 (mean over test cohorts, with ask-again) ==\n" + s.groupby("prompt")[["macro_f1", "accuracy", "partial_credit"]].mean().round(3).to_string())
else:
    skipped.append("fig7f L2 subtypes")

# fig7g: our method vs DSPy optimizers (GEPA, MIPROv2), same LLM, all 12 held-out cohorts (main + swap)
def dsp(m, metric):
    t = csv(f"{D}/{m}/test_scores.csv", f"{D}/{m}_swap/test_scores.csv")
    return None if t is None else t.set_index("dataset")[metric]
G = {}
for metric in ("macro_f1", "accuracy"):
    parts = {"default": col([f"{R}/test_scores_{h}_resolve.csv" for h in HH], "default", metric),
             "DSPy MIPROv2": dsp("mipro", metric), "DSPy GEPA": dsp("gepa", metric),
             "ours (extended + panel)": col([f"{X}/test_scores_{h}_resolve.csv" for h in HH], "optimized", metric)}
    parts = {k2: v for k2, v in parts.items() if v is not None}
    if "ours (extended + panel)" in parts and any(k2.startswith("DSPy") for k2 in parts):
        G[metric] = pd.DataFrame(parts)
if G:
    print("\n== Prompt optimizers, same LLM (Qwen3-32B), held-out cohorts ==")
    for metric, w in G.items():
        print(f"\n{metric}\n" + w.loc[sorted(w.index, key=lambda x: int(x[1:]))].round(3).to_string() + "\nmean: " + str(w.mean().round(3).to_dict()))
        for o in [c for c in w.columns if c != "ours (extended + panel)"]:
            x = w[["ours (extended + panel)", o]].dropna()
            if len(x) >= 6: print(f"  ours vs {o} ({len(x)} cohorts): " + stats((x.iloc[:, 0] - x.iloc[:, 1]).values))
    mm = pd.DataFrame({k2: w.mean() for k2, w in G.items()})
    ax = mm.T.plot.bar(figsize=(6.4, 3.3), color=["#5b8def", "#9aa5b1", "#7a4fd9", "#c0661d"][: mm.shape[0]], width=0.8)
    for c in ax.containers: ax.bar_label(c, fmt="%.2f", fontsize=7)
    ax.set_ylim(0, 1.05); ax.set_ylabel("mean over held-out cohorts"); ax.set_xlabel(""); plt.xticks(rotation=0)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1), fontsize=7)
    ax.set_title("Comparison with DSPy prompt optimizers (Qwen3-32B, identical splits)")
    save("fig7g_dspy_comparison")
else:
    skipped.append("fig7g DSPy")

# fig7h: transfer, final prompt (optimized with Qwen3-32B) used unchanged with other LLMs (12 held-out cohorts, ask-again)
NICE = {"qwen8b": "Qwen3-8B", "qwen14b": "Qwen3-14B", "llama70b": "Llama-3.3-70B", "gptoss120b": "gpt-oss-120b"}
runs = {"Qwen3-32B (tuned on)": X, **{NICE.get(d.split("results_transfer_")[1], d.split("results_transfer_")[1]): d for d in sorted(glob.glob("results_transfer_*"))}}
tab = {}
for lab, d in runs.items():
    t = csv(f"{d}/test_scores_main_resolve.csv", f"{d}/test_scores_swap_resolve.csv")
    if t is not None: tab[lab] = t.groupby("prompt")[["macro_f1", "accuracy"]].mean()
if len(tab) > 1:
    for metric in ("macro_f1", "accuracy"):
        t = pd.DataFrame({k2: v[metric] for k2, v in tab.items()}).T
        t = t[[c for c in ("baseline", "default", "optimized") if c in t.columns]]
        SIZE = ["Qwen3-8B", "Qwen3-14B", "Qwen3-32B (tuned on)", "Llama-3.3-70B", "gpt-oss-120b"]
        t = t.reindex([o for o in SIZE if o in t.index] + [o for o in t.index if o not in SIZE])
        print(f"\n== Transfer to other LLMs, mean {metric} (held-out, + ask-again) ==\n" + t.round(3).to_string())
        if metric == "macro_f1":
            ax = t.plot.bar(figsize=(1.3 * len(t) + 3, 3.2), color=["#9aa5b1", "#5b8def", "#d9822b"][: t.shape[1]], width=0.8)
            for c in ax.containers: ax.bar_label(c, fmt="%.2f", fontsize=6)
            ax.set_ylim(0, 1.05); ax.set_ylabel("macro-F1 (held-out, + ask-again)"); ax.set_xlabel(""); plt.xticks(rotation=20, ha="right")
            ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1)); ax.set_title("Cross-model transfer of the Qwen3-32B-optimized prompt (no re-tuning)")
            save("fig7h_transfer")
else:
    skipped.append("fig7h transfer")

print("\nmade:", ", ".join(made) or "-")
print("not ready yet:", ", ".join(skipped) or "-")
