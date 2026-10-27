"""Journal-style multi-panel result figures (Nature-like): 183 mm wide, 5-7 pt type, thin lines,
every cohort shown as a point, paired lines, mean with bootstrap 95% CI, Wilcoxon P values.
Reads saved results only (no LLM calls). Panels whose inputs are missing are left out and listed.

  python scripts/make_paper_figures.py      -> results_full12/figures/paper/Fig2..Fig5 (.pdf vector, .png 600 dpi)
                                               + results_full12/figures/paper/figure_stats.txt
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec

R = "results_full12"; E = R + "_ext"; P = R + "_panel"; X = R + "_extpanel"; DS = R + "_dspy"; L2 = "results_l2v2"
OUT = f"{R}/figures/paper"; os.makedirs(OUT, exist_ok=True)
MM = 1 / 25.4
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 6, "axes.titlesize": 6.5, "axes.labelsize": 6, "xtick.labelsize": 5.5, "ytick.labelsize": 5.5,
    "legend.fontsize": 5.5, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2, "ytick.major.size": 2, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600, "lines.linewidth": 0.7,
    "legend.frameon": False, "axes.titleweight": "normal"})
INK = "#222222"
C = {"GPTCelltype": "#BDBDBD", "Default": "#8C8C8C", "Expert": "#6BAED6", "TPE core": "#FDAE6B",
     "TPE extended": "#F16913", "TPE + panel": "#D94801", "Final": "#7F2704",
     "MIPROv2": "#9ECAE1", "GEPA": "#4292C6"}
NAMES = {"D1": "Anderson23", "D2": "SEA-AD", "D3": "Mathys23", "D4": "Fujita24", "D5": "Almeida24", "D6": "Mathys24",
         "D7": "Mathys19", "D8": "Zhou20", "D9": "Lau20", "D10": "Otero22", "D11": "Morabito21", "D12": "Sadick22"}
CL = ["Exc", "Inh", "Oli", "OPC", "Ast", "Mic", "End", "VLMC/Per"]
CLN = {"Exc": "Exc", "Inh": "Inh", "Oli": "Oligo", "OPC": "OPC", "Ast": "Astro", "Mic": "Micro", "End": "Endo", "VLMC/Per": "Peri/VLMC"}
HH = ("main", "swap")
log, skipped = [], []
num = lambda d: int(str(d)[1:])


def read(*fs):
    fs = [f for f in fs if os.path.exists(f)]
    return pd.concat([pd.read_csv(f) for f in fs]) if fs else None


def col(files, prompt, metric="macro_f1"):
    t = read(*files)
    if t is None:
        return None
    t = t[t.prompt == prompt] if prompt else t
    return t.groupby("dataset")[metric].mean() if len(t) else None


def ann(pattern, classes=CL):
    fs = sorted(glob.glob(pattern))
    if not fs:
        return None
    a = pd.concat([pd.DataFrame(json.load(open(f))) for f in fs], ignore_index=True)
    return a[(a.purity >= 0.6) & a.truth.isin(classes)]


def boot_ci(x, n=10000):
    x = np.asarray(x, float); rng = np.random.default_rng(0)
    m = [rng.choice(x, len(x)).mean() for _ in range(n)]
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def wil(a, b):
    from scipy.stats import wilcoxon
    d = np.asarray(a, float) - np.asarray(b, float)
    if len(d) < 6 or not np.any(d != 0):
        return np.nan
    return wilcoxon(d).pvalue


def pfmt(p, plain=False):
    if not np.isfinite(p):
        return "n.s."
    if p < 0.001:
        e = int(np.floor(np.log10(p))); m = p / 10 ** e
        return f"P = {m:.1f}e{e}" if plain else f"P = {m:.1f}×10$^{{{e}}}$"
    return f"P = {p:.3f}" if p < 0.01 else f"P = {p:.2f}"


def letter(ax, s, x=-0.18, y=1.06):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left", color=INK)


def paired(ax, W, ylabel, brackets=(), ylim=(0, 1.05)):
    """W: rows = cohorts, columns = methods (ordered). Grey paired lines, coloured points, mean ± 95% CI."""
    W = W.dropna()
    xs = np.arange(W.shape[1])
    for _, r in W.iterrows():
        ax.plot(xs, r.values, color="#D0D0D0", lw=0.4, zorder=1)
    for i, c in enumerate(W.columns):
        jit = np.linspace(-0.08, 0.08, len(W))
        ax.scatter(xs[i] + jit, W[c], s=7, color=C.get(c, "#888"), edgecolor="white", linewidth=0.3, zorder=3)
        lo, hi = boot_ci(W[c]); m = W[c].mean()
        ax.plot([xs[i] - 0.22, xs[i] + 0.22], [m, m], color=INK, lw=0.9, zorder=4)
        ax.plot([xs[i] + 0.27] * 2, [lo, hi], color=INK, lw=0.6, zorder=4)
        ax.text(xs[i], ylim[0] + 0.02 * (ylim[1] - ylim[0]), f"{m:.2f}", ha="center", va="bottom", fontsize=5.2, color=INK)
    br = [(a, b) for a, b in brackets if a in W and b in W]
    top = ylim[1] + 0.13 * len(br)
    ax.set_xticks(xs, W.columns, rotation=35, ha="right"); ax.set_ylabel(ylabel); ax.set_ylim(ylim[0], top)
    ax.set_yticks(np.arange(0, 1.01, 0.2)); ax.spines["left"].set_bounds(0, 1)
    for k, (a, b) in enumerate(br):
        i, j = list(W.columns).index(a), list(W.columns).index(b)
        y = ylim[1] + 0.02 + 0.13 * k
        ax.plot([i, i, j, j], [y - 0.02, y, y, y - 0.02], color=INK, lw=0.5)
        ax.text((i + j) / 2, y + 0.01, pfmt(wil(W[b], W[a])), ha="center", va="bottom", fontsize=5)
    ax.set_xlim(-0.6, len(xs) - 0.4)
    return W


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}/{name}.{ext}", bbox_inches="tight")
    plt.close(fig); log.append(f"saved {name}")


def headline(metric):
    parts = {"Default": col([f"{R}/test_scores_{h}_resolve.csv" for h in HH], "default", metric),
             "Expert": col([f"{R}/test_scores_{h}_handmade.csv" for h in HH], "handmade", metric),
             "TPE core": col([f"{R}/test_scores_{h}_resolve.csv" for h in HH], "optimized", metric),
             "TPE extended": col([f"{E}/test_scores_{h}_resolve.csv" for h in HH], "optimized", metric),
             "TPE + panel": col([f"{X}/test_scores_{h}_resolve.csv" for h in HH], "optimized", metric),
             "Final": col([f"{X}/test_scores_{h}_check.csv" for h in HH], None, metric)}
    parts = {k: v for k, v in parts.items() if v is not None}
    return pd.DataFrame(parts) if len(parts) >= 2 else None


# =============================== Fig. 2 =================================
fig = plt.figure(figsize=(183 * MM, 120 * MM))
gs = GridSpec(2, 3, figure=fig, width_ratios=[1.15, 1.15, 1], wspace=0.45, hspace=0.75)
for k, (metric, lab) in enumerate((("macro_f1", "Macro-F1"), ("accuracy", "Accuracy"))):
    W = headline(metric)
    ax = fig.add_subplot(gs[0, k])
    if W is not None:
        W = paired(ax, W, f"{lab} (held-out cohort)", brackets=(("Default", "Final"), ("Expert", "Final")))
        letter(ax, "ab"[k])
        log.append(f"Fig2{'ab'[k]} {metric} mean: " + ", ".join(f"{c} {W[c].mean():.3f}" for c in W))
        if "Final" in W and "Default" in W:
            d = W["Final"] - W["Default"]
            log.append(f"   Final vs Default: +{d.mean():.3f}, {int((d > 0).sum())}/{len(d)} cohorts, {pfmt(wil(W['Final'], W['Default']), True)}")
    else:
        ax.axis("off"); skipped.append(f"Fig2{'ab'[k]}")
# c: per-cohort gain
ax = fig.add_subplot(gs[0, 2])
W = headline("macro_f1")
if W is not None and {"Final", "Default"} <= set(W):
    g = (W["Final"] - W["Default"]).dropna().sort_values()
    ax.barh(range(len(g)), g.values, color=C["Final"], height=0.65)
    ax.set_yticks(range(len(g)), [f"{d} {NAMES.get(d, '')}" for d in g.index]); ax.axvline(0, color=INK, lw=0.5)
    ax.set_xlabel("Δ macro-F1, final pipeline − default"); letter(ax, "c", x=-0.55)
else:
    ax.axis("off"); skipped.append("Fig2c")
# d: confusion matrix (row %)
ax = fig.add_subplot(gs[1, 0])
a = ann(f"{X}/annotations/[ms]*_check/optimized_D*.json")
if a is not None and len(a):
    pred = a.pred.where(a.pred.isin(CL), "other")
    cm = pd.crosstab(a.truth, pred).reindex(index=CL, columns=CL + (["other"] if "other" in set(pred) else []), fill_value=0)
    pct = cm.div(cm.sum(axis=1), axis=0) * 100
    ax.imshow(pct.values, cmap="Oranges", vmin=0, vmax=100, aspect="auto")
    for i in range(pct.shape[0]):
        for j in range(pct.shape[1]):
            if cm.values[i, j]:
                ax.text(j, i, str(cm.values[i, j]), ha="center", va="center", fontsize=4.6, color="white" if pct.values[i, j] > 60 else INK)
    ax.set_xticks(range(pct.shape[1]), [CLN.get(c, c) for c in pct.columns], rotation=45, ha="right")
    ax.set_yticks(range(len(CL)), [f"{CLN[c]} ({int(cm.loc[c].sum())})" for c in CL])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Reference (n clusters)")
    for s in ("left", "bottom"): ax.spines[s].set_visible(False)
    ax.tick_params(length=0); letter(ax, "d", x=-0.6)
    log.append(f"Fig2d errors: {int((a.truth != a.pred).sum())} of {len(a)} clusters")
else:
    ax.axis("off"); skipped.append("Fig2d")
# e: per-class accuracy, default vs core vs final (dot plot)
ax = fig.add_subplot(gs[1, 1:])
A = {"Default": ann(f"{R}/annotations/[ms]*_resolve/default_D*.json"),
     "TPE core": ann(f"{R}/annotations/[ms]*_resolve/optimized_D*.json"),
     "Final": ann(f"{X}/annotations/[ms]*_check/optimized_D*.json")}
A = {k: v for k, v in A.items() if v is not None and len(v)}
if A:
    xs = np.arange(len(CL)); off = np.linspace(-0.22, 0.22, len(A))
    for o, (k, v) in zip(off, A.items()):
        acc = v.assign(ok=v.truth == v.pred).groupby("truth").ok.mean().reindex(CL)
        ax.scatter(xs + o, acc.values, s=12, color=C[k], edgecolor="white", linewidth=0.3, label=k, zorder=3)
    for x in xs[::2]:
        ax.axvspan(x - 0.5, x + 0.5, color="#F4F4F4", zorder=0, lw=0)
    n = list(A.values())[-1].truth.value_counts()
    ax.set_xticks(xs, [f"{CLN[c]}\n(n={n.get(c, 0)})" for c in CL]); ax.set_ylim(0, 1.05); ax.set_xlim(-0.5, len(CL) - 0.5)
    ax.set_ylabel("Cluster accuracy"); ax.legend(loc="lower left", ncol=3, handletextpad=0.2, columnspacing=0.8)
    letter(ax, "e", x=-0.08)
else:
    ax.axis("off"); skipped.append("Fig2e")
save(fig, "Fig2_main_result")

# =============================== Fig. 3 =================================
fig = plt.figure(figsize=(183 * MM, 112 * MM))
gs = GridSpec(2, 4, figure=fig, wspace=0.75, hspace=0.75)
PN = {"instruction": "Persona", "n_markers": "Marker number", "expr_stats": "Expression stats", "context": "Context",
      "label_set": "Label set", "reasoning": "Reasoning", "few_shot": "Few-shot examples", "self_check": "Self-check",
      "fmt": "Output format", "panel": "Marker panel"}
ax = fig.add_subplot(gs[0, :2])
f = f"{R}/analysis/main/A1_category_importance.csv"
if os.path.exists(f):
    s = pd.read_csv(f, index_col=0).set_index("category")["importance"].sort_values()
    ax.hlines(range(len(s)), 0, s.values, color="#D0D0D0", lw=0.8)
    ax.scatter(s.values, range(len(s)), s=14, color=C["TPE extended"], zorder=3)
    ax.set_yticks(range(len(s)), [PN.get(c, c) for c in s.index]); ax.set_xlabel("Range of mean macro-F1 across options\n(optimizer trials, tuning cohorts)")
    letter(ax, "a", x=-0.38)
else:
    ax.axis("off"); skipped.append("Fig3a")
ax = fig.add_subplot(gs[0, 2:])
f = f"{R}/ablation_main.csv"
if os.path.exists(f):
    t = pd.read_csv(f); t = t[t.category != "best"]
    s = t.groupby("category").drop_vs_best.mean().sort_values()
    colors = [C["Final"] if v > 0.02 else "#9A9A9A" for v in s.values]
    ax.hlines(range(len(s)), 0, s.values, color=colors, lw=1.2)
    ax.scatter(s.values, range(len(s)), s=14, color=colors, zorder=3); ax.axvline(0, color=INK, lw=0.5)
    ax.set_yticks(range(len(s)), [PN.get(c, c) for c in s.index]); ax.set_xlabel("Mean loss in held-out macro-F1\nwhen the component is changed")
    letter(ax, "b", x=-0.38)
else:
    ax.axis("off"); skipped.append("Fig3b")
f, fb = f"{E}/ablation_main.csv", f"{E}/best_prompt_macro_f1_main.json"
for k, (cat, xl) in enumerate((("n_markers", "Marker genes per cluster"), ("few_shot", "Few-shot examples"))):
    ax = fig.add_subplot(gs[1, k])
    if os.path.exists(f) and os.path.exists(fb):
        t = pd.read_csv(f); best = json.load(open(fb)); ref = t[t.category == "best"].macro_f1.iloc[0]
        s = pd.concat([t[t.category == cat][["option", "macro_f1"]], pd.DataFrame([{"option": best[cat], "macro_f1": ref}])])
        s["option"] = s.option.astype(int); s = s.sort_values("option")
        ax.plot(s.option, s.macro_f1, "-o", color=C["TPE extended"], ms=3, mec="white", mew=0.3)
        ax.set_xticks(s.option); ax.set_xlabel(xl); ax.set_ylim(0.5, 0.9)
        if k == 0: ax.set_ylabel("Held-out macro-F1 (D7–D12)")
        letter(ax, "cd"[k], x=-0.42)
    else:
        ax.axis("off"); skipped.append(f"Fig3{'cd'[k]}")
ax = fig.add_subplot(gs[1, 2:])
A = {"TPE core": ann(f"{R}/annotations/[ms]*_resolve/optimized_D*.json"),
     "TPE + panel": ann(f"{P}/annotations/[ms]*_resolve/optimized_D*.json"),
     "Final": ann(f"{X}/annotations/[ms]*_check/optimized_D*.json")}
A = {k: v for k, v in A.items() if v is not None and len(v)}
if len(A) >= 2:
    halves = sorted({os.path.basename(os.path.dirname(f)).split("_")[0] for f in glob.glob(f"{P}/annotations/[ms]*_resolve/optimized_D*.json")})
    xs = np.arange(len(CL)); off = np.linspace(-0.22, 0.22, len(A))
    for o, (k, v) in zip(off, A.items()):
        acc = v.assign(ok=v.truth == v.pred).groupby("truth").ok.mean().reindex(CL)
        ax.scatter(xs + o, acc.values, s=12, color=C[k], edgecolor="white", linewidth=0.3, label=k, zorder=3)
    for x in xs[::2]:
        ax.axvspan(x - 0.5, x + 0.5, color="#F4F4F4", zorder=0, lw=0)
    ax.set_xticks(xs, [CLN[c] for c in CL], rotation=45, ha="right"); ax.set_ylim(0, 1.05); ax.set_xlim(-0.5, len(CL) - 0.5)
    ax.set_ylabel("Cluster accuracy"); ax.legend(loc="lower left", ncol=3, handletextpad=0.2, columnspacing=0.8)
    letter(ax, "e", x=-0.12)
    log.append(f"Fig3e marker panel / consistency check, halves with panel run: {halves}")
else:
    ax.axis("off"); skipped.append("Fig3e")
save(fig, "Fig3_what_drives_the_gain")

# =============================== Fig. 4 =================================
fig = plt.figure(figsize=(183 * MM, 118 * MM))
gs = GridSpec(2, 3, figure=fig, wspace=0.5, hspace=0.85)
ax = fig.add_subplot(gs[0, 0])
t = read(*glob.glob(f"{X}/test_scores_loco_D*_resolve.csv"))
if t is not None:
    W = t.pivot_table(index="dataset", columns="prompt", values="macro_f1").rename(columns={"baseline": "GPTCelltype", "default": "Default", "optimized": "Final"})
    W = W[[c for c in ("GPTCelltype", "Default", "Final") if c in W]]
    W = paired(ax, W, "Macro-F1 (left-out cohort)", brackets=(("Default", "Final"),))
    ax.set_title(f"Leave-one-cohort-out (n = {len(W)})"); letter(ax, "a")
    log.append(f"Fig4a LOCO {len(W)} cohorts: " + ", ".join(f"{c} {W[c].mean():.3f}" for c in W) + f"; Final vs Default {pfmt(wil(W['Final'], W['Default']), True)}")
else:
    ax.axis("off"); skipped.append("Fig4a")
ax = fig.add_subplot(gs[0, 1])
S = {f"Seed {s}": col([f"{d}/test_scores_main_resolve.csv"], "optimized") for s, d in ((0, X), (1, X + "_seed1"), (2, X + "_seed2"))}
S = {k: v for k, v in S.items() if v is not None}
if S:
    W = pd.DataFrame(S); C.update({k: C["Final"] for k in W})
    paired(ax, W, "Macro-F1 (D7–D12)"); ax.set_title("Optimizer seed"); letter(ax, "b")
    log.append("Fig4b seeds: " + ", ".join(f"{c} {W[c].mean():.3f}" for c in W) + (f"; s.d. {W.mean().std():.3f}" if W.shape[1] > 1 else ""))
else:
    ax.axis("off"); skipped.append("Fig4b")
ax = fig.add_subplot(gs[0, 2])
Rz = {"0.5": col(glob.glob("results_res05/test_scores_[ms]*_check.csv"), None),
      "1.0": col(glob.glob(f"{X}/test_scores_[ms]*_check.csv"), None),
      "2.0": col(glob.glob("results_res20/test_scores_[ms]*_check.csv"), None)}
Rz = {k: v for k, v in Rz.items() if v is not None}
if Rz:
    W = pd.DataFrame(Rz); C.update({k: C["Final"] for k in W})
    paired(ax, W, "Macro-F1 (held-out cohort)"); ax.set_xticks(range(W.shape[1]), [f"Leiden {c}" for c in W.columns], rotation=35, ha="right")
    ax.set_title("Clustering resolution"); letter(ax, "c")
    log.append("Fig4c resolution: " + ", ".join(f"{c} {W[c].mean():.3f}" for c in W))
else:
    ax.axis("off"); skipped.append("Fig4c")
ax = fig.add_subplot(gs[1, 0])
dsp = lambda m: col([f"{DS}/{m}/test_scores.csv", f"{DS}/{m}_swap/test_scores.csv"], None)
Dd = {"Default": col([f"{R}/test_scores_{h}_resolve.csv" for h in HH], "default"), "MIPROv2": dsp("mipro"), "GEPA": dsp("gepa"),
      "TPE + panel": col([f"{X}/test_scores_{h}_resolve.csv" for h in HH], "optimized")}
Dd = {k: v for k, v in Dd.items() if v is not None}
if {"GEPA", "TPE + panel"} <= set(Dd):
    W = paired(ax, pd.DataFrame(Dd), "Macro-F1 (held-out cohort)", brackets=(("GEPA", "TPE + panel"), ("MIPROv2", "TPE + panel")))
    ax.set_xticks(range(W.shape[1]), [c if c != "TPE + panel" else "TPE (ours)" for c in W.columns], rotation=35, ha="right")
    ax.set_title("Prompt optimizers, same LLM"); letter(ax, "d")
    log.append("Fig4d optimizers: " + ", ".join(f"{c} {W[c].mean():.3f}" for c in W))
else:
    ax.axis("off"); skipped.append("Fig4d")
ax = fig.add_subplot(gs[1, 1:])
NICE = {"qwen8b": "Qwen3-8B", "qwen14b": "Qwen3-14B", "llama70b": "Llama-3.3-70B", "gptoss120b": "gpt-oss-120b"}
runs = {"Qwen3-32B\n(source)": X, **{NICE.get(d.split("results_transfer_")[1], d): d for d in sorted(glob.glob("results_transfer_*"))}}
order = ["Qwen3-8B", "Qwen3-14B", "Qwen3-32B\n(source)", "Llama-3.3-70B", "gpt-oss-120b"]
rows = []
for lab, d in runs.items():
    for p, nm in (("default", "Default"), ("optimized", "Optimized")):
        s = col([f"{R if (d == X and p == 'default') else d}/test_scores_{h}_resolve.csv" for h in HH], p)
        if s is not None: rows += [{"llm": lab, "prompt": nm, "dataset": k, "f1": v} for k, v in s.items()]
if rows:
    T = pd.DataFrame(rows); labs = [o for o in order if o in set(T.llm)]
    for i, lab in enumerate(labs):
        for o, nm, cc in ((-0.16, "Default", C["Default"]), (0.16, "Optimized", C["Final"])):
            v = T[(T.llm == lab) & (T.prompt == nm)].f1
            if len(v):
                ax.scatter(np.full(len(v), i + o) + np.linspace(-0.05, 0.05, len(v)), v, s=6, color=cc, edgecolor="white", linewidth=0.3,
                           label=nm if i == 0 else None, zorder=3)
                ax.plot([i + o - 0.1, i + o + 0.1], [v.mean()] * 2, color=INK, lw=0.9, zorder=4)
                ax.text(i + o, 0.02, f"{v.mean():.2f}", ha="center", fontsize=5)
    ax.set_xticks(range(len(labs)), labs); ax.set_ylim(0, 1.05); ax.set_ylabel("Macro-F1 (held-out cohort)")
    ax.set_title("Transfer of the Qwen3-32B-optimized prompt without re-tuning"); ax.legend(loc="upper left", ncol=2)
    letter(ax, "e", x=-0.08)
else:
    ax.axis("off"); skipped.append("Fig4e")
save(fig, "Fig4_robustness_and_baselines")

# =============================== Fig. 5 =================================
fig = plt.figure(figsize=(183 * MM, 112 * MM))
gs = GridSpec(2, 3, figure=fig, wspace=0.5, hspace=0.8)


def DX(v):
    v = str(v).strip().lower()
    if "mci" in v or "mild cognitive" in v: return "MCI"
    if "alzheimer" in v or v in ("ad", "ad dementia"): return "AD"
    if any(k in v for k in ("control", "unaffected", "healthy", "nci", "no cognitive")) or v in ("ct", "ctrl", "non-ad", "nonad"): return "Control"
    return None


ax = fig.add_subplot(gs[0, 0])
A = {"GPTCelltype": ann(f"{R}/annotations/[ms]*_resolve/baseline_D*.json"), "Default": ann(f"{R}/annotations/[ms]*_resolve/default_D*.json"),
     "Final": ann(f"{X}/annotations/[ms]*_check/optimized_D*.json")}
rows = []
for p, a in A.items():
    if a is None or "strata" not in a: continue
    for r in a.itertuples():
        st = r.strata if isinstance(r.strata, dict) else {}
        for v, c in (st.get("diagnosis") or {}).items():
            v = DX(v)
            if v: rows.append({"prompt": p, "dx": v, "n": c, "ok": c * (r.truth == r.pred)})
if rows:
    d = pd.DataFrame(rows).groupby(["dx", "prompt"])[["n", "ok"]].sum(); d = (d.ok / d.n).unstack("prompt")
    d = d.reindex([x for x in ("Control", "MCI", "AD") if x in d.index])[[c for c in A if c in d]]
    xs = np.arange(len(d)); w = 0.8 / d.shape[1]
    for k, c in enumerate(d.columns):
        ax.bar(xs - 0.4 + w / 2 + k * w, d[c].values, width=w * 0.9, color=C[c], label=c)
    ax.set_xticks(xs, d.index); ax.set_ylim(0, 1.05); ax.set_ylabel("Cell-weighted accuracy"); ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=5, handlelength=1, columnspacing=0.6)
    ax.set_title("By clinical diagnosis"); letter(ax, "a")
    log.append("Fig5a diagnosis: " + d.round(3).to_dict().__repr__())
else:
    ax.axis("off"); skipped.append("Fig5a")
f = f"{X}/bio_impact.csv"
for k, lab in enumerate(("default prompt", "final method")):
    ax = fig.add_subplot(gs[0, 1 + k])
    if os.path.exists(f):
        t = pd.read_csv(f); g = t[t.labels == lab]
        lim = max(2.3, float(np.nanmax(np.abs(t[["ref_log2", "log2"]].values))) + 0.2)
        ax.axhline(0, color="#DDDDDD", lw=0.5); ax.axvline(0, color="#DDDDDD", lw=0.5); ax.plot([-lim, lim], [-lim, lim], color="#9A9A9A", lw=0.5, ls="--")
        wrong = (np.sign(g.log2) != np.sign(g.ref_log2)) & (g.ref_log2.abs() >= np.log2(1.25))
        ax.scatter(g.ref_log2[~wrong], g.log2[~wrong], s=7, color=C["Final"] if k else C["Default"], edgecolor="white", linewidth=0.3)
        ax.scatter(g.ref_log2[wrong], g.log2[wrong], s=9, facecolor="none", edgecolor="#C0392B", linewidth=0.7, label="wrong direction")
        r = np.corrcoef(g.ref_log2, g.log2)[0, 1]
        ax.text(0.04, 0.96, f"r = {r:.2f}\nwrong direction: {int(wrong.sum())}/{int((g.ref_log2.abs() >= np.log2(1.25)).sum())}",
                transform=ax.transAxes, va="top", fontsize=5.3)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
        ax.set_xlabel("log2(AD/control), reference labels"); ax.set_ylabel("log2(AD/control), LLM labels")
        ax.set_title("Default prompt" if k == 0 else "Final pipeline"); letter(ax, "bc"[k], x=-0.32)
        if k == 1: ax.legend(loc="lower right", fontsize=5)
    else:
        ax.axis("off"); skipped.append(f"Fig5{'bc'[k]}")
ax = fig.add_subplot(gs[1, :])
L2C = ["L2/3 IT", "L4/5 IT", "L6 IT", "L5 ET", "L5/6 NP", "L6 CT", "L6b", "PVALB", "Chandelier", "SST", "VIP", "LAMP5",
       "PAX6", "Ast", "Oli", "OPC", "Mic", "End", "Per", "SMC", "Fib", "T cell", "CAM"]
a = ann(f"{L2}/annotations/[ms]*_resolve/optimized_D*.json", L2C)
b = ann(f"{L2}/annotations/[ms]*_resolve/default_D*.json", L2C)
if a is not None and len(a):
    cls = [c for c in L2C if c in set(a.truth)]; xs = np.arange(len(cls))
    for o, (v, nm, cc) in zip((-0.15, 0.15), ((b, "Default", C["Default"]), (a, "Optimized", C["Final"]))):
        if v is None or not len(v): continue
        acc = v.assign(ok=v.truth == v.pred).groupby("truth").ok.mean().reindex(cls)
        ax.bar(xs + o, acc.values, width=0.3, color=cc, label=nm)
    n = a.truth.value_counts()
    ax.set_xticks(xs, [f"{c}\n{n.get(c, 0)}" for c in cls], fontsize=5); ax.set_ylim(0, 1.05); ax.set_xlim(-0.6, len(cls) - 0.4)
    ax.set_ylabel("Cluster accuracy"); ax.set_title("Subtype level (L2), held-out D3 and D6 (n clusters under each label)")
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2); letter(ax, "d", x=-0.05)
else:
    ax.axis("off"); skipped.append("Fig5d")
save(fig, "Fig5_cell_types_and_biology")

open(f"{OUT}/figure_stats.txt", "w").write("\n".join(log) + "\n")
print("\n".join(log)); print("folder:", OUT); print("not ready / left out:", ", ".join(skipped) or "-")
