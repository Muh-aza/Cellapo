"""Journal-style figure: our final pipeline vs published LLM annotation tools, brain and lung.
Same style as make_paper_figures.py (Nature-like, 183 mm wide). Every held-out cohort is a point, paired lines
link the same cohort, black bar = mean with bootstrap 95% CI, paired Wilcoxon P vs CellAPO (final pipeline).
Reads saved results only (no LLM calls).

  python scripts/make_fig_tools.py   -> results_full12/figures/paper/Fig_tools.pdf / .png (+ Fig_tools_stats.txt)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

OUT = "results_full12/figures/paper"; os.makedirs(OUT, exist_ok=True)
MM = 1 / 25.4
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 6, "axes.titlesize": 6.5, "axes.labelsize": 6, "xtick.labelsize": 5.5, "ytick.labelsize": 5.5,
    "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2,
    "ytick.major.size": 2, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    "ps.fonttype": 42, "savefig.dpi": 600, "lines.linewidth": 0.7, "legend.frameon": False})

# method key in the result files -> label on the figure (references go in the figure legend)
M = [("baseline", "GPTCelltype\nprompt"), ("default", "Default\nprompt"), ("mllmcelltype", "mLLMCelltype"),
     ("cassia", "CASSIA"), ("optimized+check", "CellAPO\n(ours)")]
COL = {"baseline": "#BDBDBD", "default": "#8C8C8C", "mllmcelltype": "#9ECAE1", "cassia": "#4292C6",
       "optimized+check": "#7F2704"}


def rd(f):
    return pd.read_csv(f) if os.path.exists(f) else None


def scores(d):
    t = []
    for h in ("main", "swap"):
        c, r = rd(f"{d}/test_scores_{h}_check.csv"), rd(f"{d}/test_scores_{h}_resolve.csv")
        if c is not None: t.append(c[c.prompt == "optimized+check"])
        if r is not None: t.append(r[r.prompt.isin(["default", "baseline"])])
    tc = rd(f"{d}/tool_compare_scores.csv")
    if tc is not None: t.append(tc)
    if not t: return None
    t = pd.concat(t)
    return t.pivot_table(index="dataset", columns="prompt", values="macro_f1")


def ci(x, rng=np.random.default_rng(0)):
    b = rng.choice(x, (5000, len(x))).mean(1)
    return np.percentile(b, [2.5, 97.5])


def ptxt(p):
    if p < 0.001: return f"P = {p:.0e}".replace("e-0", "×10$^{-") + "}$"
    return f"P = {p:.3f}" if p < 0.01 else f"P = {p:.2f}"


def panel(ax, w, title, n_lab, log):
    keys = [k for k, _ in M if k in w]
    w = w[keys].dropna()
    xs = np.arange(len(keys))
    for _, r in w.iterrows():
        ax.plot(xs, r.values, color="#CCCCCC", lw=0.35, zorder=1)
    rng = np.random.default_rng(1)
    for i, k in enumerate(keys):
        v = w[k].values
        ax.scatter(i + rng.uniform(-0.08, 0.08, len(v)), v, s=7, color=COL[k], edgecolor="white", lw=0.3, zorder=3)
        lo, hi = ci(v)
        ax.plot([i - 0.22, i + 0.22], [v.mean()] * 2, color="black", lw=1.0, zorder=4)
        ax.plot([i, i], [lo, hi], color="black", lw=0.6, zorder=4)
        ax.text(i, 0.03, f"{v.mean():.2f}", ha="center", va="bottom", fontsize=5.5, fontweight="bold")
    # paired Wilcoxon, final pipeline vs each published tool
    fi = keys.index("optimized+check"); top = 1.03
    for k in ("cassia", "mllmcelltype"):
        if k in keys and "optimized+check" in keys:
            d = w["optimized+check"] - w[k]
            p = wilcoxon(d).pvalue if (d != 0).any() else 1.0
            i = keys.index(k)
            ax.plot([i, i, fi, fi], [top, top + 0.015, top + 0.015, top], color="black", lw=0.5, clip_on=False)
            ax.text((i + fi) / 2, top + 0.02, f"{ptxt(p)}  ({(d > 0).sum()}/{len(d)})", ha="center", va="bottom", fontsize=5.5)
            log.append(f"{title}: final pipeline vs {k}: better {(d > 0).sum()}/{len(d)}, mean {d.mean():+.3f}, "
                       f"Wilcoxon P = {p:.2g}")
            top += 0.08
    for k in keys:
        log.append(f"{title}: {k} mean {w[k].mean():.3f}, 95% CI {ci(w[k].values)[0]:.3f}-{ci(w[k].values)[1]:.3f}")
    ax.set_xticks(xs, [dict(M)[k] for k in keys])
    ax.set_ylim(0, 1.0); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel(f"Macro-F1 ({n_lab})"); ax.set_title(title, pad=22)
    ax.set_xlim(-0.5, len(keys) - 0.5)


log = []
fig, axs = plt.subplots(1, 2, figsize=(183 * MM, 62 * MM), gridspec_kw={"wspace": 0.3})
for ax, (d, title, n_lab), lab in zip(axs, [("results_full12_extpanel", "Brain, 12 held-out cohorts", "held-out cohort"),
                                            ("results_hlca", "Lung, 11 held-out studies", "held-out study")], "ab"):
    w = scores(d)
    if w is None:
        ax.set_axis_off(); log.append(f"{title}: files missing"); continue
    panel(ax, w, title, n_lab, log)
    ax.text(-0.13, 1.18, lab, transform=ax.transAxes, fontsize=8, fontweight="bold", va="top")
fig.subplots_adjust(left=0.07, right=0.99, top=0.80, bottom=0.16)
for e in ("pdf", "png"):
    fig.savefig(f"{OUT}/Fig_tools.{e}")
open(f"{OUT}/Fig_tools_stats.txt", "w").write("\n".join(log) + "\n")
print("\n".join(log))
print(f"ok: {OUT}/Fig_tools.pdf / .png")
