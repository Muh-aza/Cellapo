"""Append section 10 (published LLM tools + lung CellTypist) to notebooks/all_results.ipynb.
Idempotent: does nothing if section 10 is already there. Reads saved results only; no LLM calls.
  python scripts/add_nb_tools.py
"""
import json
import sys

NB = sys.argv[1] if len(sys.argv) > 1 else "notebooks/all_results.ipynb"
TAG = "## 10 · Published LLM tools"

CELLS = [
("markdown", """## 10 · Published LLM tools (mLLMCelltype, CASSIA) and lung reference mapping (CellTypist)
Each tool run as published (own package and prompt) on the same clusters, local Qwen3-32B, no external services."""),
("code", r'''import os, pandas as pd, matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from IPython.display import display, Markdown
def rd(f): return pd.read_csv(f) if os.path.exists(f) else None
def final_scores(d):
    t = []
    for h in ("main", "swap"):
        c = rd(f"{d}/test_scores_{h}_check.csv")
        if c is not None: t.append(c[c.prompt == "optimized+check"])
        r = rd(f"{d}/test_scores_{h}_resolve.csv")
        if r is not None: t.append(r[r.prompt.isin(["default", "baseline"])])
    return pd.concat(t) if t else None
def compare(tissue, d, other):
    f = final_scores(d)
    if f is None or other is None: print(f"{tissue}: files missing"); return None
    a = pd.concat([f[["dataset", "prompt", "macro_f1", "accuracy"]], other[["dataset", "prompt", "macro_f1", "accuracy"]]])
    m = a.groupby("prompt")[["macro_f1", "accuracy"]].mean().round(3).sort_values("macro_f1")
    display(Markdown(f"**{tissue}** (mean over held-out cohorts)")); display(m)
    w = a.pivot_table(index="dataset", columns="prompt", values="macro_f1")
    for p in other.prompt.unique():
        dd = (w["optimized+check"] - w[p]).dropna()
        if len(dd) and (dd != 0).any():
            print(f"  final pipeline vs {p}: better {(dd > 0).sum()}/{len(dd)}, worse {(dd < 0).sum()}, "
                  f"mean {dd.mean():+.3f}, Wilcoxon P = {wilcoxon(dd).pvalue:.4f}")
    return m
print("ok")'''),
("markdown", "### 10a · Final pipeline vs mLLMCelltype and CASSIA (brain 12 cohorts, lung 11 studies)"),
("code", r'''mb = compare("Brain, 12 held-out cohorts", "results_full12_extpanel", rd("results_full12_extpanel/tool_compare_scores.csv"))
ml = compare("Lung, 11 held-out studies", "results_hlca", rd("results_hlca/tool_compare_scores.csv"))
ms = [m.macro_f1.rename(n) for m, n in ((mb, "Brain"), (ml, "Lung")) if m is not None]
if ms:
    p = pd.concat(ms, axis=1).reindex(["baseline", "default", "mllmcelltype", "cassia", "optimized+check"]).dropna(how="all")
    p.index = p.index.map({"baseline": "GPTCelltype", "default": "Default", "mllmcelltype": "mLLMCelltype",
                           "cassia": "CASSIA", "optimized+check": "Final pipeline"})
    p.plot.bar(figsize=(6.5, 3.2), rot=0, ylabel="macro-F1 (held out)"); plt.ylim(0, 1); plt.tight_layout(); plt.show()'''),
("markdown", "### 10b · Lung: CellTypist reference mapping on the same clusters\n`airway` = Cells_Lung_Airway model (separate atlas); `hlca` = Human_Lung_Atlas model (trained on these same studies, optimistic)."),
("code", r'''ct = [rd(f"results_hlca/test_scores_celltypist_{t}.csv") for t in ("airway", "hlca")]
ct = pd.concat([x for x in ct if x is not None]) if any(x is not None for x in ct) else None
compare("Lung, CellTypist vs final pipeline", "results_hlca", ct)'''),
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
