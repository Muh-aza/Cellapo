"""Append section 12 (marker-score baselines without an LLM, all levels) to notebooks/all_results.ipynb.
Idempotent: does nothing if section 12 is already there. Reads saved summary tables only.
  python scripts/add_nb_markerbase.py
"""
import json
import sys

NB = sys.argv[1] if len(sys.argv) > 1 else "notebooks/all_results.ipynb"
TAG = "## 12 · Marker-score baselines"

CELLS = [
("markdown", """## 12 · Marker-score baselines without an LLM (all levels)
Fixed textbook rules on the same held-out clusters and the same inputs as CellAPO (canonical panel % expressing, ranked
marker list). Never tuned, never look at reference labels. L2/L3 rules are hierarchical (parent class, then subtype/state,
panel z-scored across the clusters of the cohort). Script: `scripts/marker_baseline.py`.
**Finding:** simple rules match or beat CellAPO at L1, L2 and L3; CellAPO stays far ahead of the other LLM prompts and is
better only for some rare states (reactive astrocytes)."""),
("code", r'''import os, pandas as pd
from IPython.display import display, Markdown
LEVELS = [("L1 brain, 8 classes (12 cohorts)", "results_full12_extpanel"), ("Lung, 14 classes (11 studies)", "results_hlca"),
          ("L2 subtypes (D3 <-> D6)", "results_l2v2"), ("L3 glial states (D3 <-> D6)", "results_l3"),
          ("L3 glial states, donor split (D3a <-> D3b)", "results_l3_donor")]
ORDER = ["GPTCelltype prompt", "Default prompt", "panel-argmax", "marker-overlap", "combined", "CellAPO"]
rows = []
for name, d in LEVELS:
    f = f"{d}/marker_baseline_scores.csv"
    if not os.path.exists(f):
        print("missing", f); continue
    t = pd.read_csv(f).groupby("prompt")[["macro_f1", "accuracy"]].mean()
    for p, r in t.iterrows():
        rows.append({"level": name, "method": p, "macro_f1": r.macro_f1, "accuracy": r.accuracy})
S = pd.DataFrame(rows)
display(Markdown("**Mean macro-F1 over held-out cohorts**"))
display(S.pivot_table(index="level", columns="method", values="macro_f1", sort=False)
         .reindex(columns=[o for o in ORDER if o in set(S.method)]).round(3))
display(Markdown("**Mean accuracy**"))
display(S.pivot_table(index="level", columns="method", values="accuracy", sort=False)
         .reindex(columns=[o for o in ORDER if o in set(S.method)]).round(3))'''),
("markdown", "### 12a · Paired tests per level (Wilcoxon over cohorts where >= 5 cohorts; cluster-level McNemar)"),
("code", r'''for name, d in LEVELS:
    f = f"{d}/marker_baseline_summary.txt"
    if os.path.exists(f):
        s = open(f).read().splitlines()
        keep = [l for l in s if l.startswith("  vs ") or (l.startswith("  ") and "clusters;" in l)]
        print(f"--- {name}\n" + "\n".join(keep) + "\n")'''),
("markdown", "### 12b · Per-class accuracy of the rules (L2 and L3)"),
("code", r'''for name, d in LEVELS[2:]:
    f = f"{d}/marker_baseline_per_class.csv"
    if os.path.exists(f):
        P = pd.read_csv(f)
        g = P.assign(k=P.accuracy * P.n_clusters).groupby(["truth", "prompt"]).agg(k=("k", "sum"), n=("n_clusters", "sum"))
        t = (g.k / g.n).round(2).unstack(); t["n clusters"] = g.n.groupby(level=0).max()
        display(Markdown(f"**{name}**")); display(t)'''),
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
