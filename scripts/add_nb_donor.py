"""Append section 11 (donor-level Alzheimer's biology) to notebooks/all_results.ipynb.
Idempotent: does nothing if section 11 is already there. Reads saved aggregate tables only.
  python scripts/add_nb_donor.py
"""
import json
import sys

NB = sys.argv[1] if len(sys.argv) > 1 else "notebooks/all_results.ipynb"
TAG = "## 11 · Donor-level Alzheimer"

CELLS = [
("markdown", """## 11 · Donor-level Alzheimer's biology with CellAPO labels
Every nucleus gets the label of its cluster (held-out annotations). Per donor, cell-class proportions are computed and
disease effects (AD vs control, Braak stage) are compared between expert labels and CellAPO / Default / GPTCelltype labels.
ROSMAP cohorts (D3, D4, D6, D7, D8) share donors: IDs are linked through the ROSMAP clinical table and **each donor is
counted once** in pooled tests (priority D3 > D4 > D6 > D7 > D8). Script: `scripts/donor_biology.py`."""),
("code", r'''import os, pandas as pd
from IPython.display import display, Markdown, Image
DB = "results_full12_extpanel/donor_biology"
def rd(f): return pd.read_csv(f"{DB}/{f}") if os.path.exists(f"{DB}/{f}") else None
co = rd("cohorts.csv")
display(Markdown("**Cohorts** (donors, AD / control donors, phenotype source, clusters identical to markers stage)"))
display(co[["dataset", "name", "rosmap", "donors", "donors_AD", "donors_control", "diagnosis", "braak", "clusters_identical"]])
print("ok")'''),
("markdown", "### 11a · Donor overlap between cohorts (shared ROSMAP donors) and unique donors used for pooled tests"),
("code", r'''ov = pd.read_csv(f"{DB}/donor_overlap.csv", index_col=0)
pairs = [(a, b, int(ov.loc[a, b])) for i, a in enumerate(ov.index) for b in ov.columns[i + 1:] if ov.loc[a, b] > 0]
display(pd.DataFrame(pairs, columns=["cohort A", "cohort B", "shared donors"]))
s = open(f"{DB}/donor_biology_summary.txt").read().splitlines()
print("\n".join(l for l in s if l.startswith("Unique donors") or "linked" in l))'''),
("markdown", "### 11b · Donor cell-class proportions: agreement with expert labels (median Pearson r over cohorts)"),
("code", r'''A = rd("proportion_agreement.csv")
display(A.groupby(["class", "labels"]).pearson_r.median().unstack().round(3))
display(A.groupby("labels").mean_abs_diff.mean().round(3).rename("mean |difference| in proportion").to_frame())'''),
("markdown", "### 11c · Disease effects per cohort: expert labels vs label-derived proportions"),
("code", r'''display(rd("effect_agreement.csv"))
display(Image(filename="results_full12/figures/paper/Fig_donor_biology.png", width=900))'''),
("markdown", "### 11d · Pooled over unique donors: naive and cohort-adjusted (Holm-corrected) tests"),
("code", r'''E = rd("disease_effects.csv")
p = E[E.dataset == "POOLED (unique donors)"].pivot_table(index=["test", "class"], columns="labels", values=["effect", "P"])
display(Markdown("**Naive pooled** (effect: log2 AD/control or Spearman rho)")); display(p.round(4))
J = rd("pooled_cohort_adjusted.csv")
if J is None:
    print("cohort-adjusted table not found (re-run scripts/donor_biology.py with the updated script)")
else:
    display(Markdown("**Cohort-adjusted, Holm-corrected** (effect: within-cohort rank difference AD-control, or partial Spearman)"))
    display(J.pivot_table(index=["test", "class"], columns="labels", values=["effect", "P_holm"]).round(4))
print("\n".join(l for l in s if l.startswith("Expert findings") or l.startswith("  CellAPO") or
                l.startswith("  Default") or l.startswith("  GPTCelltype") or "VLMC/Per" in l))'''),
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
