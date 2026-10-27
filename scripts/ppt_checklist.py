"""One-page check of every result planned in the project PPT: does the file exist, and what is the key number.
  python scripts/ppt_checklist.py          (reads saved files only; no LLM calls)
"""
import glob
import json
import os

import pandas as pd

R = "results_full12"


def mean_of(files, prompt, col="macro_f1"):
    fs = [f for f in files if os.path.exists(f)]
    if not fs:
        return None
    t = pd.concat([pd.read_csv(f) for f in fs])
    t = t[t.prompt == prompt] if prompt else t
    return round(float(t[col].mean()), 3), t.dataset.nunique()


def row(item, val):
    print(f"{item:52s} {'MISSING' if val is None else val}")


H = ("main", "swap")
print("=== PPT generalization tests ===")
row("1 Unseen cohorts: final method macro-F1 / acc (12)", (mean_of([f"{R}_extpanel/test_scores_{h}_check.csv" for h in H], None),
                                                          mean_of([f"{R}_extpanel/test_scores_{h}_check.csv" for h in H], None, "accuracy")))
row("1 Unseen cohorts: default macro-F1 (12)", mean_of([f"{R}/test_scores_{h}_resolve.csv" for h in H], "default"))
row("1 LOCO, first method (cohorts)", mean_of(glob.glob(f"{R}/test_scores_loco_D*_resolve.csv"), "optimized"))
row("1 LOCO, final method (cohorts done)", mean_of(glob.glob(f"{R}_extpanel/test_scores_loco_D*_resolve.csv"), "optimized"))
for m in ("qwen8b", "qwen14b", "llama70b", "gptoss120b"):
    row(f"2 Unseen LLM {m}: macro-F1", mean_of([f"results_transfer_{m}/test_scores_{h}_resolve.csv" for h in H], "optimized"))
row("3 Tune on L1 -> test on L2", "not run")
for m in ("gepa", "mipro"):
    row(f"4 DSPy {m}: macro-F1", mean_of([f"{R}_dspy/{m}/test_scores.csv", f"{R}_dspy/{m}_swap/test_scores.csv"], None))
row("4 OPRO / TextGrad", "not run")
print("\n=== PPT label levels ===")
row("L1 8 classes (final method, macro-F1)", mean_of([f"{R}_extpanel/test_scores_{h}_check.csv" for h in H], None))
row("L2 subtypes v2 (optimized, macro-F1)", mean_of([f"results_l2v2/test_scores_{h}_resolve.csv" for h in H], "optimized"))
row("L3 AD states (DAM, reactive astrocytes)", "not run")
print("\n=== PPT extended analyses A1-A8 (saved by the analyze stage) ===")
for a in ("A1_category_importance", "A2_diagnosis", "A3_braak", "A4_sex", "A5_per_class", "A6_cluster_size",
          "A7_donor_source", "A8_per_cohort_gain"):
    fs = sorted(glob.glob(f"{R}*/analysis/*/{a}.csv"))
    row(a, f"{len(fs)} file(s): " + ", ".join(f.split('/')[0] + '/' + f.split('/')[2] for f in fs[:4]) if fs else None)
f = sorted(glob.glob(f"{R}*/analysis/*/A4_sex.csv"))
if f:
    print(f"\nA4 sex ({f[0]}):\n" + pd.read_csv(f[0], index_col=0).round(3).to_string())
print("\n=== Extra results (not in the PPT) ===")
for name, p in (("ask-again", f"{R}/test_scores_main_resolve.csv"), ("hand-made prompt", f"{R}/test_scores_main_handmade.csv"),
                ("error audit", f"{R}_ext/error_audit.csv"), ("cost", f"{R}_ext/cost.csv"),
                ("LLM agreement", f"{R}_extpanel/extra_analysis.csv"), ("ensemble", f"{R}_extpanel/ensemble_scores.csv"),
                ("panel check", f"{R}_extpanel/test_scores_main_check.csv"), ("L2 v1", "results_l2/test_scores_main_resolve.csv")):
    row(name, "OK" if os.path.exists(p) else None)
print("\n=== Running now ===")
for s in (1, 2):
    row(f"seed {s} (final method)", mean_of([f"{R}_extpanel_seed{s}/test_scores_main_resolve.csv"], "optimized") or "running")
row("clustering resolution 0.5", mean_of([f"results_res05/test_scores_{h}_check.csv" for h in H], None) or "running")
row("clustering resolution 2.0", mean_of([f"results_res20/test_scores_{h}_check.csv" for h in H], None) or "running")
