"""Extra analyses of the FINAL method from saved answers (no LLM calls, CPU only).

  python scripts/extra_analysis.py
 A) Model agreement as a label-free confidence signal: for every held-out cluster, how many of the large LLMs
    given the same final prompt (Qwen3-32B, Llama-3.3-70B, Qwen3-14B, gpt-oss-120b) agree with the final answer.
    If full agreement means near-perfect accuracy, users only need to review the disagreeing clusters.
 B) Accuracy of the final method by cluster size and by cluster purity.
 C) Remaining errors of the final method (after panel check), by true class and LLM answer.
"""
import glob
import json
import os

import numpy as np
import pandas as pd

R = "results_full12"
FINAL = f"{R}_extpanel/annotations/{{h}}_check/optimized_{{d}}.json"
OTHERS = {"Qwen3-32B (no check)": f"{R}_extpanel/annotations/{{h}}_resolve/optimized_{{d}}.json",
          "Llama-3.3-70B": "results_transfer_llama70b/annotations/{h}_resolve/optimized_{d}.json",
          "Qwen3-14B": "results_transfer_qwen14b/annotations/{h}_resolve/optimized_{d}.json",
          "gpt-oss-120b": "results_transfer_gptoss120b/annotations/{h}_resolve/optimized_{d}.json"}
CL = ["Exc", "Inh", "Oli", "OPC", "Ast", "Mic", "End", "VLMC/Per"]
pd.set_option("display.width", 200)

rows = []
for h, ids in (("main", range(7, 13)), ("swap", range(1, 7))):
    for i in ids:
        d = f"D{i}"
        f = FINAL.format(h=h, d=d)
        if not os.path.exists(f):
            continue
        a = pd.DataFrame(json.load(open(f))).set_index("cluster")
        other = {}
        for m, pat in OTHERS.items():
            g = pat.format(h=h, d=d)
            if os.path.exists(g):
                other[m] = pd.DataFrame(json.load(open(g))).set_index("cluster")["pred"]
        for c, r in a.iterrows():
            if r["purity"] < 0.6 or r["truth"] not in CL:
                continue
            votes = [s.get(c) for m, s in other.items() if m != "Qwen3-32B (no check)"]
            rows.append({"dataset": d, "cluster": c, "truth": r["truth"], "pred": r["pred"], "n_cells": r["n_cells"],
                         "purity": r["purity"], "correct": r["truth"] == r["pred"],
                         "n_other_models": len(votes), "n_agree": sum(v == r["pred"] for v in votes)})
t = pd.DataFrame(rows)
print(f"held-out clusters: {len(t)}   final method accuracy: {t.correct.mean():.3f}   errors: {(~t.correct).sum()}")

print("\n== A) Agreement of the other large LLMs with the final answer (label-free confidence) ==")
k = int(t.n_other_models.max()) if len(t) else 0
t["agreement"] = t.n_agree.astype(str) + f" of {k}"
A = t.groupby("agreement").agg(clusters=("correct", "size"), accuracy=("correct", "mean"), errors=("correct", lambda x: int((~x).sum())))
A["share of clusters"] = (A.clusters / len(t)).round(3)
print(A.sort_index(ascending=False).round(3).to_string())
full = t[t.n_agree == k]
print(f"-> all {k} other LLMs agree on {len(full)} clusters ({len(full) / len(t):.0%}), accuracy {full.correct.mean():.3f}; "
      f"the remaining {len(t) - len(full)} clusters hold {int((~t[t.n_agree < k].correct).sum())} of {int((~t.correct).sum())} errors")

print("\n== B) Final method accuracy by cluster size and purity ==")
t["size"] = pd.cut(t.n_cells, [0, 200, 500, 1000, 5000, np.inf], labels=["<200", "200-500", "500-1k", "1k-5k", ">5k"])
t["purity bin"] = pd.cut(t.purity, [0.6, 0.8, 0.9, 0.99, 1.0], labels=["0.6-0.8", "0.8-0.9", "0.9-0.99", "0.99-1"], include_lowest=True)
for col in ("size", "purity bin"):
    print(t.groupby(col, observed=True).agg(clusters=("correct", "size"), accuracy=("correct", "mean")).round(3).to_string(), "\n")

print("== C) Remaining errors of the final method ==")
e = t[~t.correct]
print(pd.crosstab(e.truth, e.pred).to_string())
print("\n" + e[["dataset", "cluster", "truth", "pred", "n_cells", "purity", "n_agree"]].sort_values(["truth", "dataset"]).to_string(index=False))
t.to_csv(f"{R}_extpanel/extra_analysis.csv", index=False)
print(f"\ntable: {R}_extpanel/extra_analysis.csv")
