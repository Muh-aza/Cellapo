"""Error audit (no LLM calls): for every held-out cluster our final method got wrong, check the textbook
marker genes measured in that cluster and decide who is more likely right.

For each of the 8 classes a canonical score = mean % of nuclei expressing its 2 textbook genes
(fixed a priori: the 17-gene panel of the markers stage). For a wrong cluster with reference label T and
LLM answer P:
  reference supported   score(T) is the top class and >= 0.30            -> a real LLM error
  LLM supported         score(P) is the top class, >= 0.30, score(T) < 0.15 -> reference label likely wrong
  unclear               anything else (no class clearly expressed, or mixed / low-quality cluster)

  python scripts/error_audit.py [annotation run dir] [panel run dir]
    default: results_full12_ext (final method, + ask-again) and results_full12_panel (same clusters, with panel %)
Writes <run>/error_audit.csv
"""
import glob
import json
import sys

import pandas as pd

RUN = sys.argv[1] if len(sys.argv) > 1 else "results_full12_ext"
PAN = sys.argv[2] if len(sys.argv) > 2 else "results_full12_panel"
GENES = {"Exc": ["SLC17A7", "SATB2"], "Inh": ["GAD1", "GAD2"], "Oli": ["MBP", "MOBP"], "OPC": ["PDGFRA", "CSPG4"],
         "Ast": ["AQP4", "GJA1"], "Mic": ["P2RY12", "CSF1R"], "End": ["CLDN5", "FLT1"], "VLMC/Per": ["PDGFRB", "DCN"]}
CL = list(GENES)

panel = {}
for f in glob.glob(f"{PAN}/markers/D*.json"):
    d = f.split("/")[-1][:-5]
    for c in json.load(open(f))["clusters"]:
        panel[(d, c["cluster"])] = (c.get("panel") or {}, c["n_cells"])

rows, n_all, n_skip = [], 0, 0
for f in sorted(glob.glob(f"{RUN}/annotations/[ms]*_resolve/optimized_D*.json")):
    d = f.split("_")[-1][:-5]
    for r in json.load(open(f)):
        if r["purity"] < 0.6 or r["truth"] not in CL:
            continue
        n_all += 1
        if r["pred"] == r["truth"]:
            continue
        p, n = panel.get((d, r["cluster"]), ({}, None))
        if not p or n != r["n_cells"]:          # not the same cluster in the panel run
            n_skip += 1
            continue
        sc = {k: sum(p.get(g, 0) for g in gs) / len(gs) for k, gs in GENES.items()}
        top = max(sc, key=sc.get)
        T, P = r["truth"], r["pred"]
        if top == T and sc[T] >= 0.30:
            verdict = "reference supported (LLM error)"
        elif P in sc and top == P and sc[P] >= 0.30 and sc[T] < 0.15:
            verdict = "LLM supported (reference likely wrong)"
        else:
            verdict = "unclear (mixed / low quality)"
        rows.append({"dataset": d, "cluster": r["cluster"], "n_cells": r["n_cells"], "purity": round(r["purity"], 2),
                     "reference": T, "LLM": P, "verdict": verdict, "top_canonical": top,
                     **{f"{k} %": round(100 * v) for k, v in sc.items()},
                     "top markers": ", ".join(r["markers"][:8])})

t = pd.DataFrame(rows)
print(f"run: {RUN}   held-out clusters scored: {n_all}   wrong: {len(t) + n_skip}   audited: {len(t)}   not matched: {n_skip}")
if len(t):
    t.to_csv(f"{RUN}/error_audit.csv", index=False)
    print("\n== Verdict ==")
    print(t.verdict.value_counts().to_string())
    print("\n== Verdict by reference label ==")
    print(pd.crosstab(t.reference, t.verdict).to_string())
    pd.set_option("display.width", 250)
    for v in t.verdict.unique():
        print(f"\n== {v} ==")
        print(t[t.verdict == v][["dataset", "cluster", "n_cells", "reference", "LLM"] + [f"{k} %" for k in CL]]
              .to_string(index=False))
    print(f"\ntable: {RUN}/error_audit.csv")
