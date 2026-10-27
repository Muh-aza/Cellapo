"""scBaseCount-style analyses (Youngblut et al., Cell 2026) for CellAPO. CPU only, no LLM calls, aggregates only.

S1 Confidence tiers (scBaseCount: high/medium/low-confidence labels trade coverage for accuracy).
   Confidence of a cluster = number of the 5 local LLMs (same frozen CellAPO prompt) agreeing with Qwen3-32B.
   high = 5/5, medium = 3-4/5, low = <= 2/5. Coverage (clusters, nuclei) and accuracy per tier and cumulative.
S2 Evidence audit of disagreements (scBaseCount: manual review of agent-vs-reference disagreements).
   For held-out clusters where CellAPO v2 disagrees with the author label, compare the cluster's own expression of
   canonical markers (% of nuclei) for CellAPO's class vs the author's class: which label does the data support?
S3 Cost and scale (scBaseCount: tokens, cost, hours).
   LLM calls / tokens from the run logs; clusters and nuclei annotated at test time; tokens per cluster.
  python -u scripts/scbc_analyses.py
Writes results_full12_extpanel/paperstyle/S1_confidence_tiers.csv, S2_evidence_audit.csv, S3_cost.csv
"""
import ast
import glob
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from llmanno.cli import _cfg, _split
from llmanno.standardize import CLASSES

cfg = _cfg("config/full12_extpanel.yaml"); mp = cfg["optimize"]["min_cluster_purity"]
R = Path("results_full12_extpanel"); OUT = R / "paperstyle"; OUT.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 200)
SRC = {"Qwen3-32B": "results_full12_extpanel", "GPT-OSS-120B": "results_transfer_gptoss120b",
       "Llama-3.3-70B": "results_transfer_llama70b", "Qwen3-14B": "results_transfer_qwen14b", "Qwen3-8B": "results_transfer_qwen8b"}
SPLITS = [(h, _split(cfg, s)[1]) for h, s in (("main", False), ("swap", True))]

# ---------------- S1
rows = []
for half, test_ids in SPLITS:
    for d in test_ids:
        A = {}
        for m, root in SRC.items():
            f = Path(root) / "annotations" / f"{half}_resolve" / f"optimized_{d}.json"
            if f.exists():
                A[m] = pd.DataFrame(json.loads(f.read_text())).set_index("cluster")
        if "Qwen3-32B" not in A:
            continue
        b = A["Qwen3-32B"]; P = pd.DataFrame({m: a["pred"] for m, a in A.items()}).reindex(b.index)
        agree = P.eq(P["Qwen3-32B"], axis=0).sum(axis=1)
        for c in b.index:
            if b.at[c, "purity"] >= mp and b.at[c, "truth"] in CLASSES:
                rows.append({"dataset": d, "n_cells": b.at[c, "n_cells"], "agree": int(agree[c]), "n_models": P.shape[1],
                             "correct": b.at[c, "pred"] == b.at[c, "truth"]})
C = pd.DataFrame(rows)
if len(C):
    C["tier"] = pd.cut(C.agree, [0, 2, 4, 5], labels=["low (<=2/5)", "medium (3-4/5)", "high (5/5)"])
    t = C.groupby("tier", observed=True).agg(clusters=("correct", "size"), nuclei=("n_cells", "sum"), accuracy=("correct", "mean"))
    t["% clusters"] = 100 * t.clusters / t.clusters.sum(); t["% nuclei"] = 100 * t.nuclei / t.nuclei.sum()
    cum = []
    for k in (5, 4, 3, 2, 1):
        s = C[C.agree >= k]
        cum.append({"keep if >= k models agree": k, "% clusters kept": 100 * len(s) / len(C),
                    "% nuclei kept": 100 * s.n_cells.sum() / C.n_cells.sum(), "accuracy": s.correct.mean()})
    cum = pd.DataFrame(cum)
    t.round(3).to_csv(OUT / "S1_confidence_tiers.csv"); cum.round(3).to_csv(OUT / "S1_coverage_accuracy.csv", index=False)
    print(f"===== S1 · Confidence tiers (agreement of {C.n_models.max()} local LLMs with Qwen3-32B; {len(C)} held-out clusters) =====")
    print(t.round(3).to_string()); print(); print(cum.round(3).to_string(index=False))
else:
    print("S1: no annotations found")

# ---------------- S2
CANON = {"Exc": ["SLC17A7", "SATB2", "CAMK2A", "RBFOX3"], "Inh": ["GAD1", "GAD2", "SLC32A1"],
         "Oli": ["MBP", "PLP1", "MOG", "ST18"], "OPC": ["PDGFRA", "VCAN", "OLIG1"], "Ast": ["AQP4", "GFAP", "SLC1A2", "GJA1"],
         "Mic": ["CSF1R", "P2RY12", "CX3CR1", "PTPRC"], "End": ["CLDN5", "FLT1", "VWF"], "VLMC/Per": ["PDGFRB", "DCN", "COL1A2", "RGS5"]}


def pctmap(r):
    m = {}
    for g, v in zip(r.get("markers") or [], r.get("pct") or []):
        try:
            m[g] = float(v)
        except Exception:
            pass
    p = r.get("panel")
    if isinstance(p, str):
        try:
            p = ast.literal_eval(p)
        except Exception:
            p = None
    if isinstance(p, dict):
        for g, v in p.items():
            try:
                m[g] = float(v)
            except Exception:
                pass
    elif isinstance(p, list):
        for it in p:
            if isinstance(it, (list, tuple)) and len(it) == 2:
                try:
                    m[it[0]] = float(it[1])
                except Exception:
                    pass
    if m and max(m.values()) > 1.5:
        m = {g: v / 100 for g, v in m.items()}
    return m


def support(m, cls):
    v = [m[g] for g in CANON[cls] if g in m]
    return float(np.mean(v)) if v else np.nan


rows = []
for half, test_ids in SPLITS:
    for d in test_ids:
        for tag, name in (("v2", "v2 (reference)"), ("v2_tb", "v2 (textbook)")):
            f = R / "v2" / "annotations" / f"{tag}_{half}_{d}.json"
            if not f.exists():
                continue
            for r in json.loads(f.read_text()):
                if r.get("purity", 0) < mp or r.get("truth") not in CLASSES or r.get("pred") not in CLASSES or r["pred"] == r["truth"]:
                    continue
                m = pctmap(r); sp, st = support(m, r["pred"]), support(m, r["truth"])
                verdict = "no data" if np.isnan(sp) or np.isnan(st) else ("data favour CellAPO" if sp > st + 0.05 else
                          ("data favour author label" if st > sp + 0.05 else "ambiguous (<5 points)"))
                rows.append({"prompt": name, "dataset": d, "author": r["truth"], "cellapo": r["pred"], "n_cells": r.get("n_cells", 0),
                             "purity": r.get("purity"), "support_cellapo": sp, "support_author": st, "verdict": verdict})
E = pd.DataFrame(rows)
print("\n===== S2 · Evidence audit of held-out disagreements (CellAPO v2 vs author label) =====")
if len(E):
    E.groupby(["prompt", "verdict"]).agg(clusters=("verdict", "size"), nuclei=("n_cells", "sum")).to_csv(OUT / "S2_evidence_audit.csv")
    print(E.groupby(["prompt", "verdict"]).agg(clusters=("verdict", "size"), nuclei=("n_cells", "sum")).to_string())
    pairs = E[E.prompt == "v2 (textbook)"].groupby(["author", "cellapo"]).size().sort_values(ascending=False).head(8)
    print("\nmost common disagreements (author -> CellAPO v2 textbook):"); print(pairs.to_string())
    print("median purity of disagreeing clusters:", round(float(E.purity.median()), 3))
else:
    print("no disagreements found (or v2 annotation files missing)")

# ---------------- S3
use = []
for f in sorted(glob.glob("*log*.txt")):
    for line in Path(f).read_text(errors="ignore").splitlines():
        for part in re.findall(r"\{'calls': \d+, 'cached': \d+, 'input_tokens': \d+, 'output_tokens': \d+\}", line):
            u = ast.literal_eval(part); use.append({"log": f, **u})
U = pd.DataFrame(use)
print("\n===== S3 · Cost and scale =====")
if len(U):
    s = U.groupby("log")[["calls", "cached", "input_tokens", "output_tokens"]].sum()
    s.loc["TOTAL"] = s.sum(); s.to_csv(OUT / "S3_cost.csv"); print(s.to_string())
n_cl = n_nuc = 0
for half, test_ids in SPLITS:
    for d in test_ids:
        f = R / "v2" / "annotations" / f"v2_tb_{half}_{d}.json"
        if f.exists():
            a = json.loads(f.read_text()); n_cl += len(a); n_nuc += sum(int(x.get("n_cells", 0)) for x in a)
print(f"held-out test set: {n_cl} clusters representing {n_nuc} sampled nuclei (12 cohorts)")
v2l = Path("v2_main_log.txt").read_text(errors="ignore") if Path("v2_main_log.txt").exists() else ""
m = re.findall(r"test: \{'calls': (\d+), 'cached': (\d+), 'input_tokens': (\d+), 'output_tokens': (\d+)\}", v2l)
if m and n_cl:
    c, ca, ti, to = map(int, m[-1])
    print(f"v2 test (main split, 3 prompts/cluster): {ti / max(c, 1):.0f} input + {to / max(c, 1):.0f} output tokens per LLM call")
print("ALL DONE")
