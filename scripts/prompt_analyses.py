"""A1-A6 - analyses of the prompt itself, from saved results only (no LLM calls, seconds).

A1 landscape   : distribution of tuning macro-F1 over the 100 trials of each split (default = trial 0, best, spread).
A2 interactions: variance of the tuning objective explained by each component (eta^2) and by each pair of components
                 beyond their main effects (dummy-coded linear models; 100 trials per split, so pairs are indicative).
A3 per class   : held-out F1 per class, default prompt vs CellAPO (which classes the optimisation fixes); and, if the
                 history stores per-class scores, the component options that go with high per-class F1.
A4 stability   : option chosen by the best prompt and option frequencies among the top-10 trials, split 1 vs split 2.
A5 cost        : prompt length (characters / 4 ~ tokens, rendered for real clusters) vs tuning macro-F1; Pareto front.
A6 calibration : stated confidence of the final CellAPO answers vs correctness on held-out clusters (bins, ECE, AUROC).

  python -u scripts/prompt_analyses.py [config] [results]      defaults config/full12_extpanel.yaml results_full12_extpanel
Writes <results>/paperstyle/A*.csv and prints aggregate tables only.
"""
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from llmanno.cli import _cfg, _load, _split
from llmanno.prompts import PromptSpec, render
from llmanno.standardize import CLASSES

cfg = _cfg(sys.argv[1] if len(sys.argv) > 1 else "config/full12_extpanel.yaml")
R = Path(sys.argv[2] if len(sys.argv) > 2 else "results_full12_extpanel")
mp = cfg["optimize"]["min_cluster_purity"]
OUT = R / "paperstyle"; OUT.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 200)
COMP = ["instruction", "n_markers", "expr_stats", "context", "label_set", "reasoning", "few_shot", "self_check", "fmt", "panel"]

H = {}
for half in ("main", "swap"):
    f = R / f"optimize_history_macro_f1_{half}.json"
    if f.exists():
        h = pd.DataFrame(json.loads(f.read_text()))
        S = pd.json_normalize(h["spec"].tolist())
        H[half] = pd.concat([h[["trial", "objective"]].reset_index(drop=True), S.astype(str)], axis=1)
        H[half]["info"] = h["info"].values
comps = [c for c in COMP if all(c in x for x in H.values())]

# ---------------- A1 landscape
a1 = []
for half, h in H.items():
    o = h.objective.astype(float)
    a1.append({"split": half, "trials": len(o), "default (trial 0)": round(float(o.iloc[0]), 3), "min": round(o.min(), 3),
               "25%": round(o.quantile(.25), 3), "median": round(o.median(), 3), "75%": round(o.quantile(.75), 3),
               "best": round(o.max(), 3), "best trial": int(h.trial.iloc[o.idxmax()]),
               "trials within 0.02 of best": int((o >= o.max() - 0.02).sum())})
A1 = pd.DataFrame(a1); A1.to_csv(OUT / "A1_landscape.csv", index=False)
print("===== A1 · Prompt landscape: tuning macro-F1 over 100 trials =====\n" + A1.to_string(index=False))


# ---------------- A2 main effects and pairwise interactions
def r2(y, cols, df):
    X = np.ones((len(df), 1))
    for c in cols:
        X = np.column_stack([X, pd.get_dummies(df[c], drop_first=True).values.astype(float)])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ b
    return 1 - (res @ res) / ((y - y.mean()) @ (y - y.mean()))


a2m, a2p = [], []
for half, h in H.items():
    y = h.objective.astype(float).values
    for c in comps:
        if h[c].nunique() > 1:
            a2m.append({"split": half, "component": c, "eta2": round(r2(y, [c], h), 3), "options seen": h[c].nunique()})
    for a, b in itertools.combinations([c for c in comps if h[c].nunique() > 1], 2):
        inter = h[a] + "|" + h[b]
        base = r2(y, [a, b], h)
        full = r2(y, ["_ab"], h.assign(_ab=inter))                    # one mean per observed combination
        a2p.append({"split": half, "pair": f"{a} × {b}", "extra R2 from interaction": round(max(full - base, 0), 3),
                    "cells": inter.nunique()})
A2m, A2p = pd.DataFrame(a2m), pd.DataFrame(a2p)
A2m.to_csv(OUT / "A2_main_effects.csv", index=False); A2p.to_csv(OUT / "A2_interactions.csv", index=False)
print("\n===== A2 · Variance of tuning macro-F1 explained by each component (eta²) =====")
print(A2m.pivot_table(index="component", columns="split", values="eta2").sort_values(A2m.split.iloc[0], ascending=False).to_string())
print("\nTop pairwise interactions (extra R² beyond the two main effects; indicative, 100 trials):")
print(A2p.groupby("pair")["extra R2 from interaction"].mean().sort_values(ascending=False).head(8).round(3).to_string())


# ---------------- A3 per class: default vs CellAPO on held-out clusters
def per_class(ann):
    s = ann[ann.purity >= mp]
    out = {}
    for c in CLASSES:
        tp = ((s.truth == c) & (s.pred == c)).sum(); fp = ((s.truth != c) & (s.pred == c)).sum(); fn = ((s.truth == c) & (s.pred != c)).sum()
        out[c] = (2 * tp / (2 * tp + fp + fn)) if (tp + fp + fn) else np.nan
    return out


def load_ann(sub, prompt, d):
    f = R / "annotations" / sub / f"{prompt}_{d}.json"
    return pd.DataFrame(json.loads(f.read_text())) if f.exists() else None


a3 = []
for half, swap in (("main", False), ("swap", True)):
    _, test_ids = _split(cfg, swap)
    for d in test_ids:
        for name, sub, pr in (("Default prompt", f"{half}_resolve", "default"), ("GPTCelltype prompt", f"{half}_resolve", "baseline"),
                              ("CellAPO prompt", f"{half}_resolve", "optimized"), ("CellAPO final", f"{half}_check", "optimized")):
            a = load_ann(sub, pr, d)
            if a is not None:
                for c, v in per_class(a).items():
                    a3.append({"dataset": d, "method": name, "class": c, "F1": v})
A3 = pd.DataFrame(a3)
if len(A3):
    t3 = A3.pivot_table(index="class", columns="method", values="F1", aggfunc="mean").reindex(CLASSES).round(3)
    t3.to_csv(OUT / "A3_per_class.csv")
    print("\n===== A3 · Held-out F1 per class (mean over cohorts where the class is present) =====\n" + t3.to_string())
info0 = next((x for x in H.get("main", pd.DataFrame({"info": [None]}))["info"] if isinstance(x, dict)), None)
if isinstance(info0, dict):
    pcs = [k for k in info0 if isinstance(info0[k], dict) and set(info0[k]) & set(CLASSES)]
    print("history 'info' keys:", list(info0.keys())[:12], "| per-class entries:", pcs[:3])

# ---------------- A4 stability of choices between splits
a4 = []
for c in comps:
    row = {"component": c}
    for half, h in H.items():
        o = h.objective.astype(float)
        top = h.loc[o.sort_values(ascending=False).index[:10], c]
        row[f"best ({half})"] = h.loc[o.idxmax(), c]
        row[f"top-10 mode ({half})"] = f"{top.mode().iloc[0]} ({(top == top.mode().iloc[0]).sum()}/10)"
    if len(H) == 2:
        row["same best option"] = row["best (main)"] == row["best (swap)"]
    a4.append(row)
A4 = pd.DataFrame(a4); A4.to_csv(OUT / "A4_stability.csv", index=False)
print("\n===== A4 · Choices of the best prompts in the two splits =====\n" + A4.to_string(index=False))
if "same best option" in A4:
    print(f"Same best option in both splits for {int(A4['same best option'].sum())}/{len(A4)} components")

# ---------------- A5 prompt length vs accuracy
a5 = []
try:
    tune_ids, _ = _split(cfg, False)
    data = _load(cfg, tune_ids[:1]); df = next(iter(data.values())).head(5)
    for half, h in H.items():
        hist = json.loads((R / f"optimize_history_macro_f1_{half}.json").read_text())
        for i, r in h.iterrows():
            spec_raw = hist[i]["spec"]
            sp = PromptSpec(**spec_raw)
            L = []
            for _, cl in df.iterrows():
                st = {k: cl[k] for k in ("pct", "logfc", "neg_markers", "panel") if k in cl and cl[k] is not None}
                sy, us = render(sp, cl["markers"], **st)
                L.append((len(sy) + len(us)) / 4)
            a5.append({"split": half, "trial": int(r.trial), "tokens": float(np.mean(L)), "objective": float(r.objective)})
except Exception as e:
    print("A5 skipped:", e)
if a5:
    A5 = pd.DataFrame(a5)
    A5["pareto"] = False
    for half, g in A5.groupby("split"):
        best = -1
        for i in g.sort_values("tokens").index:
            if A5.at[i, "objective"] > best:
                A5.at[i, "pareto"] = True; best = A5.at[i, "objective"]
    A5.to_csv(OUT / "A5_cost.csv", index=False)
    print("\n===== A5 · Prompt length (≈ tokens) vs tuning macro-F1: Pareto-optimal trials =====")
    print(A5[A5.pareto].sort_values(["split", "tokens"]).round(3).to_string(index=False))
    for half, g in A5.groupby("split"):
        b = g.loc[g.objective.idxmax()]; near = g[g.objective >= b.objective - 0.02].sort_values("tokens").iloc[0]
        print(f"{half}: best {b.objective:.3f} at {b.tokens:.0f} tokens; cheapest within 0.02: {near.objective:.3f} at {near.tokens:.0f} tokens")


# ---------------- A6 calibration of stated confidence
def conf_of(raw):
    for t in (raw if isinstance(raw, list) else [raw]):
        m = re.search(r'"?confidence"?\s*[:=]\s*([0-9]*\.?[0-9]+)', str(t))
        if m:
            v = float(m.group(1)); return v / 100 if v > 1 else v
    return np.nan


rows = []
for half, swap in (("main", False), ("swap", True)):
    _, test_ids = _split(cfg, swap)
    for d in test_ids:
        a = load_ann(f"{half}_check", "optimized", d)
        if a is None:
            continue
        a = a[a.purity >= mp]
        for _, r in a.iterrows():
            rows.append({"conf": conf_of(r.get("raw_answers")), "correct": r["pred"] == r["truth"], "agree": r.get("repeat_agreement")})
C6 = pd.DataFrame(rows)
if len(C6) and C6.conf.notna().any():
    c = C6.dropna(subset=["conf"])
    c["bin"] = pd.cut(c.conf, [0, .5, .7, .8, .9, .95, 1.0001], include_lowest=True)
    t6 = c.groupby("bin", observed=True).agg(clusters=("correct", "size"), mean_confidence=("conf", "mean"), accuracy=("correct", "mean")).round(3)
    ece = float((t6.clusters * (t6.mean_confidence - t6.accuracy).abs()).sum() / t6.clusters.sum())
    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(~c.correct, -c.conf) if c.correct.nunique() == 2 else np.nan
    t6.to_csv(OUT / "A6_calibration.csv")
    print("\n===== A6 · Stated confidence vs accuracy (final CellAPO, held-out clusters) =====\n" + t6.to_string())
    print(f"clusters with a confidence: {len(c)}/{len(C6)}; ECE = {ece:.3f}; AUROC for detecting errors = {auc:.3f}")
else:
    print("\nA6: no confidence values found in raw_answers")
print("ALL DONE")
