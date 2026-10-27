"""Extended analyses — run after `test`; no new LLM calls.

  A1 category importance       which of the 9 prompt categories drive accuracy (optimization history)
  A2 AD vs. control            accuracy on cells from AD vs. control donors       (needs diagnosis_key)
  A3 Braak stage               accuracy along Braak 0–VI                          (needs braak_key)
  A4 sex                       accuracy in female vs. male donors                 (needs sex_key)
  A5 per cell type             which classes fail (rare types: End, VLMC/Per)
  A6 cluster size              accuracy vs. number of nuclei in the cluster
  A7 donor source              ROSMAP-derived vs. independent test cohorts        (dataset `source` field)
  A8 per cohort                gain of optimized over baseline in every held-out cohort

Leave-one-cohort-out is run with `optimize --loco Dk` + `test --loco Dk` + `analyze --loco Dk`.

Stratified accuracy (A2–A4) is cell-weighted: a cluster's label is counted for each cell of the
stratum inside it. Clusters below min_cluster_purity are excluded, as in scoring.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .prompts import SEARCH_SPACE
from .standardize import CLASSES

PROMPTS = ("baseline", "default", "optimized")


def _load_ann(out: Path, half: str, ids: list[str]) -> pd.DataFrame:
    rows = []
    for label in PROMPTS:
        for d in ids:
            f = out / "annotations" / half / f"{label}_{d}.json"
            if f.exists():
                a = pd.read_json(f)
                a["prompt"], a["dataset"] = label, d
                rows.append(a)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def category_importance(history: list[dict]) -> pd.DataFrame:
    """A1 — mean objective for each option of each category, and the spread (max - min) of
    those means: a simple, readable importance score. Trials are the optimizer's own samples,
    so treat it as indicative; confirm the top categories with a one-factor ablation."""
    h = pd.DataFrame([{**t["spec"], "objective": t["objective"]} for t in history])
    rows = []
    for cat in [c for c in h.columns if c != "objective"]:   # every category the run searched
        means = h.groupby(cat)["objective"].agg(["mean", "size"])
        best = means["mean"].idxmax()
        rows.append({"category": cat, "importance": float(means["mean"].max() - means["mean"].min()),
                     "best_option": best, "best_mean": float(means["mean"].max()),
                     "options_tried": int(len(means)), "trials": int(means["size"].sum())})
    return pd.DataFrame(rows).sort_values("importance", ascending=False)


def stratified(ann: pd.DataFrame, stratum: str, min_purity: float) -> pd.DataFrame:
    """A2–A4 — cell-weighted accuracy per stratum value and prompt."""
    if "strata" not in ann:
        return pd.DataFrame()
    a = ann[(ann["purity"] >= min_purity) & ann["truth"].isin(CLASSES)]
    rows = []
    for rec in a.itertuples():
        st = rec.strata if isinstance(rec.strata, dict) else {}
        for value, n in st.get(stratum, {}).items():
            rows.append({"prompt": rec.prompt, "dataset": rec.dataset, stratum: value, "n": n,
                         "correct": n * (rec.truth == rec.pred)})
    if not rows:
        return pd.DataFrame()
    t = pd.DataFrame(rows).groupby(["prompt", stratum])[["n", "correct"]].sum().reset_index()
    t["accuracy"] = t["correct"] / t["n"]
    return t


def per_class(ann: pd.DataFrame, min_purity: float) -> pd.DataFrame:
    """A5 — accuracy per true cell class and prompt (cluster level)."""
    a = ann[(ann["purity"] >= min_purity) & ann["truth"].isin(CLASSES)].assign(correct=lambda x: x["truth"] == x["pred"])
    return (a.groupby(["truth", "prompt"])["correct"].mean().unstack("prompt")
             .reindex(columns=[p for p in PROMPTS if p in a["prompt"].unique()]).round(3))


def by_size(ann: pd.DataFrame, min_purity: float) -> pd.DataFrame:
    """A6 — accuracy by cluster size bin."""
    a = ann[(ann["purity"] >= min_purity) & ann["truth"].isin(CLASSES)].assign(correct=lambda x: x["truth"] == x["pred"])
    a["size_bin"] = pd.cut(a["n_cells"], [0, 200, 1000, 5000, np.inf],
                           labels=["<200", "200–1k", "1k–5k", ">5k"])
    return a.groupby(["size_bin", "prompt"], observed=True)["correct"].mean().unstack("prompt").round(3)


def by_source(scores: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """A7 — mean metrics for ROSMAP-derived vs. independent cohorts."""
    s = scores.copy()
    s["source"] = s["dataset"].map(lambda d: cfg["datasets"][d].get("source", "unknown"))
    return s.groupby(["source", "prompt"])[["accuracy", "macro_f1"]].mean().round(3)


def per_cohort_gain(scores: pd.DataFrame) -> pd.DataFrame:
    """A8 — optimized minus baseline (and minus default), per held-out cohort."""
    w = scores.pivot_table(index=["dataset", "name"], columns="prompt", values="macro_f1")
    out = pd.DataFrame(index=w.index)
    if {"optimized", "baseline"} <= set(w.columns):
        out["gain_vs_baseline"] = w["optimized"] - w["baseline"]
    if {"optimized", "default"} <= set(w.columns):
        out["gain_vs_default"] = w["optimized"] - w["default"]
    return out.round(3)


def run_all(cfg: dict, out: Path, test_ids: list[str], half: str) -> dict:
    mp = cfg["optimize"]["min_cluster_purity"]
    adir = out / "analysis" / half
    adir.mkdir(parents=True, exist_ok=True)
    results = {}

    hist_f = out / f"optimize_history_{cfg['optimize']['objective']}_{half}.json"
    if hist_f.exists():
        results["A1_category_importance"] = category_importance(json.loads(hist_f.read_text()))

    ann = _load_ann(out, half, test_ids)
    if not ann.empty:
        for i, st in enumerate(("diagnosis", "braak", "sex"), start=2):
            t = stratified(ann, st, mp)
            if not t.empty:
                results[f"A{i}_{st}"] = t.pivot_table(index=st, columns="prompt", values="accuracy").round(3)
        results["A5_per_class"] = per_class(ann, mp)
        results["A6_cluster_size"] = by_size(ann, mp)

    sc_f = out / f"test_scores_{half}.csv"
    if sc_f.exists():
        scores = pd.read_csv(sc_f)
        results["A7_donor_source"] = by_source(scores, cfg)
        results["A8_per_cohort_gain"] = per_cohort_gain(scores)

    for name, tab in results.items():
        tab.to_csv(adir / f"{name}.csv")
        print(f"\n=== {name} ===\n{tab.to_string()}")
    if not results:
        print("nothing to analyze yet: run optimize and test first")
    return results
