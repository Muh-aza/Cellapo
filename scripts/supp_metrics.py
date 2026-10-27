"""Supplementary metrics in the style of the scGPT protocol (Ding et al., Nat Protoc 2026) and LICT
(Ye et al., Commun Biol 2025). CPU only, no LLM calls, no new runs: reads the saved held-out annotations.

For every held-out cohort (main split D7-D12, swap split D1-D6) and every method
(CellAPO final, default prompt, GPTCelltype-style prompt, CellTypist):
  1. cluster-level accuracy, macro precision, macro recall, macro-F1, Cohen's kappa
  2. nucleus-level accuracy (clusters weighted by their number of nuclei) and per-nucleus agreement with
     the author labels (n_cells x purity for correct clusters; a lower bound)
  3. pooled 8x8 confusion matrices (clusters and nuclei) and a figure
  4. mixed clusters (purity below the scoring threshold): how often the label equals the majority author
     label, by purity bin, and the stated confidence when the output has one

  python -u scripts/supp_metrics.py [config]        default config/full12_extpanel.yaml
Writes <out>/supp/: metrics_per_cohort.csv, metrics_summary.csv, confusion_<method>_{clusters,nuclei}.csv,
mixed_clusters.csv, Supp_confusion.png/.pdf. Only aggregate tables are printed.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, precision_recall_fscore_support

from llmanno.cli import _cfg, _out, _split
from llmanno.scoring import score
from llmanno.standardize import CLASSES

cfg = _cfg(sys.argv[1] if len(sys.argv) > 1 else "config/full12_extpanel.yaml")
out = _out(cfg)
mp = cfg["optimize"]["min_cluster_purity"]
CT_DIR = Path("results_full12/annotations/celltypist")
SUP = out / "supp"
SUP.mkdir(exist_ok=True)
CLS = list(CLASSES)


def find(half, prompt, d, order):
    for sub in order:
        p = out / "annotations" / sub.format(h=half) / f"{prompt}_{d}.json"
        if p.exists():
            return p
    c = sorted((out / "annotations").glob(f"{half}*/{prompt}_{d}.json"))
    return c[0] if c else None


METHODS = {   # name -> how to find the annotation file of held-out cohort d
    "CellAPO": lambda h, d: find(h, "optimized", d, ["{h}_check", "{h}_resolve", "{h}"]),
    "Default prompt": lambda h, d: find(h, "default", d, ["{h}_resolve", "{h}", "{h}_check"]),
    "GPTCelltype prompt": lambda h, d: find(h, "baseline", d, ["{h}_resolve", "{h}", "{h}_check"]),
    "CellTypist": lambda h, d: (CT_DIR / f"{d}.json") if (CT_DIR / f"{d}.json").exists() else None,
}

rows, mixed, used = [], [], {}
conf_c = {m: pd.DataFrame(0, index=CLS, columns=CLS + ["other"]) for m in METHODS}
conf_n = {m: pd.DataFrame(0.0, index=CLS, columns=CLS + ["other"]) for m in METHODS}
for half, swap in (("main", False), ("swap", True)):
    _, test_ids = _split(cfg, swap)
    for d in test_ids:
        for m, fn in METHODS.items():
            p = fn(half, d)
            if p is None:
                continue
            used.setdefault(m, set()).add(str(p.parent))
            a = pd.DataFrame(json.loads(p.read_text()))
            ref = score(a, mp)
            s = a[a["purity"] >= mp].copy()
            s = s[s["truth"].isin(CLS)]
            t, y = s["truth"].astype(str).values, s["pred"].astype(str).values
            labs = sorted(set(t) | set(y))
            pr, rc, f1, _ = precision_recall_fscore_support(t, y, labels=labs, average="macro", zero_division=0)
            prt, rct, f1t, _ = precision_recall_fscore_support(t, y, labels=sorted(set(t)), average="macro", zero_division=0)
            n = s["n_cells"].astype(float).values
            ok = (t == y)
            rows.append({"dataset": d, "half": half, "method": m, "clusters": len(s),
                         "accuracy": ok.mean(), "precision_macro": pr, "recall_macro": rc, "macro_f1_sklearn": f1,
                         "macro_f1_truthlabels": f1t, "macro_f1_pipeline": ref.get("macro_f1"),
                         "accuracy_pipeline": ref.get("accuracy"),
                         "kappa": cohen_kappa_score(t, y) if len(set(t) | set(y)) > 1 else np.nan,
                         "nucleus_accuracy": (n * ok).sum() / n.sum(),
                         "nucleus_agreement_lb": (n * s["purity"].values * ok).sum() / n.sum()})
            for tt, yy, nn in zip(t, y, n):
                col = yy if yy in CLS else "other"
                conf_c[m].loc[tt, col] += 1
                conf_n[m].loc[tt, col] += nn
            if m == "CellAPO":
                mx = a[a["purity"] < mp]
                for _, r in mx.iterrows():
                    mixed.append({"dataset": d, "half": half, "purity": r["purity"], "n_cells": r["n_cells"],
                                  "label_is_majority": str(r["pred"]) == str(r["truth"]),
                                  "confidence": r.get("confidence", np.nan)})
                if "confidence" in a:
                    for _, r in a[a["purity"] >= mp].iterrows():
                        mixed.append({"dataset": d, "half": half, "purity": r["purity"], "n_cells": r["n_cells"],
                                      "label_is_majority": str(r["pred"]) == str(r["truth"]),
                                      "confidence": r.get("confidence", np.nan), "scored": True})

T = pd.DataFrame(rows)
T["_o"] = T["dataset"].str[1:].astype(int)
T = T.sort_values(["method", "_o"]).drop(columns="_o")
T.to_csv(SUP / "metrics_per_cohort.csv", index=False)
cols = ["accuracy", "precision_macro", "recall_macro", "macro_f1_pipeline", "kappa", "nucleus_accuracy", "nucleus_agreement_lb"]
S = T.groupby("method")[cols].agg(["mean", "std"]).round(3)
S.to_csv(SUP / "metrics_summary.csv")
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
print("annotation folders used:", {k: sorted(v) for k, v in used.items()})
print("cohorts per method:", T.groupby("method").size().to_dict())
diff = np.minimum((T.macro_f1_sklearn - T.macro_f1_pipeline).abs(), (T.macro_f1_truthlabels - T.macro_f1_pipeline).abs())
print(f"check: sklearn macro-F1 reproduces the pipeline macro-F1 within 0.001 in {(diff < 1e-3).sum()}/{len(T)} cohort x method rows")
print("\n===== Mean (SD) over the 12 held-out cohorts =====")
print(T.groupby("method")[cols].mean().round(3).sort_values("macro_f1_pipeline").to_string())

for m in METHODS:
    conf_c[m].to_csv(SUP / f"confusion_{m.replace(' ', '_')}_clusters.csv")
    conf_n[m].round(0).to_csv(SUP / f"confusion_{m.replace(' ', '_')}_nuclei.csv")
print("\n===== CellAPO pooled confusion (clusters; rows = author label, columns = CellAPO) =====")
print(conf_c["CellAPO"].to_string())

if mixed:
    M = pd.DataFrame(mixed)
    M["scored"] = M.get("scored", False)
    M["scored"] = M["scored"].fillna(False).astype(bool)
    M.to_csv(SUP / "mixed_clusters.csv", index=False)
    mx = M[~M["scored"]].copy()
    mx["purity_bin"] = pd.cut(mx["purity"], [0, 0.4, 0.5, mp], include_lowest=True, right=False)
    print(f"\n===== Mixed clusters (purity < {mp}): {len(mx)} clusters, {int(mx.n_cells.sum())} nuclei =====")
    if len(mx):
        print(mx.groupby("purity_bin", observed=True).agg(clusters=("purity", "size"),
                                                          label_is_majority=("label_is_majority", "mean")).round(3).to_string())
    if M["confidence"].notna().any():
        cf = pd.to_numeric(M["confidence"], errors="coerce")
        print("mean stated confidence: scored-correct %.3f, scored-wrong %.3f, mixed %.3f" % (
            cf[M.scored & M.label_is_majority].mean(), cf[M.scored & ~M.label_is_majority].mean(), cf[~M.scored].mean()))

# figure: row-normalised confusion matrices (clusters) for default, GPTCelltype, CellTypist, CellAPO
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
show = [m for m in ("Default prompt", "GPTCelltype prompt", "CellTypist", "CellAPO") if conf_c[m].values.sum()]
fig, axs = plt.subplots(1, len(show), figsize=(3.3 * len(show), 3.5), layout="constrained")
axs = np.atleast_1d(axs)
for ax, m in zip(axs, show):
    c = conf_c[m]
    r = c.div(c.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    ax.imshow(r.values, cmap="Oranges", vmin=0, vmax=1, aspect="auto")
    for i in range(r.shape[0]):
        for j in range(r.shape[1]):
            if c.values[i, j]:
                ax.text(j, i, int(c.values[i, j]), ha="center", va="center", fontsize=6.5,
                        color="white" if r.values[i, j] > 0.6 else "black")
    ax.set_xticks(range(r.shape[1]), r.columns, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(r.shape[0]), r.index, fontsize=7)
    f1 = T[T.method == m]["macro_f1_pipeline"].mean()
    ax.set_title(f"{m}\nmacro-F1 {f1:.2f}", fontsize=8.5)
    ax.set_xlabel("Predicted", fontsize=7.5)
axs[0].set_ylabel("Author label (cluster majority)", fontsize=7.5)
fig.savefig(SUP / "Supp_confusion.png", dpi=300)
fig.savefig(SUP / "Supp_confusion.pdf")
print(f"\nwritten {SUP}/ (metrics_per_cohort.csv, metrics_summary.csv, confusion_*.csv, mixed_clusters.csv, Supp_confusion.png/pdf)")
print("ALL DONE")
