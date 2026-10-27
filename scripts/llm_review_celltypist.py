"""LLM + CellTypist combined: the LLM reviews the clusters where reference mapping disagrees with it.

For every held-out cluster, take the final LLM label (optimized prompt + constrained re-query + marker-consistency
check) and the CellTypist label (adult human PFC model, majority voting over the same clusters). Where both
are one of the 8 classes and they disagree, the LLM is asked ONCE more with the same optimized prompt plus a note
giving the classifier's suggestion; the LLM decides. Never looks at the reference labels (label-free).

  python -u scripts/llm_review_celltypist.py [config]      default config/full12_extpanel.yaml (Qwen3-32B served)
Needs: <out>/annotations/{main,swap}_check/optimized_Dk.json   (scripts/panel_check.py)
       results_full12/annotations/celltypist/Dk.json            (scripts/reference_mapping.py)
Writes <out>/llm_celltypist_review.csv (per cohort) and annotations/{half}_review/.
"""
import json
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon

from llmanno.cli import _cfg, _client, _out, _split
from llmanno.llm import parse_answer
from llmanno.prompts import CLASS_NAMES, PromptSpec, render
from llmanno.scoring import score
from llmanno.standardize import CLASSES, standardize

CT_DIR = Path("results_full12/annotations/celltypist")
COUNT_COHORTS = {"D7", "D8", "D9", "D10", "D12"}   # scTE count matrices (CellTypist weak there)
NOTE = ("\n\nA reference-based classifier trained on an adult human prefrontal cortex atlas labels this cluster as "
        "{ct}. Your answer was {ans}. Reconsider all the evidence and answer again with exactly one of: "
        + "; ".join(CLASS_NAMES[c] for c in CLASSES) + ". Answer with the cell type name only.")

cfg = _cfg(sys.argv[1] if len(sys.argv) > 1 else "config/full12_extpanel.yaml")
out = _out(cfg)
mp = cfg["optimize"]["min_cluster_purity"]
rows = []
for half, swap in (("main", False), ("swap", True)):
    tune_ids, test_ids = _split(cfg, swap)
    spec = PromptSpec(**json.loads((out / f"best_prompt_macro_f1_{half}.json").read_text()))
    client = _client(cfg, test_ids)
    for d in test_ids:
        llm = pd.DataFrame(json.loads((out / "annotations" / f"{half}_check" / f"optimized_{d}.json").read_text()))
        ct = pd.DataFrame(json.loads((CT_DIR / f"{d}.json").read_text()))[["cluster", "pred"]].rename(columns={"pred": "ct"})
        ann = llm.merge(ct, on="cluster", how="left")
        ann["ct"] = ann["ct"].fillna("Unknown")
        ct_ann = ann.copy(); ct_ann["pred"] = ct_ann["ct"]
        todo, asks = [], []
        for i, r in ann.iterrows():
            if r["ct"] in CLASSES and r["pred"] in CLASSES and r["ct"] != r["pred"]:
                st = {k: r[k] for k in ("pct", "logfc", "neg_markers", "panel") if k in r and r[k] is not None}
                sy, us = render(spec, r["markers"], **st)
                us += NOTE.format(ct=CLASS_NAMES[r["ct"]], ans=CLASS_NAMES[r["pred"]])
                todo.append(i); asks.append((sy, us, 0))
        new = ann.copy()
        for i, t in zip(todo, client.complete_many(asks)):
            a = standardize(parse_answer(t))
            if a in CLASSES:
                new.at[i, "pred"] = a
        (out / "annotations" / f"{half}_review").mkdir(parents=True, exist_ok=True)
        new.to_json(out / "annotations" / f"{half}_review" / f"optimized_{d}.json", orient="records", indent=1)
        s_llm, s_ct, s_rev = score(ann, mp), score(ct_ann, mp), score(new, mp)
        moved = new.loc[todo]
        rows.append({"dataset": d, "half": half, "data": "count matrix" if d in COUNT_COHORTS else "normalized",
                     "clusters": len(ann), "disagree": len(todo),
                     "took_celltypist": int((moved["pred"] == moved["ct"]).sum()),
                     "kept_llm": int((moved["pred"] == ann.loc[todo, "pred"]).sum()),
                     "f1_llm": s_llm["macro_f1"], "f1_celltypist": s_ct.get("macro_f1"), "f1_review": s_rev["macro_f1"],
                     "acc_llm": s_llm["accuracy"], "acc_celltypist": s_ct.get("accuracy"), "acc_review": s_rev["accuracy"]})
        print(rows[-1], flush=True)

t = pd.DataFrame(rows)
t["_o"] = t["dataset"].str[1:].astype(int); t = t.sort_values("_o").drop(columns="_o")
t.to_csv(out / "llm_celltypist_review.csv", index=False)
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 20)
print("\n===== LLM + CellTypist review, 12 held-out cohorts =====")
print(t[["dataset", "data", "disagree", "took_celltypist", "f1_llm", "f1_celltypist", "f1_review"]].round(3).to_string(index=False))
print("\nMean macro-F1 / accuracy:")
for g, x in [("all 12", t)] + list(t.groupby("data")):
    print(f"  {g:13s} LLM {x.f1_llm.mean():.3f} / {x.acc_llm.mean():.3f}   CellTypist {x.f1_celltypist.mean():.3f} / "
          f"{x.acc_celltypist.mean():.3f}   LLM review {x.f1_review.mean():.3f} / {x.acc_review.mean():.3f}")
for other in ("f1_llm", "f1_celltypist"):
    dd = (t.f1_review - t[other]).values
    if (dd != 0).any():
        print(f"Review vs {other[3:]}: better {(dd > 0).sum()}, worse {(dd < 0).sum()}, mean {dd.mean():+.3f}, "
              f"paired Wilcoxon P = {wilcoxon(dd).pvalue:.4f}")
print(f"Disagreements re-asked: {t.disagree.sum()}; LLM switched to CellTypist label in {t.took_celltypist.sum()}, kept its own in {t.kept_llm.sum()}")
print("usage:", client.usage)
