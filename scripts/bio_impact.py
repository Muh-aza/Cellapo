"""Does better annotation change the biology? (no LLM calls, CPU only)

For every held-out cohort with AD and control donors, compute the AD-vs-control change in cell-type
proportions (log2 of the proportion in AD / proportion in control) three times, labelling every cluster
with (a) the reference (author) label, (b) the default prompt, (c) our final method. Then ask how close
(b) and (c) come to the reference conclusions: correlation of the effects, mean absolute error, and
how often the direction (more vs fewer in AD) is wrong for effects of at least 1.25-fold.
Cell counts per diagnosis come from the per-cluster strata saved by the markers stage.
Pooled nuclei, not donor-level statistics: an effect-size comparison, not a disease-association test.

  python scripts/bio_impact.py
"""
import glob
import json
import os

import numpy as np
import pandas as pd

R = "results_full12"
CL = ["Exc", "Inh", "Oli", "OPC", "Ast", "Mic", "End", "VLMC/Per"]
SRC = {"default prompt": f"{R}/annotations/{{h}}_resolve/default_{{d}}.json",
       "final method": f"{R}_extpanel/annotations/{{h}}_check/optimized_{{d}}.json"}


def DX(v):
    v = str(v).strip().lower()
    if "mci" in v:
        return None
    if "alzheimer" in v or v in ("ad", "ad dementia"):
        return "AD"
    if any(k in v for k in ("control", "unaffected", "healthy", "nci")) or v in ("ct", "ctrl", "non-ad", "nonad"):
        return "Control"
    return None


def props(a, col):
    """cells per (diagnosis, class) under the labelling in column col"""
    n = {}
    for r in a.itertuples():
        lab = getattr(r, col)
        st = r.strata if isinstance(r.strata, dict) else {}
        for v, c in (st.get("diagnosis") or {}).items():
            g = DX(v)
            if g and lab in CL:
                n[(g, lab)] = n.get((g, lab), 0) + c
    if not n:
        return None
    t = pd.Series(n).unstack(0).reindex(CL).fillna(0)
    return t / t.sum() if {"AD", "Control"} <= set(t.columns) else None


rows = []
for h, ids in (("main", range(7, 13)), ("swap", range(1, 7))):
    for i in ids:
        d = f"D{i}"
        ref = None
        for name, pat in SRC.items():
            f = pat.format(h=h, d=d)
            if not os.path.exists(f):
                continue
            a = pd.DataFrame(json.load(open(f)))
            if "strata" not in a:
                continue
            if ref is None:
                ref = props(a, "truth")
            p = props(a, "pred")
            if ref is None or p is None:
                continue
            for c in CL:
                if ref.loc[c, "AD"] > 0 and ref.loc[c, "Control"] > 0:
                    eps = 1e-4
                    rows.append({"dataset": d, "class": c, "labels": name,
                                 "ref_log2": np.log2((ref.loc[c, "AD"] + eps) / (ref.loc[c, "Control"] + eps)),
                                 "log2": np.log2((p.loc[c, "AD"] + eps) / (p.loc[c, "Control"] + eps)),
                                 "ref_prop": ref.loc[c].mean(), "prop": p.loc[c].mean()})
t = pd.DataFrame(rows)
if t.empty:
    raise SystemExit("no cohort with diagnosis strata found")
print(f"cohorts with AD and control donors: {sorted(t.dataset.unique(), key=lambda x: int(x[1:]))}")
out = []
for name, g in t.groupby("labels"):
    big = g[g.ref_log2.abs() >= np.log2(1.25)]
    out.append({"labels": name, "class x cohort effects": len(g),
                "r with reference effect": round(float(np.corrcoef(g.ref_log2, g.log2)[0, 1]), 3),
                "mean |error| (log2)": round(float((g.log2 - g.ref_log2).abs().mean()), 3),
                "direction wrong (>=1.25-fold effects)": f"{int((np.sign(big.log2) != np.sign(big.ref_log2)).sum())} of {len(big)}",
                "mean |proportion error|": round(float((g.prop - g.ref_prop).abs().mean()), 4)})
print("\n== How close are AD-vs-control conclusions to those from the reference labels? ==")
print(pd.DataFrame(out).set_index("labels").T.to_string())
w = t.pivot_table(index=["dataset", "class"], columns="labels", values="log2")
w.insert(0, "reference", t.groupby(["dataset", "class"]).ref_log2.first())
print("\n== log2(AD / control) cell-type proportion, per cohort and class ==")
print(w.round(2).to_string())
print("\n== mean over cohorts, per class ==")
print(w.groupby(level="class").mean().reindex(CL).round(2).to_string())
t.to_csv(f"{R}_extpanel/bio_impact.csv", index=False)
print(f"\ntable: {R}_extpanel/bio_impact.csv")
