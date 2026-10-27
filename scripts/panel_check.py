"""Panel check (label-free verification step, after ask-again).

For every cluster, compare the LLM's answer with the fixed textbook panel measured in that cluster
(2 genes per class, chosen a priori). If the panel clearly points to another class
(that class's genes in >= 30% of nuclei on average, the answer's genes in < 15%), ask the LLM ONCE more,
showing it this disagreement. The LLM decides; nothing is overruled by the rule itself.
Thresholds are the same ones defined for the error audit, fixed before this step was run.
Never looks at the reference labels.

  python -u scripts/panel_check.py [config]        default config/full12_extpanel.yaml (Qwen3-32B must be served)
Reports tuning cohorts (no test information) and held-out cohorts, both halves.
Writes <out>/test_scores_{half}_check.csv and annotations/{half}_check/
"""
import json
import sys

import pandas as pd
from scipy.stats import wilcoxon

from llmanno.cli import _cfg, _client, _load, _out, _split
from llmanno.llm import parse_answer
from llmanno.prompts import CLASS_NAMES, PromptSpec, render
from llmanno.scoring import score
from llmanno.standardize import CLASSES, standardize

_cfg(sys.argv[1] if len(sys.argv) > 1 else "config/full12_extpanel.yaml")   # switches level (lung) before NOTE is built

GENES = {"Exc": ["SLC17A7", "SATB2"], "Inh": ["GAD1", "GAD2"], "Oli": ["MBP", "MOBP"], "OPC": ["PDGFRA", "CSPG4"],
         "Ast": ["AQP4", "GJA1"], "Mic": ["P2RY12", "CSF1R"], "End": ["CLDN5", "FLT1"], "VLMC/Per": ["PDGFRB", "DCN"]}
from llmanno import lung as _lung
if _lung.ACTIVE:
    GENES = _lung.CHECK_GENES
    from llmanno import standardize as _st
    standardize = _st.standardize
HI, LO = 0.30, 0.15
NOTE = ("\n\nCheck against a fixed textbook marker panel measured in this cluster: the {top} genes {tg} are expressed in "
        "{tp} of " + ("cells" if _lung.ACTIVE else "nuclei") + ", while the textbook genes of your answer ({ans}: {ag}) are expressed in {ap}. "
        "Reconsider all the evidence and answer again with exactly one of: " + "; ".join(CLASS_NAMES[c] for c in CLASSES)
        + ". Answer with the cell type name only.")


def pct(p, gs):
    return ", ".join(f"{g} {round(100 * p.get(g, 0))}%" for g in gs)


cfg = _cfg(sys.argv[1] if len(sys.argv) > 1 else "config/full12_extpanel.yaml")
out = _out(cfg)
mp = cfg["optimize"]["min_cluster_purity"]
res = []
for half, swap in (("main", False), ("swap", True)):
    tune_ids, test_ids = _split(cfg, swap)
    spec = PromptSpec(**json.loads((out / f"best_prompt_macro_f1_{half}.json").read_text()))
    client = _client(cfg, tune_ids + test_ids)
    for role, ids in (("tuning", tune_ids), ("held-out", test_ids)):
        for d in ids:
            f = out / "annotations" / (f"{half}_resolve" if role == "held-out" else f"{half}_tune_resolve") / f"optimized_{d}.json"
            if role == "held-out":
                ann = pd.DataFrame(json.loads(f.read_text()))
            else:   # tuning cohorts: annotate with the same prompt + ask-again first (cached where possible)
                from llmanno.annotate import annotate
                ann = annotate(_load(cfg, [d])[d], client, spec, cfg["llm"]["n_repeats"], resolve=True)
            before = score(ann, mp)
            todo, asks = [], []
            for i, r in ann.iterrows():
                p = r.get("panel") if isinstance(r.get("panel"), dict) else {}
                if not p or r["pred"] not in GENES:
                    continue
                sc = {k: sum(p.get(g, 0) for g in gs) / 2 for k, gs in GENES.items()}
                top = max(sc, key=sc.get)
                if top != r["pred"] and sc[top] >= HI and sc[r["pred"]] < LO:
                    st = {k: r[k] for k in ("pct", "logfc", "neg_markers", "panel") if k in r and r[k] is not None}
                    sy, us = render(spec, r["markers"], **st)
                    us += NOTE.format(top=CLASS_NAMES[top], tg=", ".join(GENES[top]), tp=pct(p, GENES[top]),
                                      ans=CLASS_NAMES[r["pred"]], ag=", ".join(GENES[r["pred"]]), ap=pct(p, GENES[r["pred"]]))
                    todo.append(i); asks.append((sy, us, 0))
            new = ann.copy()
            for i, t in zip(todo, client.complete_many(asks)):
                a = standardize(parse_answer(t))
                new.at[i, "checked_from"] = new.at[i, "pred"]
                if a in CLASSES:
                    new.at[i, "pred"] = a
            after = score(new, mp)
            if role == "held-out":
                (out / "annotations" / f"{half}_check").mkdir(parents=True, exist_ok=True)
                new.to_json(out / "annotations" / f"{half}_check" / f"optimized_{d}.json", orient="records", indent=1)
            res.append({"half": half, "role": role, "dataset": d, "re-asked": len(todo),
                        "changed": int((new["pred"] != ann["pred"]).sum()),
                        "acc_before": before["accuracy"], "acc_after": after["accuracy"],
                        "f1_before": before["macro_f1"], "f1_after": after["macro_f1"]})
            print(res[-1], flush=True)

t = pd.DataFrame(res)
for half in ("main", "swap"):
    h = t[(t.half == half) & (t.role == "held-out")]
    pd.DataFrame([{"dataset": r.dataset, "prompt": "optimized+check", "accuracy": r.acc_after, "macro_f1": r.f1_after}
                  for r in h.itertuples()]).to_csv(out / f"test_scores_{half}_check.csv", index=False)
for role in ("tuning", "held-out"):
    x = t[t.role == role]
    print(f"\n===== {role} cohorts ({len(x)}): clusters re-asked {x['re-asked'].sum()}, answers changed {x.changed.sum()}")
    print(x[["acc_before", "acc_after", "f1_before", "f1_after"]].mean().round(3).to_string())
    for m in ("acc", "f1"):
        dd = (x[f"{m}_after"] - x[f"{m}_before"]).values
        if (dd != 0).any():
            print(f"  {m}: wins {(dd > 0).sum()}, losses {(dd < 0).sum()}, mean {dd.mean():+.3f}, p = {wilcoxon(dd).pvalue:.4f}")
print("usage:", client.usage)
