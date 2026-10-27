"""A2 · Unseen cell type (open-set test): what does CellAPO do with a cell type that is NOT in its label list?

For each held-out class K (OPC, microglia, endothelial, VLMC/pericyte, astrocyte):
  * K is removed from the label list, from the constrained re-query list, from the worked examples and from the
    canonical marker panel shown to the LLM (its marker genes stay in the cluster's own marker list - that is the data);
  * two variants:  "+unknown"  the list ends with "none of these: unknown or novel cell type"
                   "forced"    the list has only the 7 remaining classes (as a user who forgot a class would run it).
The frozen CellAPO prompt of each split is applied to its 6 held-out cohorts (12 cohorts in total).
Temperature 0, one answer per cluster, constrained re-query as in the test stage; no consistency check.

Outcomes for clusters of class K (purity >= 0.6):   Unknown (safe)  /  wrong known class (unsafe)  /
  the LLM insisted on the true class K although it was not offered (also safe).
For all other clusters: accuracy and false "Unknown" rate (cost of offering Unknown).

  python -u scripts/open_set.py                 (Qwen3-32B served; ~3,000 LLM calls)
Writes <out>/open_set.csv (per cohort x class x variant) and open_set_summary.txt. Aggregates only.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from llmanno.cli import _cfg, _client, _load, _out, _split   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config/full12_extpanel.yaml")
ap.add_argument("--classes", nargs="*", default=["OPC", "Mic", "End", "VLMC/Per", "Ast"])
ap.add_argument("--keep-named", action="store_true", help="novel-type rule: if the LLM names a specific cell type that was "
                "NOT offered, keep it (flag as possibly novel) instead of forcing a re-query")
args = ap.parse_args()
cfg = _cfg(args.config)

import llmanno.annotate as AN                        # noqa: E402
import llmanno.prompts as P                          # noqa: E402
from llmanno.annotate import annotate                # noqa: E402
from llmanno.prompts import PromptSpec               # noqa: E402
from llmanno.standardize import CLASSES, standardize  # noqa: E402

out, MP = _out(cfg), cfg["optimize"]["min_cluster_purity"]
PANEL_GENES = {"Exc": ["SLC17A7", "SATB2"], "Inh": ["GAD1", "GAD2"], "Oli": ["MBP", "MOBP"], "OPC": ["PDGFRA", "CSPG4"],
               "Ast": ["AQP4", "GJA1"], "Mic": ["P2RY12", "CSF1R"], "End": ["CLDN5", "FLT1"], "VLMC/Per": ["PDGFRB", "DCN"]}
FS0, RA0, AC0, PC0 = list(P.FEW_SHOT), AN.RESOLVE_ASK, list(AN.CLASSES), list(P.CLASSES)
P.CLASS_NAMES["Unknown"] = "none of these (unknown or novel cell type)"
P.ONTOLOGY["Unknown"] = "none of these (unknown or novel cell type)"


def setup(K, unk):
    keep = [c for c in CLASSES if c != K] + (["Unknown"] if unk else [])
    P.CLASSES = keep                                  # label list in the prompt
    AN.CLASSES = keep + ([K] if args.keep_named else [])   # re-query accepts; --keep-named also keeps a named, not-offered type
    AN.RESOLVE_ASK = ("\n\nYour previous answer was: \"{raw}\". That is not one of the allowed answers. Choose exactly one of: "
                      + "; ".join(P.CLASS_NAMES[c] for c in keep) + ". Answer with the cell type name only.")
    P.FEW_SHOT[:] = [e for e in FS0 if standardize(e[1]) != K]


def reset():
    P.CLASSES, AN.CLASSES, AN.RESOLVE_ASK = PC0, AC0, RA0
    P.FEW_SHOT[:] = FS0


rows = []
for half, swap in (("main", False), ("swap", True)):
    tune_ids, test_ids = _split(cfg, swap)
    spec = PromptSpec(**json.loads((out / f"best_prompt_macro_f1_{half}.json").read_text()))
    client = _client(cfg, test_ids)
    data = _load(cfg, test_ids)
    for K in args.classes:
        for unk in (True, False):
            setup(K, unk)
            for d in test_ids:
                cl = data[d].copy()
                if "panel" in cl:                     # hide the held-out class's textbook genes from the panel
                    cl["panel"] = cl["panel"].map(lambda p: {g: v for g, v in p.items() if g not in PANEL_GENES[K]}
                                                  if isinstance(p, dict) else p)
                a = annotate(cl, client, spec, 1, resolve=True)
                a = a[(a["purity"] >= MP) & a["truth"].isin(CLASSES)]
                first = a["resolved_from"].fillna(a["pred"]) if "resolved_from" in a else a["pred"]
                k, o = a[a.truth == K], a[a.truth != K]
                fk = first[a.truth == K]
                rows.append({"half": half, "dataset": d, "held_out_class": K, "variant": "+unknown" if unk else "forced",
                             "n_K": len(k), "K_unknown": int((k.pred == "Unknown").sum()),
                             "K_wrong_class": int((~k.pred.isin(["Unknown", K])).sum()),
                             "K_named_anyway_first": int((fk == K).sum()), "K_named_anyway_final": int((k.pred == K).sum()),
                             "n_other": len(o), "other_correct": int((o.pred == o.truth).sum()),
                             "other_unknown": int((o.pred == "Unknown").sum()), "other_called_K": int((o.pred == K).sum())})
            reset()
            print(f"{half} {K} {'+unknown' if unk else 'forced'} done", flush=True)
    print("usage:", client.usage, flush=True)

T = pd.DataFrame(rows)
SUF = "_keepnamed" if args.keep_named else ""
T.to_csv(out / f"open_set{SUF}.csv", index=False)
g = T.groupby(["held_out_class", "variant"]).sum(numeric_only=True)
S = pd.DataFrame({"clusters of held-out class": g.n_K,
                  "called Unknown (safe)": (g.K_unknown / g.n_K).round(3),
                  "called a wrong class": (g.K_wrong_class / g.n_K).round(3),
                  "insisted on the true class": (g.K_named_anyway_final / g.n_K).round(3),
                  "first answer named it": (g.K_named_anyway_first / g.n_K).round(3),
                  "accuracy, other clusters": (g.other_correct / g.n_other).round(3),
                  "false Unknown, other clusters": (g.other_unknown / g.n_other).round(3),
                  "false novel flag, other clusters": (g.other_called_K / g.n_other).round(3)})
tot = T.groupby("variant").sum(numeric_only=True)
for v, r in tot.iterrows():
    S.loc[("ALL", v), :] = [r.n_K, round(r.K_unknown / r.n_K, 3), round(r.K_wrong_class / r.n_K, 3),
                            round(r.K_named_anyway_final / r.n_K, 3), round(r.K_named_anyway_first / r.n_K, 3),
                            round(r.other_correct / r.n_other, 3),
                            round(r.other_unknown / r.n_other, 3), round(r.other_called_K / r.n_other, 3)]
txt = ("== Open-set test: one class removed from the label list (12 held-out cohorts)"
       + (", novel-type rule ON (a named, not-offered type is kept and flagged)" if args.keep_named else "") + " ==\n" + S.to_string())
print("\n" + txt)
(out / f"open_set{SUF}_summary.txt").write_text(txt + "\n")
S.to_csv(out / f"open_set{SUF}_summary.csv")
print(f"\nok: {out}/open_set{SUF}.csv, open_set{SUF}_summary.csv")
