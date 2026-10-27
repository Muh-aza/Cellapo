"""E4 - LICT strategy II ("talk-to-machine") versus CellAPO's own label-free checks.
Needs results_full12_extpanel/supp/credibility_clusters.csv and credibility_markers.json (scripts/credibility_check.py).
For held-out clusters whose CellAPO prompt answer (prompt + constrained re-query, before the panel check) fails the
LICT credibility check (< 4 of the LLM's 10 markers for that type expressed in >= 50% of nuclei), the model is asked
once more with LICT-style feedback: the markers that were not supported and 20 additional differentially expressed
genes (ranks 31-50). Compared with: no check, and CellAPO's panel check (final pipeline).
  python -u scripts/e4_talk_to_machine.py
Writes results_full12_extpanel/paperstyle/e4_talk_to_machine.csv; prints a summary.
"""
import json
from pathlib import Path

import pandas as pd

from llmanno.cli import _cfg, _client, _load, _split
from llmanno.llm import parse_answer
from llmanno.prompts import PromptSpec, render
from paperstyle_common import score
from paperstyle_common import to_class

R = Path("results_full12_extpanel"); SUP = R / "supp"
OUT = R / "paperstyle"; OUT.mkdir(parents=True, exist_ok=True)
if not (SUP / "credibility_clusters.csv").exists():
    raise SystemExit("credibility results missing: run scripts/run_supp.sh first")
CRED = pd.read_csv(SUP / "credibility_clusters.csv")
MK = json.loads((SUP / "credibility_markers.json").read_text())
cfg = _cfg("config/full12_extpanel.yaml"); mp = cfg["optimize"]["min_cluster_purity"]
NOTE = ("\n\nFeedback: your previous answer was {ans}. Its typical markers {genes} are NOT expressed in most nuclei of this "
        "cluster, so the answer is not supported by the data. Additional differentially expressed genes of the cluster: {extra}. "
        "Reconsider all the evidence and answer again.")
rows = []
for half, swap in (("main", False), ("swap", True)):
    _, test_ids = _split(cfg, swap)
    spec = PromptSpec(**json.loads((R / f"best_prompt_macro_f1_{half}.json").read_text()))
    client = _client(cfg, test_ids); data = _load(cfg, test_ids)
    for d in test_ids:
        base = pd.DataFrame(json.loads((R / "annotations" / f"{half}_resolve" / f"optimized_{d}.json").read_text()))
        chk = pd.DataFrame(json.loads((R / "annotations" / f"{half}_check" / f"optimized_{d}.json").read_text()))
        cr = CRED[CRED.dataset == d].set_index("cluster")
        df = data[d].set_index("cluster")
        new = base.copy(); todo, asks = [], []
        for i, r in base.iterrows():
            c = str(r["cluster"])
            if c in cr.index and cr.loc[c, "cred_pred_50"] == 0 and c in df.index:
                row = df.loc[c]
                st = {k: row[k] for k in ("pct", "logfc", "neg_markers", "panel") if k in row and row[k] is not None}
                sy, us = render(spec, row["markers"], **st)
                extra = ", ".join(list(row["markers"])[30:50]) or "none available"
                us += NOTE.format(ans=r["pred"], genes=", ".join(MK.get(r["pred"], [])[:10]), extra=extra)
                todo.append(i); asks.append((sy, us, 0))
        for i, t in zip(todo, client.complete_many(asks)):
            a = to_class(parse_answer(t))
            if a != "Unknown":
                new.at[i, "pred"] = a
        for name, a in (("CellAPO prompt (no check)", base), ("+ LICT talk-to-machine", new), ("+ CellAPO panel check (final)", chk)):
            rows.append({"dataset": d, "half": half, "method": name, "re_asked": len(todo) if "LICT" in name else None, **score(a, mp)})
        print(f"{d}: {len(todo)} clusters re-asked", flush=True)
T = pd.DataFrame(rows); T.to_csv(OUT / "e4_talk_to_machine.csv", index=False)
print("\n===== E4: LICT talk-to-machine vs CellAPO checks (12 held-out cohorts) =====")
print(T.groupby("method")[["macro_f1", "accuracy"]].mean().round(3).to_string())
print("ALL DONE")
