"""E3 - LICT strategy I (multi-model integration) with our five local LLMs. No new LLM calls.

Saved held-out answers of the frozen CellAPO prompt (prompt + constrained re-query, before the panel check) from
Qwen3-8B, Qwen3-14B, Qwen3-32B, Llama-3.3-70B and GPT-OSS-120B are combined per cluster:
  * majority vote of all 5 (tie -> the model ranked best on its own),
  * majority vote of the 3 strongest models,
  * LICT "best-of" upper bound: correct if ANY model is correct (uses the reference labels; not a usable method).
Each model alone is reported on the same clusters.
  python -u scripts/e3_llm_integration.py
Writes results_full12_extpanel/paperstyle/e3_integration.csv; prints a summary.
"""
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from llmanno.cli import _cfg, _split
from paperstyle_common import score

cfg = _cfg("config/full12_extpanel.yaml")
mp = cfg["optimize"]["min_cluster_purity"]
OUT = Path("results_full12_extpanel/paperstyle"); OUT.mkdir(parents=True, exist_ok=True)
SRC = {"Qwen3-32B": "results_full12_extpanel", "GPT-OSS-120B": "results_transfer_gptoss120b",
       "Llama-3.3-70B": "results_transfer_llama70b", "Qwen3-14B": "results_transfer_qwen14b", "Qwen3-8B": "results_transfer_qwen8b"}
rows = []
for half, swap in (("main", False), ("swap", True)):
    _, test_ids = _split(cfg, swap)
    for d in test_ids:
        A = {}
        for m, root in SRC.items():
            f = Path(root) / "annotations" / f"{half}_resolve" / f"optimized_{d}.json"
            if f.exists():
                A[m] = pd.DataFrame(json.loads(f.read_text())).set_index("cluster")
        if "Qwen3-32B" not in A:
            print(f"{d}: Qwen3-32B annotations missing, skipped"); continue
        base = A["Qwen3-32B"][["n_cells", "truth", "purity"]].copy()
        P = pd.DataFrame({m: a["pred"] for m, a in A.items()}).reindex(base.index)
        for m in P:
            rows.append({"dataset": d, "half": half, "method": m, **score(base.assign(pred=P[m]).reset_index(), mp)})
        order = [m for m in SRC if m in P]
        def vote(cols):
            out = []
            for _, r in P[cols].iterrows():
                c = Counter([x for x in r if isinstance(x, str)])
                top = c.most_common()
                best = [k for k, v in top if v == top[0][1]] if top else []
                out.append(next((r[m] for m in cols if r[m] in best), top[0][0] if top else "Unknown"))
            return out
        rows.append({"dataset": d, "half": half, "method": f"Vote of {len(order)} LLMs", **score(base.assign(pred=vote(order)).reset_index(), mp)})
        top3 = [m for m in ("Qwen3-32B", "GPT-OSS-120B", "Llama-3.3-70B") if m in P]
        rows.append({"dataset": d, "half": half, "method": "Vote of 3 strongest", **score(base.assign(pred=vote(top3)).reset_index(), mp)})
        anyok = [r["truth"] if (P.loc[i] == r["truth"]).any() else P.loc[i, "Qwen3-32B"] for i, r in base.iterrows()]
        rows.append({"dataset": d, "half": half, "method": "Best-of (oracle, uses labels)", **score(base.assign(pred=anyok).reset_index(), mp)})
T = pd.DataFrame(rows); T.to_csv(OUT / "e3_integration.csv", index=False)
print("\n===== E3: LICT-style multi-LLM integration (12 held-out cohorts, CellAPO prompt, before panel check) =====")
print(T.groupby("method")[["macro_f1", "accuracy"]].mean().round(3).sort_values("macro_f1").to_string())
print("ALL DONE")
