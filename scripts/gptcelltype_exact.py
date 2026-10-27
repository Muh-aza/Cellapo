"""External baseline: the exact published GPTCelltype prompt (Hou & Ji, Nat Methods 2024; R package GPTCelltype).

Reproduces the package's default behaviour on our clusters:
  * top 10 markers per cluster (topgenenumber = 10), same marker lists every method gets
  * up to 30 clusters per request, one "cluster:genes" line each
  * prompt text as in the package; answers split by line, one cell type per cluster
  * no system prompt, no re-query, no tuning
Answers are mapped to the 8 classes by the same standardizer used for every other method.
Same LLM (local Qwen3-32B via vLLM); controlled-access data never leave UTHealth.

  PYTHONPATH=src python -u scripts/gptcelltype_exact.py [config]      default config/full12.yaml
Writes <out>/test_scores_gptcelltype_exact.csv and <out>/annotations/gptcelltype_exact/D*.json
"""
import re
import sys

import pandas as pd

from llmanno.cli import _cfg, _client, _load, _out
from llmanno.scoring import score
from llmanno.standardize import standardize

cfg = _cfg(sys.argv[1] if len(sys.argv) > 1 else "config/full12.yaml")
cfg["llm"]["max_tokens"] = max(int(cfg["llm"].get("max_tokens", 1024)), 2048)
TISSUE = "human prefrontal cortex"
TOP, CHUNK = 10, 30
ids = list(cfg["datasets"])
client = _client(cfg, ids)
data = _load(cfg, ids)
mp = cfg["optimize"]["min_cluster_purity"]
outdir = _out(cfg) / "annotations" / "gptcelltype_exact"
outdir.mkdir(parents=True, exist_ok=True)


def prompt(names, genes):
    body = "\n".join(f"{n}:{','.join(g[:TOP])}" for n, g in zip(names, genes))
    return (f"Identify cell types of {TISSUE} cells using the following markers separately for each\n row. "
            "Only provide the cell type name. Do not show numbers before the name.\n "
            "Some can be a mixture of multiple cell types.\n" + body)


def lines(text, names):
    """one answer per cluster, in order; strips numbering, bullets and echoed cluster names"""
    out = []
    for ln in str(text).splitlines():
        ln = re.sub(r"^\s*(?:[-*•]|\d+[.)]|\(?\d+\))\s*", "", ln).strip().strip("*").strip()
        if not ln:
            continue
        m = re.match(r"^(c[\w]+)\s*[:\-–]\s*(.*)$", ln)
        if m and m.group(1) in names:
            ln = m.group(2).strip()
        out.append(ln)
    return out


rows = []
for d, cl in data.items():
    recs = cl.to_dict("records")
    names = [r["cluster"] for r in recs]
    answers = []
    for i in range(0, len(recs), CHUNK):
        nm, gs = names[i:i + CHUNK], [r["markers"] for r in recs[i:i + CHUNK]]
        got = None
        for rep in range(3):   # the package re-asks until the number of lines matches
            ans = lines(client.complete("", prompt(nm, gs), rep), set(nm))
            if len(ans) == len(nm):
                got = ans; break
            got = got or ans
        got = (got + ["Unknown"] * len(nm))[: len(nm)]
        answers += got
    ann = pd.DataFrame(recs)
    ann["raw_answers"] = [[a] for a in answers]
    ann["pred"] = [standardize(a) for a in answers]
    ann["pred_repeats"] = [[p] for p in ann["pred"]]
    ann["repeat_agreement"] = 1.0
    ann.to_json(outdir / f"{d}.json", orient="records", indent=1)
    s = score(ann, mp)
    rows.append({"dataset": d, "name": cfg["datasets"][d]["name"], "prompt": "gptcelltype_exact", **s})
    print(f"{d}: macro-F1 {s.get('macro_f1', float('nan')):.3f}  accuracy {s.get('accuracy', float('nan')):.3f}  "
          f"unknown {s.get('unknown_rate', 0):.2f}  ({s.get('n_clusters', 0)} clusters)", flush=True)

t = pd.DataFrame(rows)
t.to_csv(_out(cfg) / "test_scores_gptcelltype_exact.csv", index=False)
print(f"\nGPTCelltype (exact prompt), mean over {len(t)} cohorts: macro-F1 {t.macro_f1.mean():.3f}  accuracy {t.accuracy.mean():.3f}")
print("LLM calls:", client.usage)
