"""E5 - CytoAnalyst-style baseline (Nguyen et al., Bioinformatics Advances 2026), re-implemented from the paper's
description (their prompt text is not published, so this is labelled "CytoAnalyst-style"):
  * tissue context + the cluster's marker genes (top 20 names, no statistics);
  * the LLM returns 5 candidate lineages that follow the Cell Ontology, each written as
      "cell type -> parent -> ... -> Cells: [markers]" with at least 4 parent levels;
  * lineages whose supporting markers are not in the input list are discarded (their marker filter);
  * the label is the most frequent class among the remaining lineages (first lineage wins ties).
Same 336 clusters, same local Qwen3-32B. All 12 cohorts scored (no tuning).
  python -u scripts/e5_cytoanalyst_style.py [config]       default config/full12_extpanel.yaml
Writes results_full12_extpanel/paperstyle/e5_cytoanalyst.csv; prints a summary.
"""
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

from llmanno.cli import _cfg, _client, _load
from paperstyle_common import score
from paperstyle_common import ann_frame, to_class

cfg = _cfg(sys.argv[1] if len(sys.argv) > 1 else "config/full12_extpanel.yaml")
mp = cfg["optimize"]["min_cluster_purity"]
OUT = Path("results_full12_extpanel/paperstyle"); OUT.mkdir(parents=True, exist_ok=True)
SYS = "You are an expert in single-cell biology and the Cell Ontology."
USER = ("Tissue: human brain, prefrontal cortex (single-nucleus RNA-seq).\nMarker genes of one cell cluster: {genes}\n\n"
        "Predict the 5 most likely cell type lineages for this cluster, using Cell Ontology / CELLxGENE cell type names. "
        "Write each lineage on its own line, from the most specific cell type to the root, with at least 4 parent levels, "
        "followed by the supporting marker genes taken from the list above, exactly in this format:\n"
        "Cell type -> Parent 1 -> Parent 2 -> Parent 3 -> Cells: [GENE1, GENE2]\n"
        "List the most likely lineage first. Output only the 5 lines.")


def pick(text, genes):
    gs = {g.upper() for g in genes}
    cands = []
    for line in str(text).splitlines():
        if "->" not in line and "→" not in line:
            continue
        parts = [p.strip(" -*0123456789.)") for p in re.split(r"->|→", line)]
        mk = re.search(r"\[(.*?)\]", line)
        support = {x.strip().upper() for x in mk.group(1).split(",")} if mk else set()
        if support & gs:                                      # CytoAnalyst marker filter
            cands.append(to_class(parts[0]))
    cands = [c for c in cands if c != "Unknown"] or cands
    if not cands:
        return "Unknown", 0
    top = Counter(cands).most_common()
    best = [k for k, v in top if v == top[0][1]]
    return next(c for c in cands if c in best), len(cands)


ids = list(cfg["datasets"]); client = _client(cfg, ids); data = _load(cfg, ids)
rows = []
for d in ids:
    df = data[d].reset_index(drop=True)
    asks = [(SYS, USER.format(genes=", ".join(list(df.at[i, "markers"])[:20])), 0) for i in range(len(df))]
    res = [pick(t, list(df.at[i, "markers"])[:20]) for i, t in enumerate(client.complete_many(asks))]
    ann = ann_frame(df); ann["pred"] = [r[0] for r in res]; ann["supported_lineages"] = [r[1] for r in res]
    s = score(ann, mp)
    rows.append({"dataset": d, "method": "CytoAnalyst-style (Qwen3-32B)", "no_supported_lineage": int((ann.supported_lineages == 0).sum()), **s})
    print(f"{d}: macro-F1 {s.get('macro_f1', float('nan')):.3f}", flush=True)
T = pd.DataFrame(rows); T.to_csv(OUT / "e5_cytoanalyst.csv", index=False)
print("\n===== E5: CytoAnalyst-style hierarchical ontology prompt, same clusters, Qwen3-32B =====")
print(T[["macro_f1", "accuracy", "no_supported_lineage"]].mean().round(3).to_string())
print("usage:", client.usage); print("ALL DONE")
