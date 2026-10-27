"""E7 - CellAPO as a plug-in: does adding CellAPO's optimised evidence improve OTHER tools' prompts?
Two published prompt templates are run as-is and with CellAPO's evidence block (30 ranked markers with % of nuclei
expressing and log2 FC, the 5 depleted genes, and the 17-gene canonical panel) in place of the plain gene list:
  * GPTCelltype template (Hou & Ji, Nat Methods 2024): plain top-10 marker names;
  * CellTypeAI template (Daw et al., Bioinformatics 2026), verbatim, with its brain marker context.
Same clusters, same local Qwen3-32B; all 12 cohorts scored.
  python -u scripts/e7_plugin.py [config]       default config/full12_extpanel.yaml
Writes results_full12_extpanel/paperstyle/e7_plugin.csv; prints a summary.
"""
import importlib.util
import sys
from pathlib import Path

import pandas as pd

from llmanno.cli import _cfg, _client, _load
from paperstyle_common import score
from paperstyle_common import ann_frame, evidence_block, json_value, to_class

spec_ = importlib.util.spec_from_file_location("cta", str(Path(__file__).with_name("celltypeai_baseline.py")))
cta_src = Path(__file__).with_name("celltypeai_baseline.py").read_text().split("cfg = _cfg(")[0]
CTA = {}; exec(compile(cta_src, "celltypeai_baseline.py", "exec"), CTA)      # TEMPLATE, CTX, gene_block (definitions only)

cfg = _cfg(sys.argv[1] if len(sys.argv) > 1 else "config/full12_extpanel.yaml")
mp = cfg["optimize"]["min_cluster_purity"]
OUT = Path("results_full12_extpanel/paperstyle"); OUT.mkdir(parents=True, exist_ok=True)
GPTC = ("Identify cell types of human prefrontal cortex cells using the following markers. Identify one cell type. "
        "Only provide the cell type name. Do not show numbers before the name. Some can be a mixture of multiple cell types.\n{genes}")


def prompts(df, variant):
    out = []
    for i in range(len(df)):
        r = df.iloc[i]
        if variant == "GPTCelltype":
            out.append(("", GPTC.format(genes=", ".join(list(r["markers"])[:10])), 0))
        elif variant == "GPTCelltype + CellAPO evidence":
            out.append(("", GPTC.format(genes=evidence_block(r, 30)), 0))
        elif variant == "CellTypeAI":
            out.append(("", CTA["TEMPLATE"].format(g=i, species="Human", tissue="Brain", ctx=CTA["CTX"],
                                                   genes=CTA["gene_block"](i, r["markers"], 50)), 0))
        else:
            out.append(("", CTA["TEMPLATE"].format(g=i, species="Human", tissue="Brain", ctx=CTA["CTX"],
                                                   genes=f"\n=== Group {i} ===\n" + evidence_block(r, 30)), 0))
    return out


ids = list(cfg["datasets"]); client = _client(cfg, ids); data = _load(cfg, ids)
rows = []
for d in ids:
    df = data[d].reset_index(drop=True)
    for v in ("GPTCelltype", "GPTCelltype + CellAPO evidence", "CellTypeAI", "CellTypeAI + CellAPO evidence"):
        ans = client.complete_many(prompts(df, v))
        raw = [json_value(t, i) if v.startswith("CellTypeAI") else str(t).strip().splitlines()[0] if str(t).strip() else ""
               for i, t in enumerate(ans)]
        ann = ann_frame(df); ann["pred"] = [to_class(x) for x in raw]
        rows.append({"dataset": d, "prompt": v, "unmapped": int((ann.pred == "Unknown").sum()), **score(ann, mp)})
    print(f"{d} done", flush=True)
T = pd.DataFrame(rows); T.to_csv(OUT / "e7_plugin.csv", index=False)
print("\n===== E7: published prompts with and without CellAPO's evidence block (12 cohorts, Qwen3-32B) =====")
print(T.groupby("prompt")[["macro_f1", "accuracy", "unmapped"]].mean().round(3).to_string())
from scipy.stats import wilcoxon
w = T.pivot_table(index="dataset", columns="prompt", values="macro_f1")
for a in ("GPTCelltype", "CellTypeAI"):
    b = a + " + CellAPO evidence"
    if a in w and b in w:
        dd = (w[b] - w[a]).dropna()
        print(f"{a}: + CellAPO evidence {dd.mean():+.3f} macro-F1, better in {(dd > 0).sum()}/{len(dd)}, "
              f"P = {wilcoxon(dd).pvalue if (dd != 0).any() else float('nan'):.3g}")
print("usage:", client.usage); print("ALL DONE")
