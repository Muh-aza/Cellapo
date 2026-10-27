#!/bin/bash
# New experiments motivated by CellTypeAI (Bioinformatics 2026) - test only, no new tuning, Qwen3-32B on GPU 0.
#   0. markers stage with 200 markers per cluster (CPU, same clusters) -> results_m200/markers
#   E1. frozen CellAPO prompt with N = 30, 50, 75, 100, 150, 200 markers -> results_m200/markers_extended.csv
#   E2. CellTypeAI prompt + brain RAG context, 200 and 100 genes        -> results_m200/celltypeai_scores.csv
#   E4. partial-credit score of existing runs (no LLM)                   -> printed
# Log: e12_log.txt
cd ~/llm-cell-annotation
say() { echo "=== $*  $(date)"; }
B=config/full12_extpanel.yaml; C=config/full12_m200.yaml
curl -s -H "Authorization: Bearer $(cat ~/.vllm_key)" http://localhost:18000/v1/models | grep -q '"Qwen/Qwen3-32B"' \
  || { say "Qwen/Qwen3-32B is not being served on localhost:18000"; exit 1; }
say "0a. build $C"
python - <<'END_OF_PY' || { say "config FAILED"; exit 1; }
import yaml
cfg = yaml.safe_load(open("config/full12_extpanel.yaml"))
m = cfg["markers"]
print("markers settings:", {k: v for k, v in m.items() if not isinstance(v, (dict, list))})
cands = [k for k, v in m.items() if isinstance(v, int) and not isinstance(v, bool)
         and any(t in k.lower() for t in ("n_markers", "top_n", "n_top_markers", "max_markers", "n_genes", "markers"))
         and "hvg" not in k.lower() and "cells" not in k.lower() and "size" not in k.lower() and "pcs" not in k.lower()]
if len(cands) != 1:
    raise SystemExit(f"could not identify the marker-count setting (candidates {cands}); send these settings to Claude")
k = cands[0]
print(f"marker-count setting: {k} = {m[k]} -> 200")
m[k] = 200
cfg["project"]["out_dir"] = "results_m200"
cfg["project"]["name"] = str(cfg["project"].get("name", "llm-cell-annotation")) + "-m200"
yaml.safe_dump(cfg, open("config/full12_m200.yaml", "w"), sort_keys=False)
print("config written")
END_OF_PY
say "0b. markers stage, 200 markers per cluster (CPU, 12 cohorts)"
python -u -m llmanno.cli markers --config $C || { say "markers FAILED"; exit 1; }
python - <<'END_OF_PY'
import json, glob, statistics as st
for f in sorted(glob.glob("results_m200/markers/D*.json")):
    j = json.load(open(f)); rows = j if isinstance(j, list) else j.get("clusters", j)
    try:
        n = [len(r["markers"]) for r in rows]; print(f.split("/")[-1], "clusters", len(n), "median markers", st.median(n))
    except Exception as e:
        print(f, "could not read marker counts:", e)
END_OF_PY
say "E1. markers 30-200 with the frozen CellAPO prompt"
python -u scripts/markers_extended.py $C results_full12_extpanel > e1_log.txt 2>&1 && say "E1 done" || say "E1 FAILED"
say "E2. CellTypeAI baseline"
python -u scripts/celltypeai_baseline.py $C > e2_log.txt 2>&1 && say "E2 done" || say "E2 FAILED"
say "E4. partial credit of existing runs"
python - <<'END_OF_PY'
import pandas as pd, glob
fs = [f for f in glob.glob("results_full12_extpanel/test_scores_*_check.csv") + glob.glob("results_full12_extpanel/test_scores_*_resolve.csv") if "loco" not in f]
t = pd.concat(pd.read_csv(f).assign(file=f.split("/")[-1]) for f in fs)
cols = [c for c in ("macro_f1", "accuracy", "partial_credit") if c in t.columns]
print(t.groupby(["file", "prompt"])[cols].mean().round(3).to_string())
END_OF_PY
say "comparison with CellAPO (final pipeline, same held-out cohorts)"
python - <<'END_OF_PY'
import pandas as pd, glob
from scipy.stats import wilcoxon
fin = pd.concat(pd.read_csv(f) for f in glob.glob("results_full12_extpanel/test_scores_*_check.csv") if "loco" not in f)
fin = fin[fin.prompt.astype(str).str.startswith("optimized")].groupby("dataset")["macro_f1"].mean().rename("CellAPO final")
try:
    c = pd.read_csv("results_m200/celltypeai_scores.csv")
    for n, x in c.groupby("num_genes"):
        m = x.set_index("dataset")["macro_f1"].to_frame(f"CellTypeAI {n} genes").join(fin, how="inner")
        d = m["CellAPO final"] - m.iloc[:, 0]
        print(f"CellAPO {m['CellAPO final'].mean():.3f} vs CellTypeAI ({n} genes) {m.iloc[:, 0].mean():.3f}: "
              f"CellAPO better in {(d > 0).sum()}/{len(d)}, worse in {(d < 0).sum()}, Wilcoxon P = {wilcoxon(d).pvalue:.3g}")
except Exception as e:
    print("comparison skipped:", e)
END_OF_PY
echo; tail -12 e1_log.txt; echo; tail -8 e2_log.txt
say "ALL DONE"
