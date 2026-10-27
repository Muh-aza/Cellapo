#!/bin/bash
# Second tissue: human lung (HLCA core, 11 studies, 14 classes). Same final method as the brain.
#   1. split HLCA into per-study files (CPU, lazy read)      -> <path-to-your-data>
#   2. clusters + markers for the 11 studies (CPU, one at a time)
#   3. waits until Qwen/Qwen3-32B is served on localhost:18000 (switch the GPU back after Qwen3-8B)
#   4. optimize + test (main and swap in parallel), marker-consistency check, summary
#   results : results_hlca/test_scores_{main,swap}_{resolve,check}.csv
# Log: hlca_log.txt (+ hlca_split_log.txt, hlca_markers_log.txt, hlca_main_log.txt, hlca_swap_log.txt)
cd ~/llm-cell-annotation
say() { echo "=== $*  $(date)"; }
C=config/hlca.yaml; O=results_hlca; M=Qwen/Qwen3-32B
[ -f $C ] || { say "missing $C"; exit 1; }
say "1. split HLCA by study"
python -u scripts/hlca_split.py $C > hlca_split_log.txt 2>&1 || { say "split FAILED (see hlca_split_log.txt)"; exit 1; }
say "2. markers (11 studies)"
python -u -m llmanno.cli markers --config $C > hlca_markers_log.txt 2>&1 || { say "markers FAILED (see hlca_markers_log.txt)"; exit 1; }
grep -E "clusters, median purity" hlca_markers_log.txt
say "3. waiting for $M on localhost:18000"
until curl -s -m 10 -H "Authorization: Bearer $(cat ~/.vllm_key)" http://localhost:18000/v1/models | grep -q "\"$M\""; do sleep 300; done
say "4. optimize + test: main and swap in parallel ($M)"
( python -u -m llmanno.cli optimize --config $C > hlca_main_log.txt 2>&1 \
  && python -u -m llmanno.cli test --resolve --config $C >> hlca_main_log.txt 2>&1 && say "main done" || say "main FAILED" ) &
( python -u -m llmanno.cli optimize --swap --config $C > hlca_swap_log.txt 2>&1 \
  && python -u -m llmanno.cli test --swap --resolve --config $C >> hlca_swap_log.txt 2>&1 && say "swap done" || say "swap FAILED" ) &
wait
say "marker-consistency check"
python -u scripts/panel_check.py $C >> hlca_main_log.txt 2>&1 && say "check done" || say "check FAILED"
python - <<'END_OF_PY'
import pandas as pd, os
from scipy.stats import wilcoxon
O = "results_hlca"
for k in ("resolve", "check"):
    t = [pd.read_csv(f"{O}/test_scores_{h}_{k}.csv") for h in ("main", "swap") if os.path.exists(f"{O}/test_scores_{h}_{k}.csv")]
    if not t:
        continue
    t = pd.concat(t)
    print(f"\nLung (HLCA), 11 held-out studies, {k}:")
    print(t.groupby("prompt", sort=False)[["macro_f1", "accuracy"]].mean().round(3).to_string())
    w = t.pivot_table(index="dataset", columns="prompt", values="macro_f1")
    for a, b in (("optimized", "default"), ("optimized", "baseline")):
        if a in w and b in w:
            d = (w[a] - w[b]).dropna()
            if (d != 0).any():
                print(f"{a} vs {b}: better {(d > 0).sum()}/{len(d)}, mean {d.mean():+.3f}, P = {wilcoxon(d).pvalue:.4f}")
print("\nFor comparison, brain (12 held-out cohorts): default 0.507 -> final pipeline 0.921")
END_OF_PY
say "ALL DONE"
