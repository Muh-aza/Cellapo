#!/bin/bash
# Qwen3-8B re-optimization: does a small LLM catch up when it gets its OWN optimized prompt?
# (The prompt transferred from Qwen3-32B gave 8B no gain: 0.53 -> 0.52.)
# Same final method as Qwen3-32B: extended + panel search space, 100 TPE trials, constrained re-query,
# marker-consistency check; main split (tune D1-D6 -> test D7-D12) and swap. Same clusters/markers.
# Needs Qwen/Qwen3-8B served on localhost:18000 (GPU 0).
#   results : results_full12_extpanel_qwen8b/test_scores_{main,swap}_{resolve,check}.csv
# Log: qwen8b_log.txt (+ qwen8b_main_log.txt, qwen8b_swap_log.txt)
cd ~/llm-cell-annotation
say() { echo "=== $*  $(date)"; }
M=Qwen/Qwen3-8B; B=config/full12_extpanel.yaml; C=config/full12_extpanel_qwen8b.yaml; O=results_full12_extpanel_qwen8b
[ -f $B ] || { say "missing $B"; exit 1; }
curl -s -H "Authorization: Bearer $(cat ~/.vllm_key)" http://localhost:18000/v1/models | grep -q "\"$M\"" \
  || { say "$M is not being served on localhost:18000 - start it on the GPU server first"; exit 1; }
sed -e "s#out_dir: results_full12_extpanel#out_dir: $O#" -e "s#model: Qwen/Qwen3-32B#model: $M#" \
    -e "s#max_tokens: 1024#max_tokens: 4096#" $B > $C
grep -q "out_dir: $O" $C && grep -q "model: $M" $C || { say "config edit FAILED"; exit 1; }
mkdir -p $O && cp -rn results_full12_extpanel/markers $O/ 2>/dev/null
say "optimize + test: main and swap in parallel ($M)"
( python -u -m llmanno.cli optimize --config $C > qwen8b_main_log.txt 2>&1 \
  && python -u -m llmanno.cli test --resolve --config $C >> qwen8b_main_log.txt 2>&1 && say "main done" || say "main FAILED" ) &
( python -u -m llmanno.cli optimize --swap --config $C > qwen8b_swap_log.txt 2>&1 \
  && python -u -m llmanno.cli test --swap --resolve --config $C >> qwen8b_swap_log.txt 2>&1 && say "swap done" || say "swap FAILED" ) &
wait
say "marker-consistency check"
python -u scripts/panel_check.py $C >> qwen8b_main_log.txt 2>&1 && say "check done" || say "check FAILED"
python - <<'END_OF_PY'
import pandas as pd, os
O = "results_full12_extpanel_qwen8b"
t = [pd.read_csv(f"{O}/test_scores_{h}_{k}.csv") for h in ("main", "swap") for k in ("resolve", "check")
     if os.path.exists(f"{O}/test_scores_{h}_{k}.csv")]
if t:
    t = pd.concat(t)
    print("\nQwen3-8B, own optimized prompt, 12 held-out cohorts (main + swap):")
    print(t.groupby("prompt", sort=False)[["macro_f1", "accuracy"]].mean().round(3).to_string())
    print("\nFor comparison: Qwen3-8B with the prompt transferred from Qwen3-32B 0.52; Qwen3-32B final pipeline 0.92")
END_OF_PY
say "ALL DONE"
