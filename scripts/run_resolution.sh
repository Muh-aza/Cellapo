#!/bin/bash
# Clustering robustness: the FINAL prompts (tuned at Leiden resolution 1.0, no re-tuning) applied to the same
# 12 cohorts re-clustered coarser (0.5) and finer (2.0). Markers: CPU (one cohort at a time, shared server).
# Test: Qwen3-32B (must be served), ask-again, then panel check. Log: resolution_log.txt
cd ~/llm-cell-annotation
B=config/full12_extpanel.yaml
for r in 0.5 2.0; do
  t=${r/./}; O=results_res$t; C=config/full12_res$t.yaml
  sed -e "s#out_dir: results_full12_extpanel#out_dir: $O#" -e "s#leiden_resolution: 1.0#leiden_resolution: $r#" $B > $C
  grep -q "leiden_resolution: $r" $C && grep -q "out_dir: $O" $C || { echo "=== config edit FAILED ($r)"; exit 1; }
  mkdir -p $O && cp results_full12_extpanel/best_prompt_macro_f1_main.json results_full12_extpanel/best_prompt_macro_f1_swap.json $O/
  echo "=== resolution $r: markers  $(date)"
  python -u -m llmanno.cli markers --config $C || { echo "=== markers FAILED ($r)"; exit 1; }
  echo "=== resolution $r: test  $(date)"
  python -u -m llmanno.cli test --resolve --config $C && python -u -m llmanno.cli test --swap --resolve --config $C || { echo "=== test FAILED ($r)"; exit 1; }
  echo "=== resolution $r: panel check  $(date)"
  PYTHONPATH=src python -u scripts/panel_check.py $C || echo "=== panel check FAILED ($r)"
done
echo "=== ALL DONE  $(date)"
