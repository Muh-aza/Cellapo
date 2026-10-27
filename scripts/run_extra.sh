#!/bin/bash
# Two extra analyses with the final method on Qwen3-32B (no new tuning):
#   1. LLM + CellTypist review   -> results_full12_extpanel/llm_celltypist_review.csv
#   2. Robustness to noisy markers -> results_full12_extpanel/marker_noise.csv
# Log: extra_log.txt (+ review_log.txt, noise_log.txt)
cd ~/llm-cell-annotation
say() { echo "=== $*  $(date)"; }
curl -s -H "Authorization: Bearer $(cat ~/.vllm_key)" http://localhost:18000/v1/models | grep -q '"Qwen/Qwen3-32B"' \
  || { say "Qwen/Qwen3-32B is not being served on localhost:18000"; exit 1; }
say "1. LLM + CellTypist review"
python -u scripts/llm_review_celltypist.py config/full12_extpanel.yaml > review_log.txt 2>&1 && say "review done" || say "review FAILED"
say "2. marker noise"
python -u scripts/marker_noise.py config/full12_extpanel.yaml > noise_log.txt 2>&1 && say "noise done" || say "noise FAILED"
echo; tail -25 review_log.txt; echo; tail -20 noise_log.txt
say "ALL DONE"
