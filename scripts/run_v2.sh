#!/bin/bash
# CellAPO v2: tune on D1-D6 / test D7-D12, then tune on D7-D12 / test D1-D6; then pooled comparison. Log: v2_log.txt
cd ~/llm-cell-annotation
say() { echo "=== $*  $(date)"; }
export PYTHONPATH="$PWD/scripts:$PYTHONPATH"
[ -f results_m200/markers/D1.json ] || { say "results_m200 markers missing (run_e1e2.sh step 0b first)"; exit 1; }
curl -s -H "Authorization: Bearer $(cat ~/.vllm_key)" http://localhost:18000/v1/models | grep -q '"Qwen/Qwen3-32B"' \
  || { say "Qwen/Qwen3-32B is not being served on localhost:18000; v2 not run"; exit 1; }
for h in main swap; do
  say "v2 $h: optimise (tuning cohorts only) + test once"
  python -u scripts/apo_v2.py $h > v2_${h}_log.txt 2>&1 && say "v2 $h done" || { say "v2 $h FAILED"; tail -30 v2_${h}_log.txt; }
  grep -E "^\[|^v2 best|^=====" -A12 v2_${h}_log.txt | tail -20
done
say "pooled comparison"; python -u scripts/v2_compare.py
say "ALL DONE"
