#!/bin/bash
# Supplementary metrics + LICT-style credibility check, then E4 talk-to-machine (needs the credibility table).
# Waits for run_e1e2.sh, run_e3e7.sh and run_ab.sh (one CPU-heavy job at a time). Log: supp_log.txt
cd ~/llm-cell-annotation
say() { echo "=== $*  $(date)"; }
export PYTHONPATH="$PWD/scripts:$PYTHONPATH"
say "waiting for run_e1e2.sh / run_e3e7.sh / run_ab.sh"
while pgrep -u $USER -f "[r]un_e1e2.sh|[r]un_e3e7.sh|[r]un_ab.sh" > /dev/null; do sleep 120; done
say "1. supplementary metrics"
python -u scripts/supp_metrics.py config/full12_extpanel.yaml && say "metrics done" || say "metrics FAILED"
curl -s -H "Authorization: Bearer $(cat ~/.vllm_key)" http://localhost:18000/v1/models | grep -q '"Qwen/Qwen3-32B"' \
  || { say "Qwen/Qwen3-32B is not being served on localhost:18000; credibility check and E4 not run"; exit 1; }
say "2. credibility check"
python -u scripts/credibility_check.py config/full12_extpanel.yaml && say "credibility done" || say "credibility FAILED"
if [ -f results_full12_extpanel/supp/credibility_clusters.csv ]; then
  say "3. E4 talk-to-machine"; python -u scripts/e4_talk_to_machine.py && say "E4 done" || say "E4 FAILED"
else say "E4 skipped: supp/credibility_clusters.csv not found"; fi
say "ALL DONE"
