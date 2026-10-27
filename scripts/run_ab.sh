#!/bin/bash
# A1-A6 (no LLM) and B1-B3 (Qwen3-32B, test only). Waits for run_e1e2.sh and run_e3e7.sh. Log: ab_log.txt
cd ~/llm-cell-annotation
say() { echo "=== $*  $(date)"; }
export PYTHONPATH="$PWD/scripts:$PYTHONPATH"
say "waiting for run_e1e2.sh / run_e3e7.sh"
while pgrep -u $USER -f "[r]un_e1e2.sh|[r]un_e3e7.sh" > /dev/null; do sleep 120; done
say "A1-A6 prompt analyses (no LLM)"; python -u scripts/prompt_analyses.py > a_log.txt 2>&1 && say "A done" || say "A FAILED"
curl -s -H "Authorization: Bearer $(cat ~/.vllm_key)" http://localhost:18000/v1/models | grep -q '"Qwen/Qwen3-32B"' \
  || { say "Qwen/Qwen3-32B is not being served on localhost:18000; B not run"; exit 1; }
say "B1-B3"; python -u scripts/b_experiments.py > b_log.txt 2>&1 && say "B done" || say "B FAILED"
echo; tail -70 a_log.txt; echo; tail -20 b_log.txt
say "ALL DONE"
