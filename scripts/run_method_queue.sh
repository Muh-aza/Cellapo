#!/bin/bash
# Queue: waits for scripts/run_extra.sh to finish, then
#   1. scripts/method_analyses.py  (component choices, prompt length, trial budget, tuning vs held-out)
#   2. scripts/run_labelfree.sh    (label-free optimization, about half a day)
# All on Qwen3-32B. Log: method_queue_log.txt (+ method_log.txt, labelfree_log.txt)
cd ~/llm-cell-annotation
say() { echo "=== $*  $(date)"; }
while pgrep -u $USER -f "scripts/run_extra.sh" > /dev/null; do sleep 120; done
say "1. method analyses"
python -u scripts/method_analyses.py config/full12_extpanel.yaml > method_log.txt 2>&1 && say "method analyses done" || say "method analyses FAILED"
say "2. label-free optimization"
bash scripts/run_labelfree.sh > labelfree_log.txt 2>&1; tail -12 labelfree_log.txt
say "ALL DONE"
