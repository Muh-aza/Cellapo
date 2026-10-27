#!/bin/bash
# Queue of the next analyses on Qwen3-32B. Starts by itself when the running jobs are done:
#   1. L3 glial states: markers (CPU) as soon as the resolution-2.0 markers step has finished
#      (one CPU-heavy marker step at a time on the shared server)
#   2. after the robustness and resolution jobs have finished (GPU free):
#      GPTCelltype exact published prompt on all 12 cohorts, then L3 optimize/test (tune D3 -> test D6, and swap)
# Log: run_next_log.txt        Start:  nohup bash scripts/run_next.sh > run_next_log.txt 2>&1 &
cd ~/llm-cell-annotation
export PYTHONPATH=src
C=config/full12_l3.yaml
say() { echo "=== $*  $(date '+%F %H:%M')"; }

say "waiting for the resolution-2.0 markers step (CPU)"
while pgrep -u "$USER" -f "llmanno.cli markers" > /dev/null; do sleep 300; done
say "L3 markers"
python -u -m llmanno.cli markers --config $C || { say "L3 markers FAILED"; exit 1; }

say "waiting for robustness + resolution jobs (GPU)"
while pgrep -u "$USER" -f "run_final_robust.sh|run_resolution.sh" > /dev/null; do sleep 300; done

say "GPTCelltype exact prompt, 12 cohorts"
python -u scripts/gptcelltype_exact.py config/full12.yaml || say "GPTCelltype FAILED (continuing)"

say "L3 optimize: tune D3 / tune D6 (in parallel)"
( python -u -m llmanno.cli optimize --config $C > l3_main_log.txt 2>&1 && python -u -m llmanno.cli test --resolve --config $C >> l3_main_log.txt 2>&1 && say "L3 main done" || say "L3 main FAILED" ) &
( python -u -m llmanno.cli optimize --swap --config $C > l3_swap_log.txt 2>&1 && python -u -m llmanno.cli test --swap --resolve --config $C >> l3_swap_log.txt 2>&1 && say "L3 swap done" || say "L3 swap FAILED" ) &
wait
say "ALL DONE"
