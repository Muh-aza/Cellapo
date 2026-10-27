#!/bin/bash
# Waits for scripts/run_hlca.sh to finish, then runs the brain -> lung transfer test (Qwen3-32B, test only).
# Log: lung_transfer_log.txt
cd ~/llm-cell-annotation
say() { echo "=== $*  $(date)"; }
say "waiting for run_hlca.sh"
while pgrep -u $USER -f "[r]un_hlca.sh" > /dev/null; do sleep 120; done
grep -q "ALL DONE" hlca_log.txt || { say "run_hlca.sh did not finish (no ALL DONE in hlca_log.txt); transfer not run"; exit 1; }
say "brain -> lung transfer"
python -u scripts/lung_transfer.py config/hlca.yaml && say "ALL DONE" || say "transfer FAILED"
