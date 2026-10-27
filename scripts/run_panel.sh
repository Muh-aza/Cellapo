#!/bin/bash
# Canonical marker panel (10th category). markers (with panel %) -> main: optimize, test, test+ask-again,
# analyze, ablate -> swap: optimize, test, test+ask-again. Log: panel_log.txt
cd ~/llm-cell-annotation
C=config/full12_panel.yaml
run() { echo "=== $*  $(date)"; python -u -m llmanno.cli "$@" --config $C || { echo "=== FAILED: $*"; exit 1; }; }
run markers
run optimize; run test; run test --resolve; run analyze; run ablate
run optimize --swap; run test --swap; run test --swap --resolve
echo "=== ALL DONE  $(date)"
