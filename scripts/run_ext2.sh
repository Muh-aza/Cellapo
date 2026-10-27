#!/bin/bash
# Extended search space, part 2: ask-again on main, then swap half (tune D7-D12, test D1-D6) + ask-again.
cd ~/llm-cell-annotation
C=config/full12_ext.yaml
run() { echo "=== $*  $(date)"; python -u -m llmanno.cli "$@" --config $C || { echo "=== FAILED: $*"; exit 1; }; }
run test --resolve
run optimize --swap; run test --swap; run test --swap --resolve; run analyze --swap
echo "=== ALL DONE  $(date)"
