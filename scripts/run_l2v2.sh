#!/bin/bash
# L2 subtypes v2 on D3/D6: markers -> optimize (tune D3) -> test D6 (+ ask-again) -> analyze -> swap (tune D6, test D3)
cd ~/llm-cell-annotation
C=config/full12_l2v2.yaml
run() { echo "=== $*  $(date)"; python -u -m llmanno.cli "$@" --config $C || { echo "=== FAILED: $*"; exit 1; }; }
run markers
run optimize; run test; run test --resolve; run analyze
run optimize --swap; run test --swap; run test --swap --resolve
echo "=== ALL DONE  $(date)"
