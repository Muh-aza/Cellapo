#!/bin/bash
# LOCO with the ask-again step: re-test each left-out cohort with the already tuned LOCO prompts.
# Only answers that are not one of the 8 classes get a new LLM call. Log: loco_resolve_log.txt
cd ~/llm-cell-annotation
for d in D1 D2 D3 D4 D5 D6 D7 D8 D9 D10 D11 D12; do
  echo "=== $d  $(date)"
  python -u -m llmanno.cli test --config config/full12_loco.yaml --loco $d --resolve || echo "=== $d FAILED"
done
echo "=== ALL DONE  $(date)"
