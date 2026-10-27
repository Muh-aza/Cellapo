#!/bin/bash
# "Ask again" step on the held-out cohorts: main (test D7-D12) and swap (test D1-D6).
# Only answers that are not one of the 8 classes get one extra LLM call; everything else is cached.
cd ~/llm-cell-annotation
C=config/full12.yaml
python -u -m llmanno.cli test --config $C --resolve && python -u -m llmanno.cli test --config $C --swap --resolve
echo "=== RESOLVE DONE  $(date)"
