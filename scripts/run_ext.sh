#!/bin/bash
# Extended search space (slide 4): markers N = 5/10/20/30/50, few-shot 0/1/3/5. Same 12 cohorts, same split.
# markers (top 50) -> optimize (100 TPE trials) -> test -> analyze -> ablate. Log: ext_log.txt
cd ~/llm-cell-annotation
C=config/full12_ext.yaml
for st in markers optimize test analyze ablate; do
  echo "=== $st  $(date)"
  python -u -m llmanno.cli $st --config $C || { echo "=== FAILED at $st"; exit 1; }
done
echo "=== ALL DONE  $(date)"
