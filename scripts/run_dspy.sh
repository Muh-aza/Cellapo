#!/bin/bash
# DSPy comparison: zero-shot, GEPA, MIPROv2 - same LLM, same tuning/test cohorts, same budget as Bayesian.
# Uses ~/dspy_env (your own environment), not singleCell. Log: dspy_log.txt
cd ~/llm-cell-annotation
export PYTHONPATH=$PWD/src DSPY_CACHEDIR=$HOME/.dspy_cache
for m in zeroshot gepa mipro; do
  echo "=== $m  $(date)"
  ~/dspy_env/bin/python -u scripts/dspy_compare.py --method $m --config config/full12.yaml || echo "=== $m FAILED"
done
echo "=== ALL DONE  $(date)"
