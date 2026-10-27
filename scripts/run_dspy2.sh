#!/bin/bash
# DSPy part 2: GEPA on the swap half (tune D7-D12, test D1-D6), then MIPROv2 on both halves.
# Installs optuna (needed by MIPROv2) into ~/dspy_env only. Log: dspy2_log.txt
cd ~/llm-cell-annotation
export PYTHONPATH=$PWD/src DSPY_CACHEDIR=$HOME/.dspy_cache
~/.local/bin/uv pip install --python ~/dspy_env/bin/python -q optuna || echo "=== optuna install FAILED"
for a in "gepa --swap" "mipro" "mipro --swap"; do
  echo "=== $a  $(date)"
  ~/dspy_env/bin/python -u scripts/dspy_compare.py --method $a --config config/full12.yaml || echo "=== $a FAILED"
done
echo "=== ALL DONE  $(date)"
