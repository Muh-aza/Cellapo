#!/bin/bash
# Published LLM annotation tools (mLLMCelltype, CASSIA) run as published, local Qwen3-32B only, same clusters.
# Own environment ~/tools_env (the shared singleCell env is not changed). Lung first (public data), then brain.
#   results: results_hlca/tool_compare_scores.csv, results_full12_extpanel/tool_compare_scores.csv
# Log: tool_compare_log.txt (+ tool_compare_lung_log.txt, tool_compare_brain_log.txt)
cd ~/llm-cell-annotation
say() { echo "=== $*  $(date)"; }
PY=~/tools_env/bin/python
if [ ! -x $PY ]; then
  say "creating ~/tools_env"
  ~/.local/bin/uv venv ~/tools_env --system-site-packages --python "$(command -v python)" || { say "venv FAILED"; exit 1; }
  ~/.local/bin/uv pip install --python $PY -q mllmcelltype==2.0.8 CASSIA==1.4.0 || { say "install FAILED"; exit 1; }
fi
$PY -c "import mllmcelltype, CASSIA, scanpy; print('tools ok')" || { say "import FAILED"; exit 1; }
curl -s -m 10 -H "Authorization: Bearer $(cat ~/.vllm_key)" http://localhost:18000/v1/models | grep -q '"Qwen/Qwen3-32B"' \
  || { say "Qwen/Qwen3-32B is not served on localhost:18000"; exit 1; }
say "lung (11 HLCA studies)"
$PY -u scripts/tool_compare.py --config config/hlca.yaml > tool_compare_lung_log.txt 2>&1 && say "lung done" || say "lung FAILED"
grep -E "macro-F1|final pipeline vs|Mean over|unmapped" tool_compare_lung_log.txt | tail -8
say "brain (12 cohorts)"
$PY -u scripts/tool_compare.py --config config/full12_extpanel.yaml > tool_compare_brain_log.txt 2>&1 && say "brain done" || say "brain FAILED"
grep -E "final pipeline vs|unmapped" tool_compare_brain_log.txt | tail -4
say "ALL DONE"
