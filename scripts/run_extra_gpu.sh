#!/bin/bash
# Extra analyses that call the local LLM (Qwen3-32B on GPU 0 via localhost:18000). Run on the CPU server.
#   A2 open-set test (brain), A7 lung -> brain transfer, A1 cost of CellAPO / mLLMCelltype / CASSIA (lung, public).
# Log: extra_gpu_log.txt
cd ~/llm-cell-annotation
say() { echo "=== $*  $(date)"; }
curl -s -m 10 -H "Authorization: Bearer $(cat ~/.vllm_key)" http://localhost:18000/v1/models | grep -q '"Qwen/Qwen3-32B"' \
  || { say "Qwen/Qwen3-32B is not served on localhost:18000"; exit 1; }
say "A2 open-set (unseen cell type), brain"
python -u scripts/open_set.py > open_set_log.txt 2>&1 && say "A2 done" || say "A2 FAILED"
tail -16 open_set_log.txt
say "A7 lung -> brain transfer"
python -u scripts/lung_to_brain.py > lung_to_brain_log.txt 2>&1 && say "A7 done" || say "A7 FAILED"
tail -10 lung_to_brain_log.txt
say "A1 cost, lung (11 public studies)"
~/tools_env/bin/python -u scripts/cost_compare.py > cost_compare_log.txt 2>&1 && say "A1 done" || say "A1 FAILED"
tail -12 cost_compare_log.txt
say "ALL DONE"
