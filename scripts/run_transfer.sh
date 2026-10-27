#!/bin/bash
# Transfer test: is the prompt optimized with Qwen3-32B also good for another LLM? No new optimization.
# usage: bash scripts/run_transfer.sh <model name as served by vLLM> <short tag> [source results dir]
#   e.g. bash scripts/run_transfer.sh Qwen/Qwen3-8B qwen8b
# Uses the SAME marker files and the SAME best prompts (main + swap) as the source run, and tests
# baseline / default / optimized with ask-again on all 12 held-out cohorts. Output: results_transfer_<tag>/
M=$1; T=$2; SRC=${3:-results_full12}
[ -n "$M" ] && [ -n "$T" ] || { echo "usage: bash scripts/run_transfer.sh <model> <tag>"; exit 1; }
cd ~/llm-cell-annotation
O=results_transfer_$T; C=config/transfer_$T.yaml
mkdir -p $O
cp -rn $SRC/markers $O/ && cp $SRC/best_prompt_macro_f1_main.json $SRC/best_prompt_macro_f1_swap.json $O/ || { echo "copy failed"; exit 1; }
sed -e "s#out_dir: results_full12#out_dir: $O#" -e "s#model: Qwen/Qwen3-32B#model: $M#" -e "s#max_tokens: 1024#max_tokens: 4096#" config/full12.yaml > $C
grep -q "out_dir: $O" $C && grep -q "model: $M" $C || { echo "config edit failed"; exit 1; }
curl -s -H "Authorization: Bearer $(cat ~/.vllm_key)" http://localhost:18000/v1/models | grep -q "\"$M\"" \
  || { echo "model $M is not being served on localhost:18000 - start it on the GPU server first"; exit 1; }
echo "=== $M: test main  $(date)"; python -u -m llmanno.cli test --resolve --config $C || exit 1
echo "=== $M: test swap  $(date)"; python -u -m llmanno.cli test --swap --resolve --config $C || exit 1
echo "=== TRANSFER DONE $M  $(date)"
