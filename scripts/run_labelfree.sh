#!/bin/bash
# Label-free optimization: tune the prompt WITHOUT reference labels (core search space, Qwen3-32B).
# Objective = agreement of answers between matched clusters across tuning cohorts + distinctness +
# paraphrase stability (llmanno.reward); reference labels are used only to score the held-out cohorts.
# Same clusters/markers as results_full12; the supervised best prompts are copied in for a direct comparison.
#   results : results_full12_labelfree/test_scores_{main,swap}_resolve.csv
#             (prompts: baseline, default, optimized [supervised], optimized_label_free)
# Log: labelfree_log.txt (+ labelfree_main_log.txt, labelfree_swap_log.txt)
cd ~/llm-cell-annotation
say() { echo "=== $*  $(date)"; }
B=config/full12.yaml; C=config/full12_labelfree.yaml; O=results_full12_labelfree
[ -f $B ] || { say "missing $B"; exit 1; }
curl -s -H "Authorization: Bearer $(cat ~/.vllm_key)" http://localhost:18000/v1/models | grep -q '"Qwen/Qwen3-32B"' \
  || { say "Qwen/Qwen3-32B is not being served on localhost:18000"; exit 1; }
sed -e "s#out_dir: results_full12\$#out_dir: $O#" $B > $C
grep -q "out_dir: $O" $C || { say "config edit FAILED"; exit 1; }
mkdir -p $O && cp -rn results_full12/markers $O/ && cp results_full12/best_prompt_macro_f1_main.json results_full12/best_prompt_macro_f1_swap.json $O/ \
  || { say "copy FAILED"; exit 1; }
say "label-free optimize + test: main and swap in parallel"
( python -u -m llmanno.cli optimize --objective label_free --config $C > labelfree_main_log.txt 2>&1 \
  && python -u -m llmanno.cli test --resolve --config $C >> labelfree_main_log.txt 2>&1 && say "main done" || say "main FAILED" ) &
( python -u -m llmanno.cli optimize --objective label_free --swap --config $C > labelfree_swap_log.txt 2>&1 \
  && python -u -m llmanno.cli test --swap --resolve --config $C >> labelfree_swap_log.txt 2>&1 && say "swap done" || say "swap FAILED" ) &
wait
python - <<'END_OF_PY'
import pandas as pd, os
from scipy.stats import wilcoxon
O = "results_full12_labelfree"
t = [pd.read_csv(f"{O}/test_scores_{h}_resolve.csv") for h in ("main", "swap") if os.path.exists(f"{O}/test_scores_{h}_resolve.csv")]
if t:
    t = pd.concat(t)
    print("\nLabel-free vs supervised optimization, 12 held-out cohorts (core space, constrained re-query):")
    print(t.groupby("prompt", sort=False)[["macro_f1", "accuracy"]].mean().round(3).to_string())
    w = t.pivot_table(index="dataset", columns="prompt", values="macro_f1")
    for a, b in (("optimized_label_free", "default"), ("optimized_label_free", "optimized")):
        if a in w and b in w:
            d = (w[a] - w[b]).dropna()
            if (d != 0).any():
                print(f"{a} vs {b}: better {(d > 0).sum()}/{len(d)}, mean {d.mean():+.3f}, P = {wilcoxon(d).pvalue:.4f}")
END_OF_PY
say "ALL DONE"
