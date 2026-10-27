#!/bin/bash
# Random search vs TPE in the FINAL search space (extended + marker panel), main split (tune D1-D6, test D7-D12).
# Random search, seeds 0/1/2, 100 trials each, same clusters/markers as the final method.
# TPE counterparts already exist: results_full12_extpanel (seed 0), results_full12_extpanel_seed1, _seed2.
#   -> results_full12_extpanel_random_s{0,1,2}/test_scores_main_resolve.csv
# Log: random_final_log.txt (+ random_final_s{0,1,2}_log.txt)
cd ~/llm-cell-annotation
B=config/full12_extpanel.yaml
[ -f $B ] || { echo "=== missing $B"; exit 1; }
for s in 0 1 2; do
  C=config/full12_extpanel_random_s$s.yaml
  sed -e "s#out_dir: results_full12_extpanel#out_dir: results_full12_extpanel_random_s$s#" \
      -e "s#  seed: 0#  seed: $s#" -e "s#method: tpe#method: random#" $B > $C
  grep -q "method: random" $C && grep -q "seed: $s" $C && grep -q "results_full12_extpanel_random_s$s" $C \
    || { echo "=== config edit FAILED for seed $s"; exit 1; }
  mkdir -p results_full12_extpanel_random_s$s && cp -rn results_full12_extpanel/markers results_full12_extpanel_random_s$s/
done
one() {
  s=$1; C=config/full12_extpanel_random_s$s.yaml; L=random_final_s${s}_log.txt
  echo "=== random seed $s optimize  $(date)"
  python -u -m llmanno.cli optimize --config $C > $L 2>&1 \
  && echo "=== random seed $s test  $(date)" && python -u -m llmanno.cli test --resolve --config $C >> $L 2>&1 \
  && echo "=== random seed $s done  $(date)" || echo "=== random seed $s FAILED  $(date)"
}
one 0 & one 1 & one 2 &
wait
python scripts/compare_random_tpe.py
echo "=== ALL DONE  $(date)"
