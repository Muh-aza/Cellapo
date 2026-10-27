#!/bin/bash
# Robustness of the FINAL method (extended + panel search, + ask-again). Same clusters (markers copied).
#   seeds 1, 2 : optimizer seed changed, tune D1-D6, test D7-D12      -> results_full12_extpanel_seed{1,2}
#   LOCO       : tune on 11 cohorts, test the left-out one (60 trials, as in the first LOCO; 3 in parallel)
#                -> results_full12_extpanel/test_scores_loco_Dk_resolve.csv
# Log: final_robust_log.txt (+ final_loco_logs/Dk.txt)
cd ~/llm-cell-annotation
B=config/full12_extpanel.yaml
[ -f $B ] || { echo "=== missing $B"; exit 1; }
sed -e 's#n_trials: 100#n_trials: 60#' $B > config/full12_extpanel_loco.yaml
for s in 1 2; do
  sed -e "s#out_dir: results_full12_extpanel#out_dir: results_full12_extpanel_seed$s#" -e "s#  seed: 0#  seed: $s#" $B > config/full12_extpanel_seed$s.yaml
  grep -q "seed: $s" config/full12_extpanel_seed$s.yaml || { echo "=== seed edit FAILED"; exit 1; }
  mkdir -p results_full12_extpanel_seed$s && cp -rn results_full12_extpanel/markers results_full12_extpanel_seed$s/
done
grep -q "n_trials: 60" config/full12_extpanel_loco.yaml || { echo "=== loco edit FAILED"; exit 1; }

seed_run() {
  C=config/full12_extpanel_seed$1.yaml
  echo "=== seed $1 optimize  $(date)"; python -u -m llmanno.cli optimize --config $C > final_seed$1_log.txt 2>&1 \
  && echo "=== seed $1 test  $(date)" && python -u -m llmanno.cli test --resolve --config $C >> final_seed$1_log.txt 2>&1 \
  && echo "=== seed $1 done  $(date)" || echo "=== seed $1 FAILED  $(date)"
}
loco_one() {
  d=$1; C=config/full12_extpanel_loco.yaml
  python -u -m llmanno.cli optimize --config $C --loco $d > final_loco_logs/$d.txt 2>&1 \
  && python -u -m llmanno.cli test --config $C --loco $d --resolve >> final_loco_logs/$d.txt 2>&1 \
  && echo "=== LOCO $d done  $(date)" || echo "=== LOCO $d FAILED  $(date)"
}
export -f loco_one
mkdir -p final_loco_logs
seed_run 1 & seed_run 2 &
echo D1 D2 D3 D4 D5 D6 D7 D8 D9 D10 D11 D12 | tr ' ' '\n' | xargs -P 3 -I{} bash -c 'loco_one {}'
wait
echo "=== ALL DONE  $(date)"
