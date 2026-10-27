#!/bin/bash
# Data efficiency of the final method: how many labelled tuning cohorts are needed?
# Tune on 1, 2, 3 or 6 of D1-D6 (subsets fixed in advance, two per size), always test on D7-D12.
# Same final search space (extended + panel), 60 trials each (as LOCO), + re-query. Markers copied, no re-clustering.
# Starts by itself after the run_next.sh queue (GPU). Log: data_eff_log.txt (+ data_eff_logs/<run>.txt)
cd ~/llm-cell-annotation
export PYTHONPATH=src
B=config/full12_extpanel.yaml
say() { echo "=== $*  $(date '+%F %H:%M')"; }
declare -A SETS=( [k1a]="D1" [k1b]="D4" [k2a]="D1, D2" [k2b]="D4, D5" [k3a]="D1, D2, D3" [k3b]="D4, D5, D6" [k6]="D1, D2, D3, D4, D5, D6" )
mkdir -p data_eff_logs
for r in "${!SETS[@]}"; do
  C=config/deff_$r.yaml; O=results_deff_$r
  sed -e "s#out_dir: results_full12_extpanel#out_dir: $O#" -e "s#n_trials: 100#n_trials: 60#" \
      -e "s#  optimize: \[D1, D2, D3, D4, D5, D6\]#  optimize: [${SETS[$r]}]#" $B > $C
  grep -q "out_dir: $O" $C && grep -q "n_trials: 60" $C && grep -q "optimize: \[${SETS[$r]}\]" $C || { say "config edit FAILED ($r)"; exit 1; }
  mkdir -p $O && cp -rn results_full12_extpanel/markers $O/
done
say "waiting for the run_next.sh queue (GPU)"
while pgrep -u "$USER" -f "run_next.sh|run_final_robust.sh|run_resolution.sh" > /dev/null; do sleep 300; done
one() {
  r=$1; C=config/deff_$r.yaml
  python -u -m llmanno.cli optimize --config $C > data_eff_logs/$r.txt 2>&1 \
  && python -u -m llmanno.cli test --resolve --config $C >> data_eff_logs/$r.txt 2>&1 \
  && echo "=== $r done  $(date '+%F %H:%M')" || echo "=== $r FAILED  $(date '+%F %H:%M')"
}
export -f one
say "start 7 runs, 3 at a time"
echo k1a k1b k2a k2b k3a k3b k6 | tr ' ' '\n' | xargs -P 3 -I{} bash -c 'one {}'
say "ALL DONE"
