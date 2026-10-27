#!/bin/bash
# Leave-one-cohort-out: for each cohort, tune on the other 11 and test on it (3 runs in parallel).
cd ~/llm-cell-annotation
run_one() {
  d=$1
  python -u -m llmanno.cli optimize --config config/full12_loco.yaml --loco $d > loco_logs/$d.txt 2>&1 \
  && python -u -m llmanno.cli test --config config/full12_loco.yaml --loco $d >> loco_logs/$d.txt 2>&1 \
  && echo "$d done" >> loco_logs/_progress.txt
}
export -f run_one
mkdir -p loco_logs
echo D1 D2 D3 D4 D5 D6 D7 D8 D9 D10 D11 D12 | tr ' ' '\n' | xargs -P 3 -I{} bash -c 'run_one {}'
echo "ALL LOCO DONE" >> loco_logs/_progress.txt
