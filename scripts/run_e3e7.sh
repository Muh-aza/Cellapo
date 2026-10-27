#!/bin/bash
# Paper-style experiments E3, E5, E6, E7 (and E4 when the credibility results exist). Test only, Qwen3-32B on GPU 0.
# Waits for scripts/run_e1e2.sh to finish (E6 needs results_m200 markers; one heavy job at a time). Log: e37_log.txt
cd ~/llm-cell-annotation
say() { echo "=== $*  $(date)"; }
export PYTHONPATH="$PWD/scripts:$PYTHONPATH"
say "waiting for run_e1e2.sh"
while pgrep -u $USER -f "[r]un_e1e2.sh" > /dev/null; do sleep 120; done
curl -s -H "Authorization: Bearer $(cat ~/.vllm_key)" http://localhost:18000/v1/models | grep -q '"Qwen/Qwen3-32B"' \
  || { say "Qwen/Qwen3-32B is not being served on localhost:18000"; exit 1; }
say "E3 LLM integration (no LLM calls)";  python -u scripts/e3_llm_integration.py > e3_log.txt 2>&1 && say "E3 done" || say "E3 FAILED"
say "E5 CytoAnalyst-style";               python -u scripts/e5_cytoanalyst_style.py > e5_log.txt 2>&1 && say "E5 done" || say "E5 FAILED"
if [ -d results_m200/markers ]; then
  say "E6 marker ranking";                python -u scripts/e6_marker_ranking.py config/full12_m200.yaml results_full12_extpanel > e6_log.txt 2>&1 && say "E6 done" || say "E6 FAILED"
else say "E6 skipped: results_m200/markers missing (run_e1e2.sh)"; fi
say "E7 plug-in";                         python -u scripts/e7_plugin.py > e7_log.txt 2>&1 && say "E7 done" || say "E7 FAILED"
if [ -f results_full12_extpanel/supp/credibility_clusters.csv ]; then
  say "E4 talk-to-machine";               python -u scripts/e4_talk_to_machine.py > e4_log.txt 2>&1 && say "E4 done" || say "E4 FAILED"
else say "E4 skipped: run scripts/run_supp.sh first, then: python -u scripts/e4_talk_to_machine.py"; fi
for f in e3 e5 e6 e7 e4; do [ -f ${f}_log.txt ] && { echo; echo "----- $f"; tail -14 ${f}_log.txt; }; done
say "ALL DONE"
