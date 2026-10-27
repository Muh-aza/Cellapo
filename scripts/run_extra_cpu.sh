#!/bin/bash
# Extra analyses, CPU only (no LLM): lung CellTypist again (now also saves per-cluster labels),
# then A5 impure clusters, A6 cluster size / marker strength, A10 agreement with CellTypist, for brain and lung.
# Log: extra_cpu_log.txt
cd ~/llm-cell-annotation
say() { echo "=== $*  $(date)"; }
say "lung CellTypist (airway model) with per-cluster labels"
python -u scripts/lung_celltypist.py --model Cells_Lung_Airway.pkl --tag airway > lung_celltypist_airway2_log.txt 2>&1 && say "done" || say "FAILED"
say "A5/A6/A10 brain"
python -u scripts/extra_cpu.py && say "brain done" || say "brain FAILED"
say "A5/A6/A10 lung"
python -u scripts/extra_cpu.py --config config/hlca.yaml --ct-dir results_hlca/annotations/celltypist_airway && say "lung done" || say "lung FAILED"
say "ALL DONE"
