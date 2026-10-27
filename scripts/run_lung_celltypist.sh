#!/bin/bash
# Lung reference mapping (CPU only): CellTypist on the same 326 HLCA clusters as the LLM pipeline.
#   1. Cells_Lung_Airway.pkl  (separate lung/airway atlas)          -> results_hlca/test_scores_celltypist_airway.csv
#   2. Human_Lung_Atlas.pkl   (trained on HLCA core = upper bound)  -> results_hlca/test_scores_celltypist_hlca.csv
# Log: lung_celltypist_log.txt
cd ~/llm-cell-annotation
say() { echo "=== $*  $(date)"; }
say "CellTypist lung models available"
python - <<'END_OF_PY'
from celltypist import models
d = models.models_description()
print(d[d.iloc[:, 0].astype(str).str.contains("Lung|Airway|Respir", case=False)].to_string())
END_OF_PY
for m in "Cells_Lung_Airway.pkl airway" "Human_Lung_Atlas.pkl hlca"; do
  set -- $m
  say "model $1"
  python -u scripts/lung_celltypist.py --model $1 --tag $2 && say "$1 done" || say "$1 FAILED"
done
say "ALL DONE"
