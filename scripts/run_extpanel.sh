#!/bin/bash
# Extended search + canonical marker panel option (candidate final method). Same 12 cohorts and split.
# Reuses the extended markers (50 per cluster) and adds the panel % from the panel run (same clusters,
# matched by cluster id and size), so no new clustering is needed. Log: extpanel_log.txt
cd ~/llm-cell-annotation
C=config/full12_extpanel.yaml
sed -e 's#out_dir: results_full12_ext#out_dir: results_full12_extpanel#' \
    -e 's#search_space: {n_markers: \[5, 10, 20, 30, 50\], few_shot: \[0, 1, 3, 5\]}#search_space: {n_markers: [5, 10, 20, 30, 50], few_shot: [0, 1, 3, 5], panel: [none, canonical]}#' \
    config/full12_ext.yaml > $C
grep -q "results_full12_extpanel" $C && grep -q "panel: \[none, canonical\]" $C || { echo "=== config edit FAILED"; exit 1; }
mkdir -p results_full12_extpanel/markers
python - <<'END_OF_PY' || { echo "=== marker merge FAILED"; exit 1; }
import json, glob
for f in sorted(glob.glob("results_full12_ext/markers/D*.json")):
    d = f.split("/")[-1]
    ext, pan = json.load(open(f)), json.load(open(f"results_full12_panel/markers/{d}"))
    p = {(c["cluster"], c["n_cells"]): c.get("panel") or {} for c in pan["clusters"]}
    miss = 0
    for c in ext["clusters"]:
        c["panel"] = p.get((c["cluster"], c["n_cells"]), {})
        miss += not c["panel"]
    json.dump(ext, open(f"results_full12_extpanel/markers/{d}", "w"), indent=1)
    print(d, len(ext["clusters"]), "clusters, without panel:", miss)
END_OF_PY
run() { echo "=== $*  $(date)"; python -u -m llmanno.cli "$@" --config $C || { echo "=== FAILED: $*"; exit 1; }; }
run optimize; run test --resolve
run optimize --swap; run test --swap --resolve
echo "=== ALL DONE  $(date)"
