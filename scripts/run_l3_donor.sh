#!/bin/bash
# L3 glial states, redesigned as a DONOR SPLIT within D3 (Mathys 2023, 427 donors).
# D3 donors are split at random (seed 0) into two halves: D3a and D3b. Same glial states in both halves,
# no donor shared. Tune on D3a -> test on D3b, then swap (tune D3b -> test D3a). Same LLM and search as L3.
#   config  : config/full12_l3_donor.yaml (built from config/full12_l3.yaml)
#   results : results_l3_donor/test_scores_{main,swap}_resolve.csv
# Log: l3_donor_log.txt (+ l3_donor_main_log.txt, l3_donor_swap_log.txt)
cd ~/llm-cell-annotation
say() { echo "=== $*  $(date)"; }
B=config/full12_l3.yaml; C=config/full12_l3_donor.yaml
[ -f $B ] || { say "missing $B"; exit 1; }
say "build config"
python - <<'END_OF_PY' || { say "config FAILED"; exit 1; }
import yaml, anndata as ad
cfg = yaml.safe_load(open("config/full12_l3.yaml"))
d3 = cfg["datasets"]["D3"]
obs = ad.read_h5ad(d3["path"], backed="r").obs
cands = ["projid", "individualID", "individual_id", "donor_id", "donor", "Donor", "subject", "subject_id",
         "patient", "patient_id", "sample_id", "sample"]
key = next((c for c in cands if c in obs.columns and 50 <= obs[c].nunique() <= 1000), None)
if key is None:
    raise SystemExit(f"no donor column found; obs columns: {list(obs.columns)}")
print(f"donor key: {key} ({obs[key].nunique()} donors)")
cfg["datasets"] = {f"D3{h}": {**d3, "name": f"Mathys2023 donor half {h}",
                                "donor_split": {"key": key, "half": i, "seed": 0}} for i, h in enumerate("ab")}
cfg["split"] = {"optimize": ["D3a"], "test": ["D3b"]}
cfg["project"]["out_dir"] = "results_l3_donor"
cfg["project"]["name"] = "llm-cell-annotation-l3-donor"
yaml.safe_dump(cfg, open("config/full12_l3_donor.yaml", "w"), sort_keys=False)
print("config written")
END_OF_PY
say "L3 donor markers (CPU)"
python -u -m llmanno.cli markers --config $C || { say "markers FAILED"; exit 1; }
say "L3 donor optimize + test: tune D3a / tune D3b (in parallel)"
( python -u -m llmanno.cli optimize --config $C > l3_donor_main_log.txt 2>&1 \
  && python -u -m llmanno.cli test --resolve --config $C >> l3_donor_main_log.txt 2>&1 && say "main done" || say "main FAILED" ) &
( python -u -m llmanno.cli optimize --swap --config $C > l3_donor_swap_log.txt 2>&1 \
  && python -u -m llmanno.cli test --swap --resolve --config $C >> l3_donor_swap_log.txt 2>&1 && say "swap done" || say "swap FAILED" ) &
wait
python - <<'END_OF_PY'
import pandas as pd, os
for h in ("main", "swap"):
    f = f"results_l3_donor/test_scores_{h}_resolve.csv"
    if os.path.exists(f):
        t = pd.read_csv(f)
        print(f"\n{h} (test on {'D3b' if h == 'main' else 'D3a'}):")
        print(t.groupby("prompt", sort=False)[["macro_f1", "accuracy", "partial_credit"]].mean().round(3).to_string())
END_OF_PY
say "ALL DONE"
