"""E1 - Do more marker genes help? (motivated by CellTypeAI, which reports best accuracy with > 100 genes).

The frozen CellAPO prompt of each split (best_prompt_macro_f1_{main,swap}.json, final search space) is applied,
unchanged except for the number of marker genes, to its held-out cohorts: N = 30 (tuned value), 50, 75, 100,
150, 200. Marker evidence comes from a markers stage re-run with 200 markers per cluster (same clusters, same
filters, same statistics; config built by scripts/run_e1e2.sh). Constrained re-query as in the test stage.
Test only, no new tuning, labels used only to score.

  python -u scripts/markers_extended.py config/full12_m200.yaml results_full12_extpanel
Writes <out>/markers_extended.csv (per cohort x N) and prints a summary.
"""
import dataclasses
import json
import sys
from pathlib import Path

import pandas as pd

from llmanno.annotate import annotate
from llmanno.cli import _cfg, _client, _load, _out, _split
from llmanno.prompts import PromptSpec
from llmanno.scoring import score

cfg = _cfg(sys.argv[1] if len(sys.argv) > 1 else "config/full12_m200.yaml")
BEST = Path(sys.argv[2] if len(sys.argv) > 2 else "results_full12_extpanel")
out = _out(cfg)
mp, nrep = cfg["optimize"]["min_cluster_purity"], cfg["llm"]["n_repeats"]
NS = [30, 50, 75, 100, 150, 200]


def marker_field(sd):
    """name of the PromptSpec field that holds the number of marker genes (value 30 in the tuned prompt)."""
    cands = [k for k, v in sd.items() if isinstance(v, int) and not isinstance(v, bool) and "marker" in k.lower()]
    if not cands:
        cands = [k for k, v in sd.items() if isinstance(v, int) and not isinstance(v, bool) and v in (5, 10, 20, 30, 50)]
    if len(cands) != 1:
        raise SystemExit(f"cannot identify the marker-count field in the prompt spec: {sd}")
    return cands[0]


def make_spec(sd, field, n):
    try:
        return PromptSpec(**{**sd, field: n})
    except Exception:                      # value outside the search-space choices: set it after construction
        sp = PromptSpec(**sd)
        try:
            return dataclasses.replace(sp, **{field: n})
        except Exception:
            object.__setattr__(sp, field, n)
            return sp


rows = []
for half, swap in (("main", False), ("swap", True)):
    _, test_ids = _split(cfg, swap)
    sd = json.loads((BEST / f"best_prompt_macro_f1_{half}.json").read_text())
    field = marker_field(sd)
    print(f"{half}: marker-count field '{field}' (tuned value {sd[field]}); held-out {test_ids}", flush=True)
    client = _client(cfg, test_ids)
    data = _load(cfg, test_ids)
    for d in test_ids:
        nmax = int(data[d]["markers"].map(len).median())
        for n in NS:
            ann = annotate(data[d], client, make_spec(sd, field, n), nrep, resolve=True)
            s = score(ann, mp)
            rows.append({"dataset": d, "half": half, "n_markers": n, "markers_available_median": nmax, **s})
        print(f"  {d} done (median markers available {nmax})", flush=True)

T = pd.DataFrame(rows)
T.to_csv(out / "markers_extended.csv", index=False)
print("\n===== E1: macro-F1 / accuracy by number of marker genes (12 held-out cohorts, frozen CellAPO prompt) =====")
print(T.groupby("n_markers")[["macro_f1", "accuracy"]].agg(["mean", "std"]).round(3).to_string())
w = T.pivot_table(index="dataset", columns="n_markers", values="macro_f1")
from scipy.stats import wilcoxon
for n in NS[1:]:
    dd = (w[n] - w[30]).dropna()
    p = wilcoxon(dd).pvalue if (dd != 0).any() and len(dd) >= 5 else float("nan")
    print(f"N = {n:3d} vs 30: mean diff {dd.mean():+.3f}, better {(dd > 0).sum()}/{len(dd)}, worse {(dd < 0).sum()}, P = {p:.3g}")
print("usage:", client.usage)
print("ALL DONE")
