"""Robustness to noisy marker lists (test only, no new tuning).

The frozen prompts are applied to held-out clusters whose marker lists were perturbed before prompting:
  drop 25% / 50%   : a random 25% or 50% of each cluster's marker genes removed (with their statistics)
  swap 25% / 50%   : a random 25% or 50% replaced by markers of another random cluster of the same cohort
                     (with that cluster's statistics) - simulates contaminated or mixed clusters
  shuffle          : marker order randomly permuted (ranking noise)
Depleted genes and the marker panel are left unchanged. Prompts: GPTCelltype-style, default, optimized
(final search space, best prompt of each half), all with constrained re-query, as in the test stage.
Fixed seed per cohort and condition. Never changes the reference labels.

  python -u scripts/marker_noise.py [config]      default config/full12_extpanel.yaml (Qwen3-32B served)
Writes <out>/marker_noise.csv (per cohort, condition and prompt) and prints a summary.
"""
import json
import sys
import zlib

import numpy as np
import pandas as pd

from llmanno.annotate import annotate
from llmanno.cli import _cfg, _client, _load, _out, _split
from llmanno.prompts import PromptSpec
from llmanno.scoring import score

CONDITIONS = [("clean", None, 0.0), ("drop 25%", "drop", 0.25), ("drop 50%", "drop", 0.5),
              ("swap 25%", "swap", 0.25), ("swap 50%", "swap", 0.5), ("shuffle order", "shuffle", 0.0)]


def perturb(df: pd.DataFrame, kind, frac: float, rng: np.random.Generator) -> pd.DataFrame:
    if kind is None:
        return df
    df = df.copy().reset_index(drop=True)
    new_m, new_p, new_l = [], [], []
    for i, r in df.iterrows():
        m, p, l = list(r["markers"]), list(r["pct"]), list(r["logfc"])
        n = len(m); k = int(round(frac * n))
        if kind == "drop" and k:
            keep = sorted(rng.choice(n, n - k, replace=False))
            m, p, l = [m[j] for j in keep], [p[j] for j in keep], [l[j] for j in keep]
        elif kind == "swap" and k and len(df) > 1:
            j = int(rng.choice([x for x in range(len(df)) if x != i]))
            donor = [(g, dp, dl) for g, dp, dl in zip(df.at[j, "markers"], df.at[j, "pct"], df.at[j, "logfc"]) if g not in m]
            pos = sorted(rng.choice(n, min(k, len(donor)), replace=False))
            for q, (g, dp, dl) in zip(pos, donor):
                m[q], p[q], l[q] = g, dp, dl
        elif kind == "shuffle":
            perm = rng.permutation(n)
            m, p, l = [m[j] for j in perm], [p[j] for j in perm], [l[j] for j in perm]
        new_m.append(m); new_p.append(p); new_l.append(l)
    df["markers"], df["pct"], df["logfc"] = new_m, new_p, new_l
    return df


cfg = _cfg(sys.argv[1] if len(sys.argv) > 1 else "config/full12_extpanel.yaml")
out = _out(cfg)
mp = cfg["optimize"]["min_cluster_purity"]
nrep = cfg["llm"]["n_repeats"]
rows = []
for half, swap in (("main", False), ("swap", True)):
    _, test_ids = _split(cfg, swap)
    opt = PromptSpec(**json.loads((out / f"best_prompt_macro_f1_{half}.json").read_text()))
    client = _client(cfg, test_ids)
    data = _load(cfg, test_ids)
    for name, kind, frac in CONDITIONS:
        for d in test_ids:
            rng = np.random.default_rng(zlib.crc32(f"{d}|{name}".encode()))
            df = perturb(data[d], kind, frac, rng)
            for label, spec in (("GPTCelltype-style", None), ("default", PromptSpec()), ("optimized", opt)):
                s = score(annotate(df, client, spec, nrep, resolve=True), mp)
                rows.append({"dataset": d, "half": half, "condition": name, "prompt": label,
                             "macro_f1": s["macro_f1"], "accuracy": s["accuracy"]})
            print(f"{half} {name:13s} {d}: " + "  ".join(f"{r['prompt']} {r['macro_f1']:.2f}" for r in rows[-3:]), flush=True)

t = pd.DataFrame(rows)
t.to_csv(out / "marker_noise.csv", index=False)
pd.set_option("display.width", 200)
order = [c[0] for c in CONDITIONS]
print("\n===== Mean macro-F1 over 12 held-out cohorts =====")
print(t.pivot_table(index="condition", columns="prompt", values="macro_f1").reindex(order)
      [["GPTCelltype-style", "default", "optimized"]].round(3).to_string())
print("\n===== Mean accuracy =====")
print(t.pivot_table(index="condition", columns="prompt", values="accuracy").reindex(order)
      [["GPTCelltype-style", "default", "optimized"]].round(3).to_string())
print("usage:", client.usage)
