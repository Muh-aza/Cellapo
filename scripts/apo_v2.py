"""CellAPO v2 - the original search space plus two new categories, tuned ONLY on the tuning cohorts.

New categories (motivated by E6 and B2; chosen here by the optimizer, not by test results):
  ranking  : order of the cluster's markers before the top-N are shown
             wilcoxon (v1) | log2fc | log2fc_pct25 (log2FC among genes expressed in >= 25% of nuclei)
  examples : textbook (v1, hand-written FEW_SHOT) | reference (one real labelled cluster per class, retrieved at
             run time from labelled REFERENCE cohorts; never written into the prompt template)
Leakage control: during tuning, a cohort's reference examples come only from the OTHER tuning cohorts; at test time
from the tuning cohorts of that split. Test cohorts are never used for examples or for choosing the prompt.
NIH NOT-OD-25-081: everything runs on the local vLLM (same check as llmanno); reference examples are data-derived,
so they are retrieved from the user's own labelled data at run time and are not part of the published template.
Same objective as llmanno.optimize (mean macro-F1 over tuning cohorts, n_repeats from config, no re-query),
TPE (Optuna, project seed), n_trials from config. Test: re-query on, as in the v1 '{half}_resolve' runs.

  python -u scripts/apo_v2.py main|swap [n_trials]
Writes results_full12_extpanel/v2/{optimize_history,best_prompt,test}_v2_<half>.*
"""
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import llmanno.annotate as A
from llmanno.annotate import annotate
from llmanno.cli import _cfg, _client, _load, _split
from llmanno.prompts import CLASS_NAMES, PromptSpec, render, space
from llmanno.standardize import CLASSES
from paperstyle_common import evidence_block, score

HALF = sys.argv[1] if len(sys.argv) > 1 else "main"
cfg = _cfg("config/full12_extpanel.yaml")
cfg200 = _cfg("config/full12_m200.yaml")              # same clusters, 200 Wilcoxon markers per cluster (for re-ranking)
NT = int(sys.argv[2]) if len(sys.argv) > 2 else cfg["optimize"]["n_trials"]
mp, nrep, seed = cfg["optimize"]["min_cluster_purity"], cfg["llm"]["n_repeats"], cfg["project"]["seed"]
R = Path("results_full12_extpanel"); OUT = R / "v2"; OUT.mkdir(parents=True, exist_ok=True)
SP = {**space(cfg["optimize"].get("search_space")), "ranking": ["wilcoxon", "log2fc", "log2fc_pct25"],
      "examples": ["textbook", "reference"]}


def pnum(x):
    try:
        return float(x)
    except Exception:
        return np.nan


def rerank(df, how):
    if how == "wilcoxon":
        return df
    df = df.copy().reset_index(drop=True)
    M, P, L = [], [], []
    for _, r in df.iterrows():
        m, p, l = list(r["markers"]), [pnum(x) for x in r["pct"]], [pnum(x) for x in r["logfc"]]
        idx = list(range(len(m)))
        key = lambda i: -np.nan_to_num(l[i], nan=-9)
        if how == "log2fc":
            idx = sorted(idx, key=key)
        else:
            thr = 0.25 if np.nanmax(p) <= 1 else 25
            ok = [i for i in idx if np.nan_to_num(p[i], nan=0) >= thr]
            idx = sorted(ok, key=key) + [i for i in idx if i not in ok]
        M.append([m[i] for i in idx]); P.append([r["pct"][i] for i in idx]); L.append([r["logfc"][i] for i in idx])
    df["markers"], df["pct"], df["logfc"] = M, P, L
    return df


def example_block(pool, fmt):
    """One real labelled cluster per class (highest purity, then size) from the given reference cohorts."""
    p = pool[(pool.purity >= 0.9) & (pool.n_cells >= 200) & pool.truth.isin(CLASSES)]
    ex = p.sort_values(["purity", "n_cells"], ascending=False).groupby("truth").head(1)
    parts = []
    for i, (_, r) in enumerate(ex.iterrows()):
        name = CLASS_NAMES.get(r.truth, r.truth)
        ans = json.dumps({"cell_type": name, "subtype": None}) if fmt.startswith("json") else name
        parts.append(f"Example {i + 1}:\n{evidence_block(r, 10)}\nExample answer: {ans}")
    return ("Worked examples (real labelled clusters from reference cohorts):\n" + "\n\n".join(parts)
            + "\n\nNow the cluster to annotate:\n"), sorted(ex.truth)


PREFIX = {"text": ""}
_orig_render = A.render


def _render(spec, markers, *a, **k):          # llmanno.annotate calls render(); add the reference examples in front
    sy, us = _orig_render(spec, markers, *a, **k)
    return sy, PREFIX["text"] + us


A.render = _render


def run(df, client, full, ref_pool, resolve):
    """Annotate one cohort with a v2 spec dict (10 v1 categories + ranking + examples)."""
    base = PromptSpec(**{k: v for k, v in full.items() if k in PromptSpec.__dataclass_fields__})
    d = rerank(df, full["ranking"])
    if full["examples"] == "reference":
        base = dataclasses.replace(base, few_shot=0)
        PREFIX["text"] = example_block(rerank(ref_pool, full["ranking"]), base.fmt)[0]
    else:
        PREFIX["text"] = ""
    try:
        return annotate(d, client, base, nrep, resolve=resolve)
    finally:
        PREFIX["text"] = ""


tune_ids, test_ids = _split(cfg, HALF == "swap")
tune = {d: v.reset_index(drop=True) for d, v in _load(cfg200, tune_ids).items()}
loo_pool = {d: pd.concat([tune[o] for o in tune_ids if o != d], ignore_index=True) for d in tune_ids}
client = _client(cfg, tune_ids)
history = []


def objective(trial):
    full = {k: trial.suggest_categorical(k, v) for k, v in SP.items()}
    per = {d: score(run(tune[d], client, full, loo_pool[d], resolve=False), mp) for d in tune_ids}
    val = float(np.mean([m.get("macro_f1", 0.0) for m in per.values()]))
    history.append({"trial": trial.number, "spec": full, "objective": val, "info": {"per_dataset": per}})
    best = max(h["objective"] for h in history)
    print(f"trial {trial.number:3d}  macro_f1={val:.3f}  best={best:.3f}  {json.dumps(full)}", flush=True)
    (OUT / f"optimize_history_v2_{HALF}.partial.json").write_text(json.dumps(history, default=float))
    return val


import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)
study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
v1 = json.loads((R / f"best_prompt_macro_f1_{HALF}.json").read_text())
study.enqueue_trial({**{k: v1[k] for k in SP if k in v1}, "ranking": "wilcoxon", "examples": "textbook"})  # v1 best as trial 0
study.optimize(objective, n_trials=NT)
(OUT / f"optimize_history_v2_{HALF}.json").write_text(json.dumps(history, indent=1, default=float))
H = pd.DataFrame([{**h["spec"], "objective": h["objective"]} for h in history])
best = H.loc[H.objective.idxmax()].drop("objective").to_dict()
best_tb = H[H.examples == "textbook"].sort_values("objective").iloc[-1].drop("objective").to_dict()
fix = lambda s: {k: (int(v) if k in ("n_markers", "few_shot") else v) for k, v in s.items()}
best, best_tb = fix(best), fix(best_tb)
(OUT / f"best_prompt_v2_{HALF}.json").write_text(json.dumps(best, indent=1))
(OUT / f"best_prompt_v2_textbook_{HALF}.json").write_text(json.dumps(best_tb, indent=1))
print(f"\n[{HALF}] tuning macro-F1: v1 best (trial 0) {history[0]['objective']:.3f} | v2 best {H.objective.max():.3f} "
      f"| v2 best with textbook examples {H[H.examples == 'textbook'].objective.max():.3f}")
print("v2 best:", json.dumps(best)); print("v2 best (textbook):", json.dumps(best_tb))

# ---- test once on the held-out cohorts (re-query on, as in the v1 '{half}_resolve' runs)
test = _load(cfg200, test_ids); ref = pd.concat(list(tune.values()), ignore_index=True)
tclient = _client(cfg, test_ids)
v1full = {**v1, "ranking": "wilcoxon", "examples": "textbook"}
rows = []
(OUT / "annotations").mkdir(exist_ok=True)
for d in test_ids:
    for name, full in (("v1 CellAPO prompt", v1full), ("v2 CellAPO prompt", best), ("v2 textbook-only", best_tb)):
        ann = run(test[d], tclient, full, ref, resolve=True)
        if name != "v1 CellAPO prompt":
            ann.to_json(OUT / "annotations" / f"{name.split()[0]}{'_tb' if 'textbook' in name else ''}_{HALF}_{d}.json", orient="records", indent=1)
        rows.append({"dataset": d, "half": HALF, "prompt": name, **score(ann, mp)})
    print(f"{d} tested", flush=True)
T = pd.DataFrame(rows); T.to_csv(OUT / f"test_v2_{HALF}.csv", index=False)
print(f"\n===== CellAPO v2 [{HALF}]: held-out cohorts {test_ids} (prompt only, re-query on) =====")
print(T.groupby("prompt", sort=False)[["macro_f1", "accuracy"]].mean().round(3).to_string())
print("usage tune:", client.usage, "| test:", tclient.usage)
print("ALL DONE")
