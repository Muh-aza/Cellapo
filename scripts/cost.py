"""Cost and speed of the method (no LLM calls): reads saved results and run logs.

  python scripts/cost.py
For the final method (extended search, results_full12_ext) and the main search (results_full12):
  - one-time optimization: trials x tuning clusters = LLM calls (upper bound; repeated prompts are cached)
  - annotating a new cohort: 1 call per cluster + ask-again calls actually made
  - prompt length of the best prompt (tokens ~ characters / 4)
  - wall-clock minutes per stage from the run logs (GPU shared with other jobs, so these are upper bounds)
"""
import glob
import json
import re
from datetime import datetime

import pandas as pd

from llmanno.prompts import PromptSpec, render


def stage_minutes(log):
    try:
        lines = open(log).read().splitlines()
    except OSError:
        return {}
    ev = []
    for s in lines:
        m = re.match(r"=== (.+?)\s+(\w{3} \w{3}\s+\d+ \d\d:\d\d:\d\d [AP]M) \w+ (\d{4})", s)
        if m:
            ev.append((m.group(1).strip(), datetime.strptime(f"{m.group(2)} {m.group(3)}".replace("  ", " "), "%a %b %d %I:%M:%S %p %Y")))
    return {a: round((tb - ta).total_seconds() / 60, 1) for (a, ta), (_, tb) in zip(ev, ev[1:])}


rows = []
for name, R, logs in (("main search", "results_full12", []), ("extended search (final)", "results_full12_ext", ["ext_log.txt", "ext2_log.txt"])):
    for half, tune, test in (("main", "D1-D6", "D7-D12"), ("swap", "D7-D12", "D1-D6")):
        h = f"{R}/optimize_history_macro_f1_{half}.json"
        b = f"{R}/best_prompt_macro_f1_{half}.json"
        if not (glob.glob(h) and glob.glob(b)):
            continue
        trials = len(json.load(open(h)))
        tune_ids = [f"D{i}" for i in (range(1, 7) if half == "main" else range(7, 13))]
        test_ids = [f"D{i}" for i in (range(7, 13) if half == "main" else range(1, 7))]
        n_tune = sum(len(json.load(open(f"{R}/markers/{d}.json"))["clusters"]) for d in tune_ids)
        spec = PromptSpec(**json.load(open(b)))
        n_test, n_again, chars = 0, 0, []
        for d in test_ids:
            f = f"{R}/annotations/{half}_resolve/optimized_{d}.json"
            if not glob.glob(f):
                continue
            for r in json.load(open(f)):
                n_test += 1
                n_again += "resolved_from" in r
                st = {k: r.get(k) for k in ("pct", "logfc", "neg_markers", "panel") if r.get(k) is not None}
                sy, us = render(spec, r["markers"], **st)
                chars.append(len(sy) + len(us))
        rows.append({"search": name, "half": half, "tuning cohorts": tune, "trials": trials,
                     "tuning clusters": n_tune, "optimization LLM calls (max)": trials * n_tune,
                     "test cohorts": test, "test clusters": n_test, "ask-again calls": n_again,
                     "calls per new cohort (mean)": round((n_test + n_again) / 6, 1),
                     "prompt tokens per call (~)": round(sum(chars) / max(len(chars), 1) / 4)})
t = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print("== LLM calls and prompt size ==")
print(t.to_string(index=False))
for log in ("ext_log.txt", "ext2_log.txt"):
    m = stage_minutes(log)
    if m:
        print(f"\n== wall-clock minutes per stage, {log} (GPU shared with other jobs = upper bound) ==")
        for k, v in m.items():
            print(f"  {k:28s} {v:7.1f}")
t.to_csv("results_full12_ext/cost.csv", index=False)
print("\ntable: results_full12_ext/cost.csv")
