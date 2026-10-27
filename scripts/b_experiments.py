"""B1-B3 - test-only variations of the frozen CellAPO prompt on its held-out cohorts (Qwen3-32B, local vLLM).

B1 thinking  : Qwen3's built-in reasoning switched ON (CellTypeAI and our main runs keep it off); <think> text is
               removed before the answer is parsed; max output tokens raised to 4,096.
B2 examples  : worked examples written from textbook markers (CellAPO default) vs real labelled clusters from the
               TUNING cohorts (one per class, highest purity, >= 200 nuclei; labels of tuning cohorts are allowed).
               Both variants are run without the re-query step so that only the examples differ.
B3 sampling  : temperature 0.7, 5 samples per cluster, majority vote (self-consistency); single sample at 0.7 and the
               greedy answer (temperature 0) for comparison; agreement of the 5 samples as an error detector.
  python -u scripts/b_experiments.py [B1 B2 B3]          (default: all three)
Writes results_full12_extpanel/paperstyle/B_experiments.csv; prints a summary.
"""
import dataclasses
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from llmanno.annotate import annotate
from llmanno.cli import _cfg, _client, _load, _split
from llmanno.llm import parse_answer
from llmanno.prompts import CLASS_NAMES, PromptSpec, render
from paperstyle_common import score
from llmanno.standardize import CLASSES
from paperstyle_common import ann_frame, evidence_block, to_class

RUN = [a for a in sys.argv[1:] if a in ("B1", "B2", "B3")] or ["B1", "B2", "B3"]
cfg = _cfg("config/full12_extpanel.yaml")
R = Path("results_full12_extpanel"); OUT = R / "paperstyle"; OUT.mkdir(parents=True, exist_ok=True)
mp, nrep = cfg["optimize"]["min_cluster_purity"], cfg["llm"]["n_repeats"]
THINK = re.compile(r"<think>.*?</think>", re.S)


def strip_think(client):
    orig = client.complete_many
    def wrapped(asks, *a, **k):
        return [THINK.sub("", str(t)).replace("<think>", "").strip() for t in orig(asks, *a, **k)]
    client.complete_many = wrapped
    return client


def stats(row):
    return {k: row[k] for k in ("pct", "logfc", "neg_markers", "panel") if k in row and row[k] is not None}


def direct(df, client, sp, prefix=""):
    asks = []
    for _, r in df.iterrows():
        sy, us = render(sp, r["markers"], **stats(r))
        asks.append((sy, prefix + us, 0))
    ann = ann_frame(df); ann["pred"] = [to_class(parse_answer(THINK.sub("", str(t)))) for t in client.complete_many(asks)]
    return ann


rows, flags = [], []
for half, swap in (("main", False), ("swap", True)):
    tune_ids, test_ids = _split(cfg, swap)
    spec = PromptSpec(**json.loads((R / f"best_prompt_macro_f1_{half}.json").read_text()))
    data = _load(cfg, test_ids)
    if "B2" in RUN:                                   # real examples from the tuning cohorts of this split
        tune = _load(cfg, tune_ids)
        pool = pd.concat([t.assign(_d=d) for d, t in tune.items()], ignore_index=True)
        pool = pool[(pool.purity >= 0.9) & (pool.n_cells >= 200) & pool.truth.isin(CLASSES)]
        ex = pool.sort_values(["purity", "n_cells"], ascending=False).groupby("truth").head(1)
        block = "Worked examples (real labelled clusters from other cohorts):\n" + "\n\n".join(
            f"Example {i + 1}:\n{evidence_block(r, 10)}\nAnswer: {CLASS_NAMES.get(r.truth, r.truth)}" for i, (_, r) in enumerate(ex.iterrows())) + "\n\nNow the cluster to annotate:\n"
        spec0 = dataclasses.replace(spec, few_shot=0)
        print(f"{half}: real examples for {sorted(ex.truth)} (from {sorted(ex._d.unique())})", flush=True)
    for d in test_ids:
        df = data[d]
        base = _client(cfg, test_ids)
        g = annotate(df, base, spec, nrep, resolve=True)
        rows.append({"dataset": d, "half": half, "variant": "CellAPO prompt (greedy, thinking off)", **score(g, mp)})
        if "B1" in RUN:
            c1 = strip_think(_client(cfg, test_ids)); c1.enable_thinking = True; c1.max_tokens = max(int(c1.max_tokens or 0), 4096)
            rows.append({"dataset": d, "half": half, "variant": "B1 thinking on", **score(annotate(df, c1, spec, nrep, resolve=True), mp)})
        if "B2" in RUN:
            rows.append({"dataset": d, "half": half, "variant": "B2 textbook examples (no re-query)", **score(direct(df, base, spec), mp)})
            rows.append({"dataset": d, "half": half, "variant": "B2 real-cluster examples (no re-query)", **score(direct(df, base, spec0, block), mp)})
        if "B3" in RUN:
            c3 = _client(cfg, test_ids); c3.temperature = 0.7
            a3 = annotate(df, c3, spec, 5, resolve=True)
            rows.append({"dataset": d, "half": half, "variant": "B3 vote of 5 samples (T = 0.7)", **score(a3, mp)})
            one = a3.copy(); one["pred"] = [p[0] if isinstance(p, (list, tuple)) and len(p) else q for p, q in zip(a3.get("pred_repeats", a3.pred), a3.pred)]
            rows.append({"dataset": d, "half": half, "variant": "B3 single sample (T = 0.7)", **score(one, mp)})
            s3 = a3[a3.purity >= mp]
            flags += [{"agree": a, "correct": p == t} for a, p, t in zip(s3.get("repeat_agreement", np.nan), s3.pred, s3.truth)]
        print(f"{d} done", flush=True)

T = pd.DataFrame(rows); T.to_csv(OUT / "B_experiments.csv", index=False)
print("\n===== B1-B3: variations of the frozen CellAPO prompt (12 held-out cohorts) =====")
print(T.groupby("variant")[["macro_f1", "accuracy"]].agg(["mean", "std"]).round(3).to_string())
from scipy.stats import wilcoxon
w = T.pivot_table(index="dataset", columns="variant", values="macro_f1")
ref = "CellAPO prompt (greedy, thinking off)"
for v in w.columns:
    if v != ref and ref in w:
        dd = (w[v] - w[ref]).dropna()
        p = wilcoxon(dd).pvalue if (dd != 0).any() and len(dd) >= 5 else float("nan")
        print(f"{v} vs greedy CellAPO: {dd.mean():+.3f}, better {(dd > 0).sum()}/{len(dd)}, worse {(dd < 0).sum()}, P = {p:.3g}")
if "B2 real-cluster examples (no re-query)" in w and "B2 textbook examples (no re-query)" in w:
    dd = (w["B2 real-cluster examples (no re-query)"] - w["B2 textbook examples (no re-query)"]).dropna()
    print(f"B2 real vs textbook examples: {dd.mean():+.3f}, better {(dd > 0).sum()}/{len(dd)}")
if flags:
    F = pd.DataFrame(flags).dropna()
    if F.correct.nunique() == 2:
        from sklearn.metrics import roc_auc_score
        print(f"B3 agreement of 5 samples as error detector: AUROC {roc_auc_score(~F.correct, -F.agree.astype(float)):.3f}; "
              f"accuracy when all 5 agree {F[F.agree >= 0.999].correct.mean():.3f} ({(F.agree >= 0.999).mean():.0%} of clusters)")
print("ALL DONE")
