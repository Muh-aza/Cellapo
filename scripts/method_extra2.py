"""Three more test-only analyses of the optimized prompt (final search space, Qwen3-32B, held-out cohorts).

  P. Wording robustness  - the instruction reworded (2 paraphrases, also re-ordering the marker list) for the
                           default and the optimized prompt; does performance depend on exact wording?
  T. Sampling robustness - temperature 0.7, 5 samples per cluster: mean single-sample score, majority vote
                           (self-consistency) and agreement between samples, against temperature 0.
  K. Confidence          - the optimized prompt asked for a 0-1 confidence (JSON + confidence format):
                           are low-confidence answers the wrong ones? AUROC and error capture by a threshold.
No constrained re-query here (the same for every condition), so absolute values are slightly lower than in
the test stage. Never changes the tuning; reference labels only for scoring.

  python -u scripts/method_extra2.py [config]     default config/full12_extpanel.yaml (Qwen3-32B served)
Writes <out>/method_{wording,sampling,confidence}.csv
"""
import copy
import json
import re
import sys
from collections import Counter

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from llmanno.cli import _cfg, _client, _load, _out, _split
from llmanno.llm import parse_answer
from llmanno.prompts import PromptSpec, render
from llmanno.scoring import score
from llmanno.standardize import CLASSES, standardize

cfg = _cfg(sys.argv[1] if len(sys.argv) > 1 else "config/full12_extpanel.yaml")
out = _out(cfg)
mp = cfg["optimize"]["min_cluster_purity"]
cfg_hot = copy.deepcopy(cfg); cfg_hot["llm"]["temperature"] = 0.7


def st(r):
    return {k: getattr(r, k) for k in ("pct", "logfc", "neg_markers", "panel") if hasattr(r, k)}


def ask(df, client, spec, variant=0, repeats=(0,)):
    """Return raw texts [cluster][repeat]."""
    recs = list(df.itertuples(index=False))
    jobs = [(*render(spec, r.markers, variant=variant, **st(r)), k) for r in recs for k in repeats]
    texts = client.complete_many(jobs)
    n = len(repeats)
    return [texts[i * n:(i + 1) * n] for i in range(len(recs))]


def scored(df, preds):
    a = df.copy(); a["pred"] = preds; a["repeat_agreement"] = 1.0
    return score(a, mp)


W, T, K = [], [], []
for half, swap in (("main", False), ("swap", True)):
    _, test_ids = _split(cfg, swap)
    opt = PromptSpec(**json.loads((out / f"best_prompt_macro_f1_{half}.json").read_text()))
    cold, hot = _client(cfg, test_ids), _client(cfg_hot, test_ids)
    data = _load(cfg, test_ids)
    for d in test_ids:
        df = data[d].reset_index(drop=True)
        # P. wording
        for label, spec in (("default", PromptSpec()), ("optimized", opt)):
            for v in (0, 1, 2):
                preds = [standardize(parse_answer(t[0])) for t in ask(df, cold, spec, variant=v)]
                s = scored(df, preds)
                W.append({"dataset": d, "half": half, "prompt": label, "wording": "original" if v == 0 else f"paraphrase {v}",
                          "macro_f1": s["macro_f1"], "accuracy": s["accuracy"]})
        # T. sampling at temperature 0.7, 5 samples
        texts = ask(df, hot, opt, repeats=(0, 1, 2, 3, 4))
        samp = [[standardize(parse_answer(x)) for x in t] for t in texts]
        single = [scored(df, [s[k] for s in samp])["macro_f1"] for k in range(5)]
        vote = [Counter(s).most_common(1)[0][0] for s in samp]
        agree = float(np.mean([Counter(s).most_common(1)[0][1] / 5 for s in samp]))
        t0 = scored(df, [standardize(parse_answer(t[0])) for t in ask(df, cold, opt)])["macro_f1"]
        T.append({"dataset": d, "half": half, "temp0": t0, "temp07_single_mean": float(np.mean(single)),
                  "temp07_single_min": float(np.min(single)), "temp07_majority5": scored(df, vote)["macro_f1"],
                  "sample_agreement": agree})
        # K. confidence
        spec_c = PromptSpec(**{**opt.__dict__, "fmt": "json_conf"})
        for r, t in zip(df.itertuples(index=False), ask(df, cold, spec_c)):
            m = re.search(r'"confidence"\s*:\s*"?([0-9.]+)', t[0] or "")
            K.append({"dataset": d, "half": half, "cluster": r.cluster, "truth": r.truth, "purity": r.purity,
                      "pred": standardize(parse_answer(t[0])), "confidence": float(m.group(1)) if m else np.nan,
                      "opt_fmt_was": opt.fmt})
        print(f"{half} {d}: wording/sampling/confidence done", flush=True)

pd.set_option("display.width", 200)
W = pd.DataFrame(W); W.to_csv(out / "method_wording.csv", index=False)
T = pd.DataFrame(T); T.to_csv(out / "method_sampling.csv", index=False)
K = pd.DataFrame(K); K.to_csv(out / "method_confidence.csv", index=False)
print("\n===== P. Wording robustness, mean macro-F1 (12 held-out cohorts, no re-query) =====")
print(W.pivot_table(index="wording", columns="prompt", values="macro_f1").round(3).to_string())
print("\n===== T. Sampling robustness, optimized prompt, mean macro-F1 =====")
print(T[["temp0", "temp07_single_mean", "temp07_single_min", "temp07_majority5", "sample_agreement"]].mean().round(3).to_string())
print("\n===== K. Confidence of the optimized prompt (JSON + confidence) =====")
k = K[(K.purity >= mp) & K.truth.isin(CLASSES) & K.confidence.notna()].copy()
k["correct"] = k.pred == k.truth
print(f"clusters with a confidence: {len(k)} of {len((K.purity >= mp) & K.truth.isin(CLASSES))}; "
      f"optimized prompt's own format: {', '.join(sorted(K.opt_fmt_was.unique()))}")
if k.correct.nunique() == 2:
    u = mannwhitneyu(k.loc[k.correct, "confidence"], k.loc[~k.correct, "confidence"])
    auc = u.statistic / (k.correct.sum() * (~k.correct).sum())
    print(f"accuracy {k.correct.mean():.3f}; mean confidence correct {k.loc[k.correct, 'confidence'].mean():.2f} vs "
          f"wrong {k.loc[~k.correct, 'confidence'].mean():.2f}; AUROC {auc:.2f} (P = {u.pvalue:.1e})")
    for th in (0.7, 0.8, 0.9):
        f = k.confidence < th
        print(f"  flag confidence < {th}: {f.mean():.1%} of clusters flagged, {(f & ~k.correct).sum()}/{(~k.correct).sum()} "
              f"errors caught; accuracy of the rest {k.loc[~f, 'correct'].mean():.3f}")
print("\nconfidence distribution:", k.confidence.round(1).value_counts().sort_index().to_dict())
print("usage:", cold.usage, hot.usage)
