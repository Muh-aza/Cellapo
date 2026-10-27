"""Annotate every cluster of a dataset with one prompt.

n_repeats calls per cluster (majority vote) and, optionally, n_paraphrases reworded calls per
cluster for the paraphrase-stability term of the label-free reward.
"""
from __future__ import annotations

from collections import Counter
from typing import Callable

import pandas as pd

from .llm import LLMClient, parse_answer
from .prompts import PromptSpec, render, render_baseline
from .standardize import CLASSES, standardize


def _stats(rec) -> dict:
    """Optional per-marker statistics saved by the markers stage (absent in old marker files)."""
    d = rec._asdict()
    return {k: d.get(k) for k in ("pct", "logfc", "neg_markers", "panel") if d.get(k) is not None}


RESOLVE_ASK = ("\n\nYour previous answer was: \"{raw}\". That is not specific enough. Choose exactly one of: "
               "excitatory neuron; inhibitory neuron; oligodendrocyte; oligodendrocyte precursor cell; astrocyte; "
               "microglia; endothelial cell; VLMC / pericyte. Answer with the cell type name only.")


def annotate(clusters: pd.DataFrame, client: LLMClient, spec: PromptSpec | None = None,
             n_repeats: int = 3, renderer: Callable | None = None, n_paraphrases: int = 0,
             resolve: bool = False) -> pd.DataFrame:
    """spec=None -> hand-written baseline prompt.
    resolve=True: when the answer is not one of the 8 classes (generic "neuron", "glia", empty or
    unparseable), ask once more with the same prompt plus a request to choose one of the 8 classes.
    Label-free (never looks at the truth) and applied identically to every prompt."""
    recs = list(clusters.itertuples(index=False))
    prompts = []
    for rec in recs:
        if renderer is not None:
            prompts.append(renderer(rec.markers))
        elif spec is None:
            prompts.append(render_baseline(rec.markers))
        else:
            prompts.append(render(spec, rec.markers, **_stats(rec)))
    jobs = [(sy, us, r) for sy, us in prompts for r in range(n_repeats)]
    if n_paraphrases and spec is not None:
        jobs += [(*render(spec, rec.markers, variant=v, **_stats(rec)), 0)
                 for rec in recs for v in range(1, n_paraphrases + 1)]
    texts = client.complete_many(jobs)
    main, para = texts[: len(recs) * n_repeats], texts[len(recs) * n_repeats:]
    out = []
    for i, rec in enumerate(recs):
        raw = [parse_answer(t) for t in main[i * n_repeats:(i + 1) * n_repeats]]
        std = [standardize(x) for x in raw]
        top, n_top = Counter(std).most_common(1)[0]
        row = {**rec._asdict(), "raw_answers": raw, "pred_repeats": std,
               "pred": top, "repeat_agreement": n_top / n_repeats}
        if n_paraphrases and spec is not None:
            row["pred_paraphrases"] = [standardize(parse_answer(t))
                                       for t in para[i * n_paraphrases:(i + 1) * n_paraphrases]]
        out.append(row)
    if resolve:
        todo = [i for i, r in enumerate(out) if r["pred"] not in CLASSES]   # e.g. "neuron", empty, or (L2) only "excitatory neuron"
        if todo:
            import llmanno.annotate as _me   # RESOLVE_ASK may be switched to the L2 list by level2.activate()
            asks = [(prompts[i][0], prompts[i][1] + _me.RESOLVE_ASK.format(raw=str(out[i]["raw_answers"][0])[:80].replace('"', "'")), 0)
                    for i in todo]
            for i, t in zip(todo, client.complete_many(asks)):
                new = standardize(parse_answer(t))
                out[i]["resolved_from"] = out[i]["pred"]
                out[i]["resolved_answer"] = parse_answer(t)
                if new in CLASSES:
                    out[i]["pred"] = new
    return pd.DataFrame(out)
