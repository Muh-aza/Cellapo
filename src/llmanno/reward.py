"""Label-free reward: scores a prompt without reading any ground-truth label.

  A  cross-cohort agreement  clusters matched across cohorts by marker profile -> same label
  D  distinctness            clearly different clusters -> different labels (blocks "everything
                             is a neuron" prompts, which would otherwise get A = 1)
  R  repeat stability        same prompt, n runs -> same label
  P  paraphrase stability    reworded prompt + shuffled marker order -> same label

Cluster matching uses only the marker sets (data), never labels and never the LLM, so it is
computed once and shared by every prompt.

Reward = mean(A, D, R, P) with equal weights fixed in advance.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import pandas as pd

UNRESOLVED = {"Unknown", "Neuron"}


def _jaccard_matrix(a: list[list[str]], b: list[list[str]], k: int) -> np.ndarray:
    sa = [set(x[:k]) for x in a]
    sb = [set(x[:k]) for x in b]
    J = np.zeros((len(sa), len(sb)))
    for i, x in enumerate(sa):
        for j, y in enumerate(sb):
            u = len(x | y)
            J[i, j] = len(x & y) / u if u else 0.0
    return J


@dataclass
class ClusterPairs:
    """Matched and clearly-different cluster pairs: lists of ((dataset, idx), (dataset, idx))."""
    matched: list = field(default_factory=list)
    different: list = field(default_factory=list)

    def summary(self) -> dict:
        return {"n_matched": len(self.matched), "n_different": len(self.different)}


def build_pairs(clusters: dict[str, pd.DataFrame], k: int = 20, match_min: float = 0.2,
                diff_max: float = 0.02, max_different: int = 20000, seed: int = 0) -> ClusterPairs:
    """Matched = mutual nearest neighbours across two cohorts with Jaccard >= match_min.
    Different = any two clusters (within or across cohorts) with Jaccard <= diff_max."""
    pairs = ClusterPairs()
    ids = list(clusters)
    mk = {d: clusters[d]["markers"].tolist() for d in ids}
    for d1, d2 in combinations(ids, 2):
        J = _jaccard_matrix(mk[d1], mk[d2], k)
        if J.size == 0:
            continue
        best12, best21 = J.argmax(1), J.argmax(0)
        for i, j in enumerate(best12):
            if best21[j] == i and J[i, j] >= match_min:
                pairs.matched.append(((d1, i), (d2, int(j))))
        for i, j in zip(*np.where(J <= diff_max)):
            pairs.different.append(((d1, int(i)), (d2, int(j))))
    for d in ids:
        J = _jaccard_matrix(mk[d], mk[d], k)
        for i, j in zip(*np.where(np.triu(J <= diff_max, 1))):
            pairs.different.append(((d, int(i)), (d, int(j))))
    if len(pairs.different) > max_different:
        rng = np.random.default_rng(seed)
        keep = rng.choice(len(pairs.different), max_different, replace=False)
        pairs.different = [pairs.different[i] for i in sorted(keep)]
    return pairs


def label_free_reward(ann: dict[str, pd.DataFrame], pairs: ClusterPairs) -> dict:
    """ann: dataset -> output of annotate(..., n_paraphrases>=1). Reads only predictions."""
    pred = {d: a["pred"].tolist() for d, a in ann.items()}

    def lab(x):
        return pred[x[0]][x[1]]

    agree = [lab(a) == lab(b) and lab(a) not in UNRESOLVED for a, b in pairs.matched]
    distinct = [lab(a) != lab(b) for a, b in pairs.different]
    rep = np.concatenate([a["repeat_agreement"].to_numpy() for a in ann.values()])
    para = []
    for a in ann.values():
        if "pred_paraphrases" in a:
            for p, ps in zip(a["pred"], a["pred_paraphrases"]):
                para.extend(q == p for q in ps)

    A = float(np.mean(agree)) if agree else np.nan
    D = float(np.mean(distinct)) if distinct else np.nan
    R = float(np.mean(rep))
    P = float(np.mean(para)) if para else np.nan
    terms = [t for t in (A, D, R, P) if not np.isnan(t)]
    return {"reward": float(np.mean(terms)), "A_agreement": A, "D_distinctness": D,
            "R_repeat": R, "P_paraphrase": P}
