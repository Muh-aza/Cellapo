"""Panel E — metrics. Cluster-level and cell-weighted versions of each metric."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from .standardize import CLASSES, partial_credit


def score(ann: pd.DataFrame, min_purity: float = 0.6) -> dict:
    """ann: output of annotate(); clusters with purity < min_purity are excluded (reported)."""
    # skip clusters whose own ground truth is unclear (label not one of the 8 classes)
    ok = ann[(ann["purity"] >= min_purity) & ann["truth"].isin(CLASSES)]
    if ok.empty:
        return {"n_clusters": 0}
    y, p, w = ok["truth"].values, ok["pred"].values, ok["n_cells"].values
    present = [c for c in CLASSES if c in set(y)]
    exact = (y == p).astype(float)
    pc = np.array([partial_credit(a, b) for a, b in zip(p, y)])
    return {
        "n_clusters": int(len(ok)),
        "n_mixed_excluded": int((ann["purity"] < min_purity).sum()),
        "n_unclear_truth_excluded": int((~ann["truth"].isin(CLASSES)).sum()),
        "accuracy": float(exact.mean()),
        "accuracy_cell_weighted": float(np.average(exact, weights=w)),
        "macro_f1": float(f1_score(y, p, labels=present, average="macro", zero_division=0)),
        "partial_credit": float(pc.mean()),
        "repeat_agreement": float(ok["repeat_agreement"].mean()),
        "unknown_rate": float(np.isin(p, ["Unknown", "Neuron"]).mean()),
    }


def per_class(ann: pd.DataFrame, min_purity: float = 0.6) -> pd.DataFrame:
    ok = ann[(ann["purity"] >= min_purity) & ann["truth"].isin(CLASSES)]
    return (ok.assign(correct=ok["truth"] == ok["pred"])
              .groupby("truth").agg(n_clusters=("correct", "size"), accuracy=("correct", "mean"))
              .reset_index())
