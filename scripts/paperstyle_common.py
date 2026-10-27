"""Shared helpers for the paper-style experiments E3-E7 (no project settings changed)."""
import json
import re

import numpy as np
import pandas as pd

from llmanno.standardize import CLASSES, standardize

EXTRA = {"glutamatergic neurons": "Exc", "glutamatergic neuron": "Exc", "excitatory neurons": "Exc", "excitatory neuron": "Exc",
         "gabaergic neurons": "Inh", "gabaergic neuron": "Inh", "inhibitory neurons": "Inh", "inhibitory neuron": "Inh",
         "oligodendrocytes": "Oli", "oligodendrocyte": "Oli", "oligodendrocyte precursor cells": "OPC",
         "oligodendrocyte precursor cell": "OPC", "astrocytes": "Ast", "astrocyte": "Ast", "microglial cells": "Mic",
         "microglial cell": "Mic", "microglia": "Mic", "endothelial cells": "End", "endothelial cell": "End",
         "pericytes": "VLMC/Per", "pericyte": "VLMC/Per"}


def to_class(raw):
    s = re.sub(r"[\"'`]", "", str(raw)).strip().lower().rstrip(".")
    if s in EXTRA:
        return EXTRA[s]
    c = standardize(raw)
    return c if c in CLASSES else "Unknown"


def json_value(text, key=None):
    t = re.sub(r"```(json)?", "", str(text)).strip()
    a, b = t.find("{"), t.rfind("}")
    if a == -1 or b == -1:
        return t.splitlines()[0] if t else ""
    try:
        js = json.loads(re.sub(r",\s*}", "}", t[a:b + 1]))
        v = js.get(str(key), next(iter(js.values()), "")) if key is not None else next(iter(js.values()), "")
        return v if isinstance(v, str) else str(v)
    except Exception:
        return t[a:b + 1]


def pct100(v):
    try:
        v = float(v)
    except Exception:
        return None
    return v * 100 if v <= 1.0 else v


def panel_items(p):
    """the canonical-panel field as a list of (gene, % expressing)."""
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return []
    if isinstance(p, dict):
        return [(g, pct100(v)) for g, v in p.items()]
    if isinstance(p, (list, tuple)):
        out = []
        for x in p:
            if isinstance(x, (list, tuple)) and len(x) >= 2:
                out.append((x[0], pct100(x[1])))
            elif isinstance(x, dict):
                g = x.get("gene") or x.get("name"); v = x.get("pct", x.get("value"))
                out.append((g, pct100(v)))
        return out
    return []


def evidence_block(row, n=30):
    """CellAPO-style marker evidence as plain text: ranked markers with % expressing and log2 FC, depleted genes, panel."""
    m = list(row["markers"])[:n]
    pc = list(row.get("pct", [None] * len(m)) or [None] * len(m))[:n]
    lf = list(row.get("logfc", [None] * len(m)) or [None] * len(m))[:n]
    lines = ["Ranked marker genes (gene: % of the cluster's nuclei expressing it, log2 fold change vs other clusters):"]
    for i, g in enumerate(m):
        p_, l_ = pct100(pc[i]) if i < len(pc) else None, lf[i] if i < len(lf) else None
        s = f"{i + 1}. {g}"
        if p_ is not None:
            s += f": {p_:.0f}%"
        if l_ is not None:
            try:
                s += f", log2FC {float(l_):.2f}"
            except Exception:
                pass
        lines.append(s)
    neg = row.get("neg_markers")
    if isinstance(neg, (list, tuple)) and len(neg):
        lines.append("Depleted genes (lower than in other clusters): " + ", ".join(map(str, neg)))
    pan = panel_items(row.get("panel"))
    if pan:
        lines.append("Canonical panel (% of nuclei expressing): " + "; ".join(f"{g} {v:.0f}%" for g, v in pan if v is not None))
    return "\n".join(lines)


def ann_frame(df):
    return df[[c for c in ("cluster", "n_cells", "truth", "purity") if c in df.columns]].copy()


from llmanno.scoring import score as _score


def score(ann, mp):
    """llmanno score() needs repeat_agreement; single-answer variants have none, so use 1.0."""
    if "repeat_agreement" not in ann.columns:
        ann = ann.assign(repeat_agreement=1.0)
    return _score(ann, mp)
