"""L3: glial cell states (microglia and astrocyte states relevant to Alzheimer's disease).

Only D3 (Mathys 2023) and D6 (Mathys 2024) carry state-level labels. Truth = their high-resolution
microglia / astrocyte labels mapped to 5 states an LLM can know from the literature:
  Mic P2RY12                      -> homeostatic microglia
  Mic MKI67                       -> proliferating microglia
  Mic DUSP1                       -> activated / stress-response microglia (immediate-early genes)
  Ast CHI3L1                      -> reactive astrocyte
  Ast GRM3/DPP10/DCLK1/LUZP2      -> non-reactive (homeostatic) astrocyte
  Mic TPT1                        -> kept in the clustering, not scored (no literature state name)
Only microglia and astrocyte nuclei are clustered (config obs_filter). Tune on D3, test on D6, then swap.

activate() switches the pipeline to L3 in place, exactly like level2.activate(); called by cli.main()
when the config has `level: L3`.
"""
from __future__ import annotations

import re

L3_CLASSES = ["Mic homeo", "Mic prolif", "Mic stress", "Ast reactive", "Ast homeo"]

L3_NAMES = {
    "Mic homeo": "homeostatic microglia",
    "Mic prolif": "proliferating microglia",
    "Mic stress": "activated / stress-response microglia",
    "Ast reactive": "reactive astrocyte",
    "Ast homeo": "homeostatic (non-reactive) astrocyte",
}

L3_PARENT = {"Mic homeo": "Mic", "Mic prolif": "Mic", "Mic stress": "Mic", "Ast reactive": "Ast", "Ast homeo": "Ast"}

TRUTH = {
    "Mic P2RY12": "Mic homeo", "Mic MKI67": "Mic prolif", "Mic DUSP1": "Mic stress",
    "Ast CHI3L1": "Ast reactive",
    "Ast GRM3": "Ast homeo", "Ast DPP10": "Ast homeo", "Ast DCLK1": "Ast homeo", "Ast LUZP2": "Ast homeo",
    "Mic TPT1": "Unscored",
}
OBS_LABELS = list(TRUTH)   # the nuclei that are clustered

_MIC = r"microglia|\bmic\b|macrophage"
_AST = r"astro|\bast\b"
_PROLIF = r"prolif|cycling|mitotic|dividing|mki67|top2a"
_ACT = (r"reactive|activat|inflammat|disease[- ]associated|\bdam\b|\bdaa\b|\ba1\b|chi3l1|stress|immediate[- ]early"
        r"|\bieg|heat[- ]shock|dusp1|\bfos\b|interferon")
_HOMEO = r"homeostatic|resting|surveill|quiescent|non[- ]?reactive|protoplasmic|fibrous|p2ry12|grm3|baseline"


def standardize_l3(label) -> str:
    """One of L3_CLASSES; 'Mic' / 'Ast' for a cell type without a state (unresolved); else 'Unknown'."""
    if label is None:
        return "Unknown"
    raw = str(label).strip()
    if raw in TRUTH:
        return TRUTH[raw]
    s = raw.lower().replace("_", " ")
    if not s or s in {"nan", "none", "unknown", "na"}:
        return "Unknown"
    if re.search(_MIC, s):
        if re.search(_PROLIF, s):
            return "Mic prolif"
        if re.search(r"non[- ]?reactive|non[- ]?activated", s) or re.search(_HOMEO, s):
            return "Mic homeo"
        if re.search(_ACT, s):
            return "Mic stress"
        return "Mic"
    if re.search(_AST, s):
        if re.search(r"non[- ]?reactive", s) or re.search(_HOMEO, s):
            return "Ast homeo"
        if re.search(_ACT, s):
            return "Ast reactive"
        return "Ast"
    return "Unknown"


def partial_credit_l3(pred: str, truth: str) -> float:
    if pred == truth:
        return 1.0
    return 0.5 if L3_PARENT.get(pred, pred) == L3_PARENT.get(truth) else 0.0


# textbook marker sets (literature, not taken from any cohort)
L3_FEW_SHOT = [
    (["P2RY12", "CX3CR1", "TMEM119", "SELPLG", "CSF1R"], "homeostatic microglia"),
    (["GFAP", "CHI3L1", "SERPINA3", "VIM", "CD44"], "reactive astrocyte"),
    (["MKI67", "TOP2A", "CENPF", "CSF1R", "C1QB"], "proliferating microglia"),
    (["SLC1A2", "GRM3", "AQP4", "GJA1", "ALDH1L1"], "homeostatic (non-reactive) astrocyte"),
    (["FOS", "JUN", "DUSP1", "HSPA1A", "CSF1R"], "activated / stress-response microglia"),
]

L3_INSTRUCTION = ("All clusters are microglia or astrocytes. Give the cell type AND its state: for microglia "
                  "homeostatic, proliferating, or activated/stress-response; for astrocytes reactive or "
                  "homeostatic (non-reactive).")

L3_PANEL = ["P2RY12", "CX3CR1", "TMEM119", "MKI67", "TOP2A", "DUSP1", "FOS", "HSPA1A", "SPP1", "APOE",
            "AQP4", "GFAP", "CHI3L1", "SERPINA3", "VIM", "GRM3", "SLC1A2"]

ACTIVE = False


def activate() -> None:
    """Switch the package to L3 in place. Idempotent."""
    global ACTIVE
    if ACTIVE:
        return
    from . import annotate, markers, prompts, scoring, standardize
    standardize.CLASSES[:] = L3_CLASSES
    standardize.standardize = standardize_l3
    standardize.partial_credit = partial_credit_l3
    for mod in (annotate, markers):
        mod.standardize = standardize_l3
    scoring.partial_credit = partial_credit_l3
    prompts.CLASS_NAMES.clear(); prompts.CLASS_NAMES.update(L3_NAMES)
    prompts.ONTOLOGY.clear(); prompts.ONTOLOGY.update(L3_NAMES)
    prompts.FEW_SHOT[:] = L3_FEW_SHOT
    prompts.LEVEL_INSTRUCTION = L3_INSTRUCTION
    annotate.RESOLVE_ASK = ("\n\nYour previous answer was: \"{raw}\". That does not give the cell state. Choose exactly one of: "
                            + "; ".join(L3_NAMES.values()) + ". Answer with the state name only.")
    ACTIVE = True
