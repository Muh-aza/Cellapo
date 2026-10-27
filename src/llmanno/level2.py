"""L2: subtype-level annotation (slide 7, "L2 ~25 subtypes").

Truth comes from the Mathys-lab high-resolution labels (D3 Mathys 2023, D6 Mathys 2024), mapped to 23
standard subtype names an LLM can know (BICCN / Allen-style subclasses). Answers from the LLM are mapped
to the same 23 names by ordered regular-expression rules.

activate() switches the whole pipeline to L2 in place (class list, class names, standardizer, partial
credit, few-shot examples, an extra instruction), so markers / optimize / test / ablate / analyze run
unchanged. It is called by cli.main() when the config has `level: L2`.
"""
from __future__ import annotations

import re

L2_CLASSES = ["L2/3 IT", "L4/5 IT", "L6 IT", "L5 ET", "L5/6 NP", "L6 CT", "L6b",
              "PVALB", "Chandelier", "SST", "VIP", "LAMP5", "PAX6",
              "Ast", "Oli", "OPC", "Mic", "End", "Per", "SMC", "Fib", "T cell", "CAM"]

L2_NAMES = {
    "L2/3 IT": "L2/3 IT excitatory neuron", "L4/5 IT": "L4/5 IT (RORB) excitatory neuron",
    "L6 IT": "L6 IT excitatory neuron (incl. L5/6 IT Car3)", "L5 ET": "L5 ET (extratelencephalic) excitatory neuron",
    "L5/6 NP": "L5/6 NP (near-projecting) excitatory neuron", "L6 CT": "L6 CT (corticothalamic) excitatory neuron",
    "L6b": "L6b excitatory neuron", "PVALB": "PVALB inhibitory neuron", "Chandelier": "chandelier cell",
    "SST": "SST inhibitory neuron", "VIP": "VIP inhibitory neuron", "LAMP5": "LAMP5 inhibitory neuron",
    "PAX6": "PAX6 inhibitory neuron", "Ast": "astrocyte", "Oli": "oligodendrocyte",
    "OPC": "oligodendrocyte precursor cell", "Mic": "microglia", "End": "endothelial cell", "Per": "pericyte",
    "SMC": "vascular smooth muscle cell", "Fib": "fibroblast / VLMC", "T cell": "T cell",
    "CAM": "perivascular macrophage (CAM)",
}

# parent L1 class, for partial credit and for the ask-again step
L2_PARENT = {**{c: "Exc" for c in ["L2/3 IT", "L4/5 IT", "L6 IT", "L5 ET", "L5/6 NP", "L6 CT", "L6b"]},
             **{c: "Inh" for c in ["PVALB", "Chandelier", "SST", "VIP", "LAMP5", "PAX6"]},
             "Ast": "Ast", "Oli": "Oli", "OPC": "OPC", "Mic": "Mic", "End": "Vasc", "Per": "Vasc",
             "SMC": "Vasc", "Fib": "Vasc", "T cell": "Imm", "CAM": "Imm"}

# exact Mathys high-resolution names -> L2 (names not listed here are not scored)
TRUTH = {
    "Exc L2-3 CBLN2 LINC02306": "L2/3 IT",
    "Exc L3-4 RORB CUX2": "L4/5 IT", "Exc L4-5 RORB IL1RAPL2": "L4/5 IT", "ExcL4-5 RORB GABRG1": "L4/5 IT",
    "Exc L4-5 RORB GABRG1": "L4/5 IT", "Exc L3-5 RORB PLCH1": "L4/5 IT",
    "Exc L5-6 RORB LINC02196": "L6 IT", "Exc L6 THEMIS NFIA": "L6 IT", "Exc L5/6 IT Car3": "L6 IT",
    "Exc L5 ET": "L5 ET", "Exc L5/6 NP": "L5/6 NP", "Exc L6 CT": "L6 CT", "Exc L6b": "L6b",
    "Inh PVALB HTR4": "PVALB", "Inh PVALB SULF1": "PVALB", "Inh L5-6 PVALB STON2": "PVALB",
    "Inh PVALB CA8 (Chandelier)": "Chandelier",
    "Inh L3-5 SST MAFB": "SST", "Inh L5-6 SST TH": "SST", "Inh L6 SST NPY": "SST",
    "Inh VIP CLSTN2": "VIP", "Inh VIP ABI3BP": "VIP", "Inh VIP TSHZ2": "VIP", "Inh VIP THSD7B": "VIP",
    "Inh LAMP5 NRG1 (Rosehip)": "LAMP5", "Inh L1-6 LAMP5 CA13": "LAMP5", "Inh LAMP5 RELN": "LAMP5",
    "Inh L1 PAX6 CA4": "PAX6", "Inh L1-2 PAX6 SCGN": "PAX6", "Inh PAX6 RELN": "PAX6",
    "Oli": "Oli", "Oli OPALIN": "Oli", "Oli RASGRF1": "Oli",
    "OPC": "OPC", "OPC DOCK5": "OPC", "OPC GPC5": "OPC", "OPC CEP112": "OPC",
    "Ast GRM3": "Ast", "Ast DPP10": "Ast", "Ast CHI3L1": "Ast", "Ast DCLK1": "Ast", "Ast LUZP2": "Ast",
    "Mic P2RY12": "Mic", "Mic TPT1": "Mic", "Mic MKI67": "Mic", "Mic DUSP1": "Mic",
    "End": "End", "Per": "Per", "SMC": "SMC", "Fib": "Fib", "Fib FLRT2": "Fib", "Fib SLC4A4": "Fib",
    "T cells": "T cell", "CAMs": "CAM",
}

# free-text answers -> L2; order matters (specific before general)
_RULES = [
    ("Chandelier", r"chandelier|axo-?axonic"),
    ("PVALB", r"pvalb|parvalbumin|basket cell|fast-spiking"),
    ("SST", r"\bsst\b|somatostatin|martinotti"),
    ("VIP", r"\bvip\b|vasoactive"),
    ("LAMP5", r"lamp5|rosehip|neurogliaform"),
    ("PAX6", r"pax6|sncg"),
    ("L6b", r"\bl6b\b|layer 6b|subplate"),
    ("L6 CT", r"l6 ?ct|corticothalamic"),
    ("L5/6 NP", r"near[- ]projecting|\bnp\b"),
    ("L5 ET", r"\bet\b|extratelencephalic|pyramidal tract|\bpt\b|betz"),
    ("L6 IT", r"car3|l6 ?it|l5/6 ?it|layer 6 it|layer 6 intratelencephalic"),
    ("L4/5 IT", r"\bl4|\bl5 ?it|rorb|layer 4|layer 5 it"),
    ("L2/3 IT", r"l2/3|l2-3|layer 2/3|layer 2-3|upper[- ]layer"),
    ("OPC", r"\bopcs?\b|oligodendrocyte precursor|oligodendrocyte progenitor|polydendro"),
    ("Per", r"pericyte"),
    ("SMC", r"smooth muscle|\bsmc\b"),
    ("Fib", r"fibroblast|vlmc|leptomening"),
    ("End", r"endotheli"),
    ("CAM", r"perivascular macrophage|border-associated|\bbam\b|\bcams?\b|macrophage"),
    ("T cell", r"t[- ]cell|t lymphocyte|lymphocyte"),
    ("Mic", r"microglia"),
    ("Ast", r"astro"),
    ("Oli", r"oligodendro"),
]
_GENERIC = [("Exc", r"excit|glutamat|pyramidal"), ("Inh", r"inhibit|gaba|interneuron"), ("Neuron", r"neuron")]


def standardize_l2(label) -> str:
    """One of L2_CLASSES; 'Exc' / 'Inh' / 'Neuron' for class-level answers (unresolved); else 'Unknown'."""
    if label is None:
        return "Unknown"
    raw = str(label).strip()
    if raw in TRUTH:
        return TRUTH[raw]
    s = raw.lower().replace("_", " ")
    if not s or s in {"nan", "none", "unknown", "na"}:
        return "Unknown"
    for cls, pat in _RULES:
        if re.search(pat, s):
            return cls
    for cls, pat in _GENERIC:
        if re.search(pat, s):
            return cls
    return "Unknown"


def partial_credit_l2(pred: str, truth: str) -> float:
    if pred == truth:
        return 1.0
    p = L2_PARENT.get(pred, pred)   # 'Exc' / 'Inh' answers are their own parent
    return 0.5 if p == L2_PARENT.get(truth) else 0.0


L2_FEW_SHOT = [
    (["MBP", "PLP1", "MOG", "ST18", "CNP"], "oligodendrocyte"),
    (["PVALB", "KCNS3", "TAC1", "GAD1", "SCN1A"], "PVALB inhibitory neuron"),
    (["CUX2", "CBLN2", "LAMP5", "SLC17A7", "CAMK2A"], "L2/3 IT excitatory neuron"),
    (["SST", "NPY", "GAD2", "CHODL", "TH"], "SST inhibitory neuron"),
    (["AQP4", "GFAP", "SLC1A2", "ALDH1L1", "GJA1"], "astrocyte"),
]

L2_INSTRUCTION = ("Give the most specific subtype: for excitatory neurons the layer and projection type "
                  "(L2/3 IT, L4/5 IT, L6 IT, L5 ET, L5/6 NP, L6 CT, L6b); for inhibitory neurons the subclass "
                  "(PVALB, chandelier, SST, VIP, LAMP5, PAX6); for other cells the cell type.")

ACTIVE = False


def activate() -> None:
    """Switch the package to L2 in place. Idempotent."""
    global ACTIVE
    if ACTIVE:
        return
    from . import annotate, markers, prompts, scoring, standardize
    standardize.CLASSES[:] = L2_CLASSES
    standardize.standardize = standardize_l2
    standardize.partial_credit = partial_credit_l2
    for mod in (annotate, markers):
        mod.standardize = standardize_l2
    scoring.partial_credit = partial_credit_l2
    prompts.CLASS_NAMES.clear(); prompts.CLASS_NAMES.update(L2_NAMES)
    prompts.ONTOLOGY.clear(); prompts.ONTOLOGY.update(L2_NAMES)
    prompts.FEW_SHOT[:] = L2_FEW_SHOT
    prompts.LEVEL_INSTRUCTION = L2_INSTRUCTION
    annotate.RESOLVE_ASK = ("\n\nYour previous answer was: \"{raw}\". That is not specific enough. Choose exactly one of: "
                            + "; ".join(L2_NAMES.values()) + ". Answer with the subtype name only.")
    ACTIVE = True
