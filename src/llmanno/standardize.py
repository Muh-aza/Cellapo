"""Map free-text cell-type names (LLM answers or dataset labels) to the 8 harmonized L1 classes.

Order matters: more specific patterns are checked first (OPC before Oli, VLMC/pericyte before
endothelial, interneuron before neuron).
"""
from __future__ import annotations

import re

CLASSES = ["Exc", "Inh", "Oli", "OPC", "Ast", "Mic", "End", "VLMC/Per"]

# Parent groups used for ontology partial credit
PARENT = {
    "Exc": "Neuron", "Inh": "Neuron",
    "Oli": "Oligodendroglia", "OPC": "Oligodendroglia",
    "Ast": "Astroglia",
    "Mic": "Immune",
    "End": "Vascular", "VLMC/Per": "Vascular",
}

_RULES: list[tuple[str, str]] = [
    ("OPC", r"\bopcs?\b|oligodendrocyte precursor|oligodendrocyte progenitor|\bpdgfra\b|\bng2\b|polydendro"),
    ("VLMC/Per", r"vlmc|vascular lep|leptomening|pericyte|\bperi?\b|smooth muscle|\bsmc\b|fibroblast|mural"),
    ("End", r"endotheli|\bendo\b|\bend\b|\bec\b|vascular endo|capillary|arterial|venous|blood vessel|^vascular$|vascular niche"),
    ("Mic", r"microglia|\bmic\b|\bmg\b|macrophage|\bpvm\b|\bbam\b|\bdam\b"),
    ("Ast", r"astro|\bast\b|\basc\b|bergmann|radial glia"),
    ("Oli", r"oligodendro|\boli\b|\boligo\b|\bodc\b|myelinating"),
    ("Inh", r"inhibit|interneuron|gaba|\binh\b|\bin\b|\bpvalb\b|\bsst\b|\bvip\b|\blamp5\b|\bsncg\b|chandelier|basket|martinotti"),
    ("Exc", r"excit|glutamat|pyramidal|\bexc\b|\bex\b|\bit\b|\bet\b|\bnp\b|\bl[2-6]|projection neuron|intratelencephalic|cux2|rorb|corticothalamic|near-projecting|extratelencephalic"),
]

# Generic "neuron" with no class -> unresolved (scored as a miss, partial credit to Neuron parent)
_GENERIC_NEURON = re.compile(r"\bneurons?\b|neuronal")


def standardize(label: str | None) -> str:
    """Return one of CLASSES, 'Neuron' (unresolved neuron) or 'Unknown'."""
    if label is None:
        return "Unknown"
    s = str(label).strip().lower().replace("_", " ")
    if not s or s in {"nan", "none", "unknown", "unassigned", "na"}:
        return "Unknown"
    for cls, pat in _RULES:
        if re.search(pat, s):
            return cls
    if _GENERIC_NEURON.search(s):
        return "Neuron"
    return "Unknown"


def partial_credit(pred: str, truth: str) -> float:
    """1 exact, 0.5 same parent (incl. generic 'Neuron' for a neuron), 0 otherwise."""
    if pred == truth:
        return 1.0
    if pred == "Neuron" and PARENT.get(truth) == "Neuron":
        return 0.5
    if PARENT.get(pred) is not None and PARENT.get(pred) == PARENT.get(truth):
        return 0.5
    return 0.0
