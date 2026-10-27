"""Prompt search space — 9 categories the optimizer can change.

 1 instruction   role & instruction
 2 n_markers     marker evidence (top-N ranked genes)
 3 expr_stats    expression statistics: % expressing, log fold-change, negative markers   (NEW)
 4 context       biological context
 5 label_set     open / 8 fixed classes / Cell Ontology terms
 6 reasoning     direct / chain-of-thought / hierarchical (class -> subtype)              (NEW)
 7 few_shot      0 / 1 / 3 hand-written canonical examples
 8 self_check    none / verify against markers / give an alternative                      (NEW)
 9 fmt           text / JSON / JSON + confidence

Few-shot examples are hand-written canonical markers, never taken from any cohort: this avoids
label leakage and keeps optimized prompts free of controlled-access derived data (NIH
NOT-OD-25-081), so they can be published.
"""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass

from .standardize import CLASSES

SEARCH_SPACE = {
    "instruction": ["plain", "expert", "stepwise"],
    "n_markers": [5, 10, 20],
    "expr_stats": ["none", "pct", "pct_logfc", "pct_logfc_neg"],
    "context": ["none", "tissue", "tissue_disease", "tissue_tech"],
    "label_set": ["open", "closed", "ontology"],
    "reasoning": ["direct", "cot", "hierarchical"],
    "few_shot": [0, 1, 3],
    "self_check": ["none", "verify", "alternative"],
    "fmt": ["text", "json", "json_conf"],
}

INSTRUCTIONS = {
    "plain": "Identify the cell type of this cluster from its marker genes.",
    "expert": ("You are an expert in human brain single-nucleus transcriptomics. "
               "Identify the cell type of this cluster from its top differentially expressed genes."),
    "stepwise": ("You are an expert in human brain single-nucleus transcriptomics. First note which "
                 "markers are canonical for major brain cell classes, then weigh them, then give the "
                 "single most likely cell type for this cluster."),
}

# Reworded instructions with the same meaning (used for the optional paraphrase-stability analysis)
PARAPHRASES = {
    "plain": ["Which cell type does this cluster represent, based on its marker genes?",
              "Name the cell type of this cluster using the marker genes below."],
    "expert": [("As a specialist in human brain snRNA-seq, determine which cell type this cluster is, "
                "using its top differentially expressed genes."),
               ("You have deep expertise in single-nucleus transcriptomics of the human brain. "
                "From the ranked marker genes, name this cluster's cell type.")],
    "stepwise": [("As a human brain snRNA-seq specialist: list which markers are canonical for major "
                  "brain cell classes, weigh the evidence, then name the single most likely cell type."),
                 ("Work through it: identify canonical brain cell-class markers among these genes, "
                  "compare the candidates, and give the one most likely cell type.")],
}

CONTEXTS = {
    "none": "",
    "tissue": "Tissue: human prefrontal cortex, single-nucleus RNA-seq.",
    "tissue_disease": ("Tissue: human prefrontal cortex, single-nucleus RNA-seq, aged donors with and "
                       "without Alzheimer's disease. Disease-associated states (e.g. reactive "
                       "astrocytes, disease-associated microglia) may be present."),
    "tissue_tech": ("Tissue: human prefrontal cortex. Technology: single-nucleus RNA-seq (10x), so "
                    "nuclear transcripts dominate and some cytoplasmic markers may be weak."),
}

CLASS_NAMES = {
    "Exc": "excitatory neuron", "Inh": "inhibitory neuron", "Oli": "oligodendrocyte",
    "OPC": "oligodendrocyte precursor cell", "Ast": "astrocyte", "Mic": "microglia",
    "End": "endothelial cell", "VLMC/Per": "VLMC / pericyte",
}
ONTOLOGY = {
    "Exc": "glutamatergic neuron (CL:0000679)", "Inh": "GABAergic neuron (CL:0000617)",
    "Oli": "oligodendrocyte (CL:0000128)", "OPC": "oligodendrocyte precursor cell (CL:0002453)",
    "Ast": "astrocyte (CL:0000127)", "Mic": "microglial cell (CL:0000129)",
    "End": "endothelial cell (CL:0000115)", "VLMC/Per": "pericyte or vascular leptomeningeal cell (CL:0000669)",
}

LEVEL_INSTRUCTION = ""   # set by level2.activate() for subtype-level (L2) annotation
UNIT = "nuclei"           # "cells" for single-cell data (lung.activate)

REASONING = {
    "direct": "",
    "cot": "Think step by step about which markers support each candidate before answering.",
    "hierarchical": ("First decide the major class (neuron, glia, vascular, immune), then the specific "
                     "cell type within it."),
}
SELF_CHECK = {
    "none": "",
    "verify": "Before answering, check that at least two canonical markers of your answer are present.",
    "alternative": "Also name the most likely alternative cell type.",
}

# Hand-written canonical examples (not from any dataset)
FEW_SHOT = [
    (["MBP", "PLP1", "MOG", "ST18", "CNP"], "oligodendrocyte"),
    (["GAD1", "GAD2", "PVALB", "SST", "VIP"], "inhibitory neuron"),
    (["AQP4", "GFAP", "SLC1A2", "ALDH1L1", "GJA1"], "astrocyte"),
    # 4th/5th examples (used only by few_shot=5): the next two most abundant cortical classes
    (["SLC17A7", "SATB2", "CAMK2A", "NRGN", "RORB"], "excitatory neuron"),
    (["CSF1R", "P2RY12", "CX3CR1", "C3", "PTPRC"], "microglia"),
]


def space(override: dict | None = None) -> dict:
    """Search space for one run: SEARCH_SPACE with per-config overrides, e.g.
    optimize.search_space: {n_markers: [5, 10, 20, 30, 50], few_shot: [0, 1, 3, 5]}"""
    sp = dict(SEARCH_SPACE)
    for k, v in (override or {}).items():
        if k not in sp and k not in PromptSpec.__dataclass_fields__:
            raise KeyError(f"unknown prompt category {k}")
        sp[k] = list(v)
    return sp


@dataclass(frozen=True)
class PromptSpec:
    instruction: str = "expert"
    n_markers: int = 10
    expr_stats: str = "none"
    context: str = "tissue"
    label_set: str = "open"
    reasoning: str = "direct"
    few_shot: int = 0
    self_check: str = "none"
    fmt: str = "json"
    panel: str = "none"   # "canonical": show % expressing for a fixed textbook marker panel (extra category)

    def key(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)


def _marker_line(spec: PromptSpec, markers, pct=None, logfc=None) -> str:
    n = spec.n_markers
    if spec.expr_stats == "none" or pct is None:
        return ", ".join(markers[:n])
    items = []
    for i, g in enumerate(markers[:n]):
        s = f"{g} ({round(100 * pct[i])}%"
        if spec.expr_stats in ("pct_logfc", "pct_logfc_neg") and logfc is not None:
            s += f", logFC {logfc[i]:.1f}"
        items.append(s + ")")
    return ", ".join(items)


def render(spec: PromptSpec, markers: list[str], variant: int = 0, pct=None, logfc=None,
           neg_markers=None, panel=None) -> tuple[str, str]:
    """Return (system, user) messages for one cluster.

    variant>=1 rewords the instruction and shuffles the marker order (paraphrase analysis).
    """
    if variant:
        instr = PARAPHRASES[spec.instruction][(variant - 1) % len(PARAPHRASES[spec.instruction])]
        order = list(range(min(spec.n_markers, len(markers))))
        random.Random(f"{variant}|{','.join(markers[:spec.n_markers])}").shuffle(order)
        markers = [markers[i] for i in order]
        pct = [pct[i] for i in order] if pct is not None else None
        logfc = [logfc[i] for i in order] if logfc is not None else None
    else:
        instr = INSTRUCTIONS[spec.instruction]

    system_parts = [instr]
    for part in (LEVEL_INSTRUCTION, CONTEXTS[spec.context], REASONING[spec.reasoning], SELF_CHECK[spec.self_check]):
        if part:
            system_parts.append(part)
    if spec.label_set == "closed":
        system_parts.append("Choose exactly one of: " + "; ".join(CLASS_NAMES[c] for c in CLASSES) + ".")
    elif spec.label_set == "ontology":
        system_parts.append("Choose exactly one Cell Ontology term: " + "; ".join(ONTOLOGY[c] for c in CLASSES) + ".")
    if spec.fmt == "json":
        system_parts.append('Answer only with JSON: {"cell_type": "<specific cell type>", '
                            '"subtype": "<finer subtype, or null>"}.')
    elif spec.fmt == "json_conf":
        system_parts.append('Answer only with JSON: {"cell_type": "<specific cell type>", '
                            '"subtype": "<finer subtype, or null>", "confidence": <0-1>, '
                            '"alternative": "<second most likely cell type>"}.')
    else:
        system_parts.append("Give the cell type name on the last line.")

    user_parts = []
    for genes, label in FEW_SHOT[: spec.few_shot]:
        ans = json.dumps({"cell_type": label, "subtype": None}) if spec.fmt.startswith("json") else label
        user_parts.append(f"Example markers: {', '.join(genes)}\nExample answer: {ans}")
    if spec.panel == "canonical" and panel:
        user_parts.append(f"Canonical marker panel (% of {UNIT} expressing): "
                          + ", ".join(f"{g} {round(100 * v)}%" for g, v in panel.items()))
    if spec.expr_stats == "pct_logfc_neg" and neg_markers:
        user_parts.append(f"Not expressed (depleted): {', '.join(neg_markers)}")
    label = "Markers" if variant else "Markers (ranked)"
    user_parts.append(f"{label}: {_marker_line(spec, markers, pct, logfc)}")
    return "\n".join(system_parts), "\n\n".join(user_parts)


# Hand-written baseline in the style of GPTCelltype (Hou & Ji, Nat Methods 2024)
BASELINE_USER = ("Identify cell types of human prefrontal cortex cells using the following markers. "
                 "Only provide the cell type name.\n{markers}")


def render_baseline(markers: list[str], n_markers: int = 10) -> tuple[str, str]:
    return "", BASELINE_USER.format(markers=", ".join(markers[:n_markers]))
