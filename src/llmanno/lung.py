"""Second tissue: human lung (HLCA core, public, CELLxGENE). 14 classes an LLM can know.

Truth = HLCA `ann_finest_level` mapped to 14 classes by the same rules used for LLM answers.
Rare / transitional types (ionocyte, tuft, neuroendocrine, mesothelium, pericyte, AT0, pre-TB secretory,
transitional club-AT2, hillock, hematopoietic stem) and unannotated cells are clustered but not scored.
Split by lab (config/hlca.yaml): tune on group A studies, test on group B, then swap.

activate() switches the package to lung in place (classes, rules, prompt texts, few-shot examples,
marker panel, re-query text, mock oracle); called from cli._cfg() when the config has `level: lung`,
so every script that loads the config through _cfg() is switched too.
"""
from __future__ import annotations

import re

LUNG_CLASSES = ["AT1", "AT2", "Basal", "Secretory", "Multiciliated", "Endothelial", "Fibroblast",
                "Smooth muscle", "Macrophage", "Monocyte", "DC", "Mast", "T/NK", "B/plasma"]

PARENT = {"AT1": "Epithelial", "AT2": "Epithelial", "Basal": "Epithelial", "Secretory": "Epithelial",
          "Multiciliated": "Epithelial", "Endothelial": "Endothelial", "Fibroblast": "Stromal",
          "Smooth muscle": "Stromal", "Macrophage": "Myeloid", "Monocyte": "Myeloid", "DC": "Myeloid",
          "Mast": "Myeloid", "T/NK": "Lymphoid", "B/plasma": "Lymphoid"}

NAMES = {"AT1": "alveolar type 1 cell", "AT2": "alveolar type 2 cell", "Basal": "basal cell",
         "Secretory": "secretory cell (club / goblet / submucosal gland)", "Multiciliated": "multiciliated cell",
         "Endothelial": "endothelial cell (blood or lymphatic)", "Fibroblast": "fibroblast",
         "Smooth muscle": "smooth muscle cell", "Macrophage": "macrophage", "Monocyte": "monocyte",
         "DC": "dendritic cell", "Mast": "mast cell", "T/NK": "T cell / NK cell", "B/plasma": "B cell / plasma cell"}

ONTOLOGY = {"AT1": "type I pneumocyte (CL:0002062)", "AT2": "type II pneumocyte (CL:0002063)",
            "Basal": "respiratory basal cell (CL:0002633)",
            "Secretory": "secretory cell of the airway, club or goblet (CL:0000158)",
            "Multiciliated": "multiciliated columnar cell of tracheobronchial tree (CL:0002145)",
            "Endothelial": "endothelial cell (CL:0000115)", "Fibroblast": "fibroblast of lung (CL:0002553)",
            "Smooth muscle": "smooth muscle cell (CL:0000192)", "Macrophage": "macrophage (CL:0000235)",
            "Monocyte": "monocyte (CL:0000576)", "DC": "dendritic cell (CL:0000451)", "Mast": "mast cell (CL:0000097)",
            "T/NK": "T cell or natural killer cell (CL:0000084)", "B/plasma": "B cell or plasma cell (CL:0000236)"}

# ordered: rare/transitional first, then specific before general
_RULES = [
    ("Unscored", r"ionocyte|tuft|neuroendocrine|mesotheli|pericyte|hematopoietic|\bat0\b|pre-?tb|transitional|hillock"),
    ("DC", r"dendritic|\bp?dcs?\b|\bdc[12]\b|plasmacytoid|langerhans"),
    ("Macrophage", r"macrophage|\bmph\b|\bmacs?\b"),
    ("Monocyte", r"monocyte"),
    ("Mast", r"\bmast\b"),
    ("B/plasma", r"\bb[- ]cells?\b|\bb[- ]lymph|plasma ?cell|plasmablast|\bplasma\b"),
    ("T/NK", r"\bt[- ]cells?\b|\bt[- ]lymph|\bcd[48]\b|\bnk\b|natural killer|\btregs?\b|\bilcs?\b|innate lymphoid"),
    ("Smooth muscle", r"smooth muscle|^sm\b|\bsmcs?\b|\basm\b|myocyte"),
    ("Fibroblast", r"fibroblast|myofibro|stromal|mesenchym"),
    ("Endothelial", r"endotheli|\bec\b|\becs\b|aerocyte|capillary|lymphatic|vascular endo"),
    ("AT2", r"\bat2\b|\bat-2\b|\batii\b|type (2|ii)\b|surfactant"),
    ("AT1", r"\bat1\b|\bat-1\b|\bati\b|type (1|i)\b"),
    ("Basal", r"\bbasal\b|suprabasal"),
    ("Multiciliated", r"cilia|ciliated|deuterosom"),
    ("Secretory", r"\bclub\b|goblet|secretory|serous|mucous|submucosal|\bsmg\b|clara"),
]


def standardize_lung(label) -> str:
    """One of LUNG_CLASSES, 'Unscored' (rare / transitional type) or 'Unknown'."""
    if label is None:
        return "Unknown"
    s = str(label).strip().lower().replace("_", " ")
    if not s or s in {"nan", "none", "unknown", "unassigned", "na"}:
        return "Unknown"
    for cls, pat in _RULES:
        if re.search(pat, s):
            return cls
    return "Unknown"


def partial_credit_lung(pred: str, truth: str) -> float:
    if pred == truth:
        return 1.0
    return 0.5 if PARENT.get(pred) is not None and PARENT.get(pred) == PARENT.get(truth) else 0.0


INSTRUCTIONS = {
    "plain": "Identify the cell type of this cluster from its marker genes.",
    "expert": ("You are an expert in human lung single-cell transcriptomics. "
               "Identify the cell type of this cluster from its top differentially expressed genes."),
    "stepwise": ("You are an expert in human lung single-cell transcriptomics. First note which "
                 "markers are canonical for major lung cell classes, then weigh them, then give the "
                 "single most likely cell type for this cluster."),
}
PARAPHRASES = {
    "plain": ["Which cell type does this cluster represent, based on its marker genes?",
              "Name the cell type of this cluster using the marker genes below."],
    "expert": [("As a specialist in human lung scRNA-seq, determine which cell type this cluster is, "
                "using its top differentially expressed genes."),
               ("You have deep expertise in single-cell transcriptomics of the human lung. "
                "From the ranked marker genes, name this cluster's cell type.")],
    "stepwise": [("As a human lung scRNA-seq specialist: list which markers are canonical for major "
                  "lung cell classes, weigh the evidence, then name the single most likely cell type."),
                 ("Work through it: identify canonical lung cell-class markers among these genes, "
                  "compare the candidates, and give the one most likely cell type.")],
}
CONTEXTS = {
    "none": "",
    "tissue": "Tissue: human lung (airways and parenchyma), single-cell RNA-seq.",
    "tissue_disease": ("Tissue: human lung (airways and parenchyma), single-cell RNA-seq, healthy adult donors "
                       "(including smokers). Epithelial, endothelial, stromal and immune cells are present."),
    "tissue_tech": ("Tissue: human lung (airways and parenchyma). Technology: single-cell RNA-seq (mostly 10x), "
                    "so dissociation-stress genes may be present and some markers may be weak."),
}
REASONING_HIER = ("First decide the compartment (epithelial, endothelial, stromal, immune), then the specific "
                  "cell type within it.")
FEW_SHOT = [   # textbook markers, not from any dataset
    (["SFTPC", "SFTPB", "NAPSA", "LAMP3", "ABCA3"], "alveolar type 2 cell"),
    (["FOXJ1", "CAPS", "TPPP3", "PIFO", "RSPH1"], "multiciliated cell"),
    (["MARCO", "FABP4", "C1QB", "APOC1", "MSR1"], "macrophage"),
    (["PECAM1", "CLDN5", "VWF", "CA4", "AQP1"], "endothelial cell"),
    (["CD3E", "CD3D", "TRAC", "IL7R", "CD2"], "T cell"),
]
CHECK_GENES = {"AT1": ["AGER", "RTKN2"], "AT2": ["SFTPC", "LAMP3"], "Basal": ["KRT5", "TP63"],
               "Secretory": ["SCGB1A1", "MUC5B"], "Multiciliated": ["FOXJ1", "CAPS"],
               "Endothelial": ["CLDN5", "PECAM1"], "Fibroblast": ["COL1A2", "DCN"], "Smooth muscle": ["ACTA2", "DES"],
               "Macrophage": ["MARCO", "C1QB"], "Monocyte": ["FCN1", "VCAN"], "DC": ["CLEC10A", "CD1C"],
               "Mast": ["TPSAB1", "CPA3"], "T/NK": ["CD3E", "NKG7"], "B/plasma": ["MS4A1", "JCHAIN"]}
PANEL = [g for gs in CHECK_GENES.values() for g in gs]
BASELINE_USER = ("Identify cell types of human lung cells using the following markers. "
                 "Only provide the cell type name.\n{markers}")

_MOCK = {"alveolar type 1 cell": ["AGER", "RTKN2", "CAV1", "EMP2"], "alveolar type 2 cell": ["SFTPC", "SFTPB", "LAMP3", "NAPSA"],
         "basal cell": ["KRT5", "TP63", "KRT15"], "club cell": ["SCGB1A1", "SCGB3A1", "MUC5B"],
         "multiciliated cell": ["FOXJ1", "CAPS", "TPPP3"], "endothelial cell": ["CLDN5", "PECAM1", "VWF"],
         "fibroblast": ["COL1A2", "DCN", "LUM"], "smooth muscle cell": ["ACTA2", "DES", "MYH11"],
         "macrophage": ["MARCO", "C1QB", "FABP4"], "monocyte": ["FCN1", "VCAN", "S100A8"],
         "dendritic cell": ["CLEC10A", "CD1C", "FCER1A"], "mast cell": ["TPSAB1", "CPA3", "KIT"],
         "T cell": ["CD3E", "NKG7", "IL7R"], "B cell": ["MS4A1", "JCHAIN", "CD79A"]}

ACTIVE = False


def activate() -> None:
    """Switch the package to lung in place. Idempotent."""
    global ACTIVE
    if ACTIVE:
        return
    from . import annotate, llm, markers, prompts, scoring, standardize
    standardize.CLASSES[:] = LUNG_CLASSES
    standardize.PARENT.clear(); standardize.PARENT.update(PARENT)
    standardize.standardize = standardize_lung
    standardize.partial_credit = partial_credit_lung
    for mod in (annotate, markers):
        mod.standardize = standardize_lung
    scoring.partial_credit = partial_credit_lung
    for d, new in ((prompts.CLASS_NAMES, NAMES), (prompts.ONTOLOGY, ONTOLOGY), (prompts.INSTRUCTIONS, INSTRUCTIONS),
                   (prompts.PARAPHRASES, PARAPHRASES), (prompts.CONTEXTS, CONTEXTS)):
        d.clear(); d.update(new)
    prompts.REASONING["hierarchical"] = REASONING_HIER
    prompts.FEW_SHOT[:] = FEW_SHOT
    prompts.LEVEL_INSTRUCTION = ""
    prompts.UNIT = "cells"
    prompts.BASELINE_USER = BASELINE_USER
    markers.PANEL[:] = PANEL
    annotate.RESOLVE_ASK = ("\n\nYour previous answer was: \"{raw}\". That is not specific enough. Choose exactly one of: "
                            + "; ".join(NAMES.values()) + ". Answer with the cell type name only.")
    llm._MOCK_MARKERS.clear(); llm._MOCK_MARKERS.update(_MOCK)
    llm._CONFUSE.clear(); llm._CONFUSE.update({"alveolar type 1 cell": "alveolar type 2 cell", "monocyte": "macrophage",
                                               "dendritic cell": "monocyte", "club cell": "basal cell"})
    ACTIVE = True
