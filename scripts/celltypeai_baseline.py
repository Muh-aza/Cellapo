"""E2 - CellTypeAI baseline (Daw et al., Bioinformatics 2026; bioRxiv 2026.03.03.709253), re-implemented for
our local vLLM server and run on EXACTLY our clusters.

Faithful to the public code (github.com/rhdaw/celltypeai, src/celltypeai/prompt_submit.py, GPL-2.0):
  * prompt template copied verbatim (TASK / INSTRUCTIONS / CONTEXT / CELL MARKERS FOR CONTEXT / GENE DATA / FORMAT),
    species "Human", tissue "Brain";
  * RAG context = their cell_context.json entries for tissue "Brain" (26 cell types), formatted as in
    prompt_context_manager._format_cell_markers ("- <type>: [g1, g2, ...]");
  * gene data = ranked Wilcoxon genes of the cluster as a numbered list, num_genes = 200 (their default) and 100;
  * their ensemble (mode of n_iterations answers) is not used: CellTypeAI reports that ensembles add little and our
    server decodes at temperature 0, so repeated answers are identical.
Differences, stated in the output: our ranked genes exclude mitochondrial / ribosomal / MALAT1 / NEAT1 / unnamed
loci (same marker files as CellAPO, 200 genes per cluster), and the model is Qwen3-32B on vLLM, not Ollama.
Free-text answers are mapped to our 8 classes with llmanno.standardize (the same mapper used for every method);
answers outside the 8 classes (e.g. "Mature neurons", "Neural progenitor cells") count as wrong.
All 12 cohorts are scored (CellTypeAI has no tuning step).

  python -u scripts/celltypeai_baseline.py config/full12_m200.yaml
Writes <out>/celltypeai_scores.csv, <out>/annotations/celltypeai_<N>/<D>.json, prints a summary.
"""
import json
import re
import sys

import pandas as pd

from llmanno.cli import _cfg, _client, _load, _out
from llmanno.scoring import score
from llmanno.standardize import CLASSES, standardize

BRAIN_CONTEXT = {
    'Astrocytes': ['GFAP', 'AQP4', 'SLC1A2', 'SLC1A3', 'S100B', 'ALDH1L1', 'ALDOC', 'SOX9', 'FGFR3'],
    'Cholinergic neurons': ['CHAT', 'SLC5A7', 'SLC18A3', 'ACHE', 'NGFR'],
    'Dopaminergic neurons': ['TH', 'SLC6A3', 'SLC18A2', 'DDC', 'NR4A2', 'EN1', 'LMX1A', 'LMX1B', 'PITX3'],
    'Endothelial cells': ['PECAM1', 'CDH5', 'CLDN5', 'VWF', 'SLC2A1', 'ABCB1', 'ICAM1', 'PLVAP'],
    'GABAergic neurons': ['GAD1', 'GAD2', 'SLC32A1', 'DLX1', 'DLX2', 'DLX5', 'ARX', 'LHX6', 'SST', 'NPY', 'VIP', 'CALB1', 'CALB2', 'PVALB'],
    'Glutamatergic neurons': ['SLC17A6', 'SLC17A7', 'SLC17A8', 'TBR1', 'SATB2', 'CUX1', 'CUX2', 'BCL11B', 'FEZF2', 'FOXP2'],
    'Immature neurons': ['DCX', 'TUBB3', 'STMN2', 'NEUROD1', 'NEUROD2', 'NEUROG1', 'NEUROG2', 'ELAVL4'],
    'Immune system cells': ['PTPRC', 'AIF1', 'CD68', 'CSF1R', 'CX3CR1', 'P2RY12', 'TMEM119', 'CD3E', 'MS4A1'],
    'Mature neurons': ['RBFOX3', 'TUBB3', 'MAP2', 'SYP', 'SYN1', 'SNAP25', 'NEFL', 'NEFM', 'NEFH'],
    'Microglial cells': ['AIF1', 'CSF1R', 'CX3CR1', 'P2RY12', 'TMEM119', 'CD68', 'HEXB', 'C1QA', 'SPI1', 'IRF8'],
    'Myelinating Schwann cells': ['MPZ', 'MBP', 'PMP22', 'MAG', 'PLP1', 'SOX10', 'EGR2', 'POU3F1'],
    'Neural Progenitor cells': ['NES', 'SOX2', 'PAX6', 'OLIG2', 'ASCL1', 'MSI1', 'FABP7', 'HES1', 'HES5'],
    'Neural stem cells': ['NES', 'SOX2', 'PAX6', 'PROM1', 'GFAP', 'ID1', 'MSI1', 'FABP7', 'HOPX'],
    'Neuroblasts': ['DCX', 'TUBB3', 'STMN2', 'NEUROD1', 'TAGLN3', 'ASCL1'],
    'Neuroepithelial cells': ['SOX2', 'PAX6', 'NES', 'HES1', 'HES5', 'CDH2'],
    'Non myelinating Schwann cells': ['S100B', 'SOX10', 'NCAM1', 'CDH19', 'GFAP', 'NGFR'],
    'Oligodendrocyte precursor cells': ['PDGFRA', 'CSPG4', 'SOX10', 'OLIG1', 'OLIG2', 'ASCL1', 'NKX2-2'],
    'Oligodendrocytes': ['MBP', 'PLP1', 'MOG', 'MAG', 'CNP', 'OLIG1', 'OLIG2', 'SOX10', 'NKX6-2', 'KLK6'],
    'Radial glial cells': ['GFAP', 'VIM', 'NES', 'SOX2', 'PAX6', 'FABP7', 'SLC1A3', 'HES1', 'HES5'],
    'Schwann precursor cells': ['SOX10', 'FABP7', 'MPZ', 'PLP1', 'ERBB3'],
    'Serotonergic neurons': ['TPH2', 'SLC6A4', 'FEV', 'GATA3', 'LMX1B', 'PET1(FEV)'],
    'Tanycytes': ['RAX', 'COL25A1', 'DIO2', 'SLC16A2', 'GFAP', 'VIM', 'PPP1R1B'],
    'Cancer cells': ['GFAP', 'OLIG2', 'EGFR', 'PDGFRA', 'IDH1', 'IDH2', 'ATRX', 'MKI67', 'SOX2', 'NES', 'MYC', 'OTX2'],
    'Cancer stem cells': ['PROM1', 'CD44', 'NES', 'SOX2', 'OLIG2', 'L1CAM', 'ALDH1A1', 'MSI1'],
    'Ependymal Cells': ['FOXJ1', 'RSPH1', 'PIFO', 'CD24', 'GFAP', 'S100B', 'VIM', 'TMEM212'],
    'Choroid Plexus Epithelial Cells': ['TTR', 'AQP1', 'KRT8', 'KRT18', 'OTX2', 'ENPP2', 'CLIC6', 'FOLR1', 'CDH1'],
}

TEMPLATE = """
        TASK: Using the gene expression data for Group {g}, identify the most appropriate cell type.
        
        1. INSTRUCTIONS:
            1.1 Analyze the GENE DATA for Group {g}. Use the CELL MARKERS FOR CONTEXT list to identify the cell type suggested by the GENE DATA.
            1.2 Find the MOST SPECIFIC cell type using the list of Differentially Expressed Genes given. They are listed in order of weighting.
            1.3 When multiple cell types match, choose only one with multiple high-ranked marker genes present.
            1.4 Return ONE SINGLE JSON object with only Group {g} mapped to its predicted cell type.
            1.5 Format your response EXACTLY like this example:
        {{
        "{g}": "predicted cell type for group {g}"
        }}
        
        2. CONTEXT:
            2.1 Species: {species}
            2.2 Tissue: {tissue}

        3. CELL MARKERS FOR CONTEXT (Reference Dictionary):
        {ctx}

        4. GENE DATA (Primary Input for Analysis):
        {genes}

        5. FORMAT REQUIREMENTS:
            5.1 You MUST respond with ONLY a valid JSON object.
            5.2 DO NOT include ```json ``` markers around the JSON output. Just output the raw JSON.
            5.3 JSON format: {{"{g}": "cell type name"}}
            5.4 Absolutely NO explanations, comments, introductory text, concluding remarks, or any other text outside the single JSON object.
        """
CTX = "\n".join(f"- {k}: [{', '.join(v)}]" for k, v in BRAIN_CONTEXT.items())
# CellTypeAI names -> our classes, applied before the shared standardiser (types outside our 8 classes stay unmapped)
EXTRA = {"glutamatergic neurons": "Exc", "gabaergic neurons": "Inh", "oligodendrocytes": "Oli",
         "oligodendrocyte precursor cells": "OPC", "astrocytes": "Ast", "microglial cells": "Mic",
         "endothelial cells": "End"}


def gene_block(g, genes, n):
    return "\n".join([f"\n=== Group {g} Top Differentially Expressed Genes ==="] + [f"{i + 1}. {x}" for i, x in enumerate(list(genes)[:n])])


def parse(text, g):
    t = re.sub(r"```(json)?", "", str(text)).strip()
    a, b = t.find("{"), t.rfind("}")
    if a == -1 or b == -1:
        return t
    try:
        js = json.loads(re.sub(r",\s*}", "}", t[a:b + 1]))
        v = js.get(str(g), next(iter(js.values()), ""))
        return v if isinstance(v, str) else str(v)
    except Exception:
        return t[a:b + 1]


def to_class(raw):
    s = str(raw).strip().lower().rstrip(".")
    if s in EXTRA:
        return EXTRA[s]
    c = standardize(raw)
    return c if c in CLASSES else "Unknown"


cfg = _cfg(sys.argv[1] if len(sys.argv) > 1 else "config/full12_m200.yaml")
out = _out(cfg)
mp = cfg["optimize"]["min_cluster_purity"]
ids = list(cfg["datasets"])
client = _client(cfg, ids)
data = _load(cfg, ids)
rows, raw_counts = [], {}
for n in (200, 100):
    (out / "annotations" / f"celltypeai_{n}").mkdir(parents=True, exist_ok=True)
    for d in ids:
        df = data[d].reset_index(drop=True)
        asks = [("", TEMPLATE.format(g=i, species="Human", tissue="Brain", ctx=CTX, genes=gene_block(i, df.at[i, "markers"], n)), 0)
                for i in range(len(df))]
        ans = client.complete_many(asks)
        ann = df[[c for c in ("cluster", "n_cells", "truth", "purity") if c in df.columns]].copy()
        ann["raw"] = [parse(t, i) for i, t in enumerate(ans)]
        ann["pred"] = ann["raw"].map(to_class)
        ann["repeat_agreement"] = 1.0
        for r in ann.loc[ann.pred == "Unknown", "raw"]:
            raw_counts[r] = raw_counts.get(r, 0) + 1
        ann.to_json(out / "annotations" / f"celltypeai_{n}" / f"{d}.json", orient="records", indent=1)
        s = score(ann, mp)
        rows.append({"dataset": d, "num_genes": n, "unmapped": int((ann.pred == "Unknown").sum()), **s})
        print(f"num_genes {n}  {d}: macro-F1 {s.get('macro_f1', float('nan')):.3f}  accuracy {s.get('accuracy', float('nan')):.3f}", flush=True)

T = pd.DataFrame(rows)
T.to_csv(out / "celltypeai_scores.csv", index=False)
print("\n===== E2: CellTypeAI prompt + brain RAG context, Qwen3-32B, same 336 clusters =====")
print(T.groupby("num_genes")[["macro_f1", "accuracy", "unmapped"]].mean().round(3).to_string())
print("answers outside our 8 classes (counted wrong):", dict(sorted(raw_counts.items(), key=lambda x: -x[1])[:15]))
print("usage:", client.usage)
print("ALL DONE")
