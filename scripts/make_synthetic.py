"""Write small synthetic 'brain' h5ad files with real marker genes, for testing the pipeline offline.

python scripts/make_synthetic.py --out data/synthetic --n 12
"""
import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

MARKERS = {
    "Exc": ["SLC17A7", "SATB2", "CAMK2A", "RORB", "CUX2", "NRGN"],
    "Inh": ["GAD1", "GAD2", "PVALB", "SST", "VIP", "LAMP5"],
    "Oli": ["MBP", "PLP1", "MOG", "ST18", "MOBP", "CNP"],
    "OPC": ["PDGFRA", "VCAN", "CSPG4", "OLIG1", "OLIG2"],
    "Ast": ["AQP4", "GFAP", "SLC1A2", "ALDH1L1", "GJA1"],
    "Mic": ["CSF1R", "P2RY12", "CX3CR1", "C3", "PTPRC"],
    "End": ["CLDN5", "FLT1", "VWF", "PECAM1"],
    "VLMC/Per": ["PDGFRB", "RGS5", "DCN", "COL1A2"],
}
# dataset-style label names, to exercise label harmonization
STYLE = {"Exc": "Excitatory neurons", "Inh": "Inhibitory neurons", "Oli": "Oligodendrocytes",
         "OPC": "OPCs", "Ast": "Astrocytes", "Mic": "Microglia", "End": "Endothelial", "VLMC/Per": "Pericytes"}
PROPS = np.array([0.35, 0.15, 0.25, 0.06, 0.09, 0.06, 0.02, 0.02])


SUBTYPES = {"Exc": 3, "Inh": 3, "Oli": 2, "Ast": 2}  # subtypes get their own extra marker genes


def make(seed, n_cells=5000, n_noise=600):
    """Cohort-specific proportions, subtypes, and batch genes, so cross-cohort matching is
    not trivial; marker strength varies by cohort."""
    rng = np.random.default_rng(seed)
    marker_genes = sorted({g for v in MARKERS.values() for g in v})
    sub_genes = {t: [[f"{t.replace('/', '')}SUB{s}_{g}" for g in range(4)] for s in range(n)]
                 for t, n in SUBTYPES.items()}
    all_sub = [g for v in sub_genes.values() for s in v for g in s]
    batch = [f"BATCH{seed}_{i}" for i in range(15)]
    genes = marker_genes + all_sub + batch + [f"GENE{i}" for i in range(n_noise)]
    gi = {g: i for i, g in enumerate(genes)}
    types = list(MARKERS)
    props = rng.dirichlet(PROPS * 40)
    lab = rng.choice(len(types), n_cells, p=props)
    base = rng.gamma(0.4, 1.0, size=len(genes))
    lam = np.tile(base, (n_cells, 1))
    lam[:, [gi[g] for g in batch]] += rng.uniform(0.5, 3)
    strength = rng.uniform(2.5, 8)
    for i, t in enumerate(types):
        idx = np.where(lab == i)[0]
        lam[np.ix_(idx, [gi[g] for g in MARKERS[t]])] += strength * rng.uniform(0.6, 1.4, len(MARKERS[t]))
        if t in sub_genes:
            sub = rng.integers(0, len(sub_genes[t]), len(idx))
            for s, sg in enumerate(sub_genes[t]):
                lam[np.ix_(idx[sub == s], [gi[g] for g in sg])] += strength * 1.2
    X = rng.poisson(lam).astype(np.float32)
    donor = rng.integers(0, 12, n_cells)
    dx = np.where(donor < 6, "AD", "Control")
    braak = np.where(donor < 6, rng.choice(["IV", "V", "VI"], 12)[donor], rng.choice(["0", "I", "II"], 12)[donor])
    sex = np.where(donor % 2 == 0, "F", "M")
    obs = pd.DataFrame({"celltype": [STYLE[types[i]] for i in lab], "donor": donor.astype(str),
                        "dx": dx, "braaksc": braak, "sex": sex}, index=[f"cell{i}" for i in range(n_cells)])
    return ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=genes))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--n", type=int, default=12)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for k in range(1, a.n + 1):
        make(k).write_h5ad(Path(a.out) / f"D{k}.h5ad")
    print(f"wrote {a.n} files to {a.out}")
