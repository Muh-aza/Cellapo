"""Build an h5ad from the output of scripts/rds_subsample.R and report what is inside.

Usage: python scripts/mtx_to_h5ad.py <dir_from_R> <out.h5ad>
Prints the metadata columns (with example values) so you can pick label_key, diagnosis_key,
braak_key and sex_key for config.yaml, and checks that canonical marker genes are present.
"""
import sys
from pathlib import Path

import anndata as ad
import pandas as pd
from scipy.io import mmread

CANON = ["SLC17A7", "GAD1", "MBP", "PDGFRA", "AQP4", "CSF1R", "CLDN5", "PDGFRB", "P2RY12", "GFAP"]


def build(src: Path, out: Path) -> ad.AnnData:
    X = mmread(src / "matrix.mtx").T.tocsr()                      # cells x genes
    genes = (src / "genes.txt").read_text().splitlines()
    cells = (src / "barcodes.txt").read_text().splitlines()
    obs = pd.read_csv(src / "obs.csv", index_col=0, low_memory=False)
    obs.index = obs.index.astype(str)
    obs = obs.reindex(cells)
    for c in obs.columns:                                          # h5ad-safe column types
        if obs[c].dtype == object:
            obs[c] = obs[c].astype(str)
    a = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=pd.Index(genes, dtype=str)))
    a.var_names_make_unique()
    out.parent.mkdir(parents=True, exist_ok=True)
    a.write_h5ad(out, compression="gzip")
    return a


def report(a: ad.AnnData, out: Path) -> None:
    print(f"\nsaved {out}  |  {a.n_obs} cells x {a.n_vars} genes")
    print(f"canonical markers present: {sum(g in a.var_names for g in CANON)} of {len(CANON)}")
    print("max count value:", a.X.max(), "(integers > 20 = raw counts, good)")
    print("\nmetadata columns (example values):")
    for c in a.obs.columns:
        vals = a.obs[c].astype(str)
        n = vals.nunique()
        ex = ", ".join(vals.value_counts().index[:6]) if n <= 60 else f"{n} distinct values"
        print(f"  {c:32s} [{n}]  {ex}")


if __name__ == "__main__":
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    report(build(src, out), out)
