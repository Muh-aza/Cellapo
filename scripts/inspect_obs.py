"""List obs column NAMES per cohort (with number of distinct values) and, only for columns that look like
diagnosis / Braak / donor-status, the category names with counts. No per-cell or per-donor rows are printed.
  python scripts/inspect_obs.py  [config]
"""
import re
import sys
from pathlib import Path

import anndata as ad

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from llmanno.cli import _cfg   # noqa: E402

cfg = _cfg(sys.argv[1] if len(sys.argv) > 1 else "config/full12_extpanel.yaml")
PAT = re.compile(r"diag|status|disease|condition|braak|tangle|cogdx|reagan|path|ad_|^ad$|amyloid|cerad|group|dx", re.I)
for d, info in cfg["datasets"].items():
    a = ad.read_h5ad(info["path"], backed="r")
    o = a.obs
    print(f"\n### {d} {info['name']}  ({a.n_obs} nuclei)  config: diagnosis_key={info.get('diagnosis_key')} "
          f"braak_key={info.get('braak_key')}")
    print("  columns (n distinct): " + ", ".join(f"{c}({o[c].nunique()})" for c in o.columns))
    for c in o.columns:
        if PAT.search(str(c)) and o[c].nunique() <= 12:
            vc = o[c].astype(str).value_counts()
            print(f"  {c}: " + "; ".join(f"{k}={v}" for k, v in vc.items()))
    a.file.close()
print("\nok")
