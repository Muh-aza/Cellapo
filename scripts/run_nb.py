"""Re-run notebooks/all_results.ipynb from start to end and save the outputs into it,
SKIPPING section 0b (it can start jobs). Reads saved results only. Close the notebook tab first ("Don't Save").
  python scripts/run_nb.py
"""
import copy
import json
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

NB = Path(sys.argv[1] if len(sys.argv) > 1 else "notebooks/all_results.ipynb")
nb = nbformat.read(NB, as_version=4)
run = copy.deepcopy(nb)

skip = False
for c in run.cells:
    s = c.source.lstrip()
    if c.cell_type == "markdown" and s.startswith("## "):
        skip = s.startswith("## 0b")
    if skip and c.cell_type == "code":
        c.source = "print('section 0b skipped (it starts jobs)')"

kernel = nb.metadata.get("kernelspec", {}).get("name", "python3")
print(f"running {len(run.cells)} cells with kernel '{kernel}' ...", flush=True)
from jupyter_client.kernelspec import NoSuchKernel
try:
    NotebookClient(run, timeout=3600, kernel_name=kernel, allow_errors=True,
                   resources={"metadata": {"path": str(NB.parent.resolve())}}).execute()
except NoSuchKernel:
    print(f"kernel '{kernel}' not registered; using python3 (this Python)", flush=True)
    NotebookClient(run, timeout=3600, kernel_name="python3", allow_errors=True,
                   resources={"metadata": {"path": str(NB.parent.resolve())}}).execute()

err = []
for i, (c, r) in enumerate(zip(nb.cells, run.cells)):
    if c.cell_type == "code":
        c.outputs, c.execution_count = r.outputs, r.execution_count
        for o in r.outputs:
            if o.get("output_type") == "error":
                err.append(f"cell {i}: {o.get('ename')}: {o.get('evalue')}"[:200])
nbformat.write(nb, NB)
print(f"ok: saved outputs to {NB}; cells with errors: {len(err)}")
for e in err:
    print("  " + e)
