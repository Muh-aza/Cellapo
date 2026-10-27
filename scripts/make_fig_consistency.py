"""Class x cohort accuracy heatmaps with the FINAL CellAPO labels and cluster counts in every square.

Replaces fig6c_consistency_main/swap (which showed an intermediate prompt). Panels: GPTCelltype prompt,
default prompt, CellAPO. Square = clusters of that class labelled correctly / clusters of that class in that
held-out cohort (purity >= 0.6), text "k/n". Reads saved annotations only (no LLM calls).

  python scripts/make_fig_consistency.py     -> results_full12/figures/paper/Fig_consistency.pdf / .png
                                                (+ Fig_consistency_counts.csv with all k/n values)
"""
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from llmanno.cli import _cfg, _out, _split   # noqa: E402

cfg = _cfg(sys.argv[1] if len(sys.argv) > 1 else "config/full12_extpanel.yaml")
from llmanno.standardize import CLASSES      # noqa: E402

out, MP = _out(cfg), cfg["optimize"]["min_cluster_purity"]
FD = Path(sys.argv[2] if len(sys.argv) > 2 else "results_full12/figures/paper"); FD.mkdir(parents=True, exist_ok=True)
CLN = {"Exc": "Exc", "Inh": "Inh", "Oli": "Oligo", "OPC": "OPC", "Ast": "Astro", "Mic": "Micro", "End": "Endo",
       "VLMC/Per": "Peri/VLMC"}
PANELS = [("GPTCelltype prompt", "resolve", "baseline"), ("Default prompt", "resolve", "default"), ("CellAPO", "check", "optimized")]
MM = 1 / 25.4
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
                     "font.size": 6, "axes.titlesize": 6.5, "xtick.labelsize": 5.5, "ytick.labelsize": 5.5,
                     "axes.linewidth": 0.5, "pdf.fonttype": 42, "savefig.dpi": 600})

rows = []
for half, swap in (("main", False), ("swap", True)):
    _, test_ids = _split(cfg, swap)
    for name, sub, label in PANELS:
        for d in test_ids:
            f = out / "annotations" / f"{half}_{sub}" / f"{label}_{d}.json"
            if not f.exists():
                print("missing", f); continue
            a = pd.DataFrame(json.loads(f.read_text()))
            a = a[(a["purity"].astype(float) >= MP) & a["truth"].isin(CLASSES)]
            for c in CLASSES:
                x = a[a.truth == c]
                rows.append({"half": half, "panel": name, "dataset": d, "class": c, "n": len(x), "k": int((x.pred == c).sum())})
T = pd.DataFrame(rows)
if T.empty:
    sys.exit("no annotations found")
T.to_csv(FD / "Fig_consistency_counts.csv", index=False)

cmap = plt.get_cmap("viridis")
fig, axs = plt.subplots(2, 3, figsize=(183 * MM, 112 * MM), gridspec_kw={"wspace": 0.12, "hspace": 0.75})
for r, (half, title) in enumerate((("main", "Held-out D7–D12 (prompts tuned on D1–D6)"),
                                    ("swap", "Held-out D1–D6 (prompts tuned on D7–D12)"))):
    ds = sorted(T[T.half == half].dataset.unique(), key=lambda d: int(d[1:]))
    for c_, (name, _, _) in enumerate(PANELS):
        ax = axs[r, c_]
        x = T[(T.half == half) & (T.panel == name)]
        acc = np.full((len(CLASSES), len(ds)), np.nan)
        for i, cl in enumerate(CLASSES):
            for j, d in enumerate(ds):
                y = x[(x["class"] == cl) & (x.dataset == d)]
                if len(y) and y.n.iloc[0] > 0:
                    acc[i, j] = y.k.iloc[0] / y.n.iloc[0]
                    v = acc[i, j]
                    ax.text(j, i, f"{y.k.iloc[0]}/{y.n.iloc[0]}", ha="center", va="center", fontsize=5,
                            color="black" if v > 0.6 else "white")
        ax.imshow(np.ma.masked_invalid(acc), cmap=cmap, vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(ds)), ds); ax.set_yticks(range(len(CLASSES)), [CLN[c] for c in CLASSES] if c_ == 0 else [])
        ax.tick_params(length=0)
        k, n = x.k.sum(), x.n.sum()
        ax.set_title(f"{name}\n{k}/{n} clusters correct", pad=3)
        for s in ax.spines.values():
            s.set_visible(False)
    axs[r, 0].text(-0.32, 1.22, "ab"[r], transform=axs[r, 0].transAxes, fontsize=8, fontweight="bold")
    axs[r, 1].text(0.5, 1.32, title, transform=axs[r, 1].transAxes, ha="center", fontsize=6.5)
cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1)), ax=axs, fraction=0.015, pad=0.01)
cb.set_label("Fraction of clusters correct", fontsize=6); cb.ax.tick_params(labelsize=5.5)
for e in ("pdf", "png"):
    fig.savefig(FD / f"Fig_consistency.{e}", bbox_inches="tight")
s = T.groupby("panel")[["k", "n"]].sum()
for p, r in s.iterrows():
    print(f"{p}: {r.k}/{r.n} clusters correct ({r.k / r.n:.3f})")
print(f"ok: {FD}/Fig_consistency.pdf / .png, Fig_consistency_counts.csv")
