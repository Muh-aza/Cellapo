"""Cross-cohort consistency: does the same cell type get the same label in every cohort?

Uses saved test annotations only (no LLM calls).
  python scripts/consistency.py [results_dir]        default results_full12

For each prompt (baseline / default / optimized) and each true class, across held-out cohorts:
  acc_mean, acc_sd     cluster accuracy per cohort, then mean and s.d. across cohorts
  n_cohorts_ok         cohorts where that class is annotated with accuracy >= 0.8
  modal_agreement      share of clusters (all cohorts pooled) given the most common predicted class
  n_raw_names          number of distinct raw answer strings the LLM used for that class
Writes <results>/consistency/*.csv and a figure.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(sys.argv[1] if len(sys.argv) > 1 else "results_full12")
CLASSES = ["Exc", "Inh", "Oli", "OPC", "Ast", "Mic", "End", "VLMC/Per"]
PROMPTS = ["baseline", "default", "optimized"]
MIN_PURITY = 0.6
out = R / "consistency"
import re
def NORM(x):   # same answer written with markdown or a lead-in ("**Final cell type:** X") counts as one name
    s = re.sub(r"[*_`#]", "", str(x)).strip().lower()
    return re.sub(r"^(final (cell type|answer)( assignment)?|cell type|conclusion|answer)\s*:\s*", "", s).strip(" .")
out.mkdir(parents=True, exist_ok=True)

rows = []
for half in ("main", "swap"):
    for f in sorted((R / "annotations" / f"{half}_resolve").glob("*.json")):   # our method includes ask-again
        prompt, d = f.stem.rsplit("_", 1)
        if prompt not in PROMPTS:
            continue
        a = pd.DataFrame(json.loads(f.read_text()))
        a = a[(a["purity"] >= MIN_PURITY) & a["truth"].isin(CLASSES)]
        for r in a.itertuples():
            raw = r.raw_answers[0] if isinstance(r.raw_answers, list) and r.raw_answers else ""
            rows.append({"half": half, "prompt": prompt, "dataset": d, "truth": r.truth,
                         "pred": r.pred, "raw": NORM(raw)})
if not rows:
    sys.exit(f"no annotations found under {R}/annotations — run test first")
df = pd.DataFrame(rows)

for half, h in df.groupby("half"):
    acc = (h.assign(ok=h["truth"] == h["pred"])
             .groupby(["prompt", "truth", "dataset"])["ok"].mean().reset_index())
    stats = []
    for (p, t), g in acc.groupby(["prompt", "truth"]):
        sub = h[(h["prompt"] == p) & (h["truth"] == t)]
        stats.append({"prompt": p, "class": t, "n_cohorts": g["dataset"].nunique(),
                      "acc_mean": g["ok"].mean(), "acc_sd": g["ok"].std(ddof=0),
                      "n_cohorts_ok": int((g["ok"] >= 0.8).sum()),
                      "modal_agreement": sub["pred"].value_counts(normalize=True).iloc[0],
                      "n_raw_names": sub["raw"].nunique()})
    st = pd.DataFrame(stats)
    st["class"] = pd.Categorical(st["class"], CLASSES, ordered=True)
    st["prompt"] = pd.Categorical(st["prompt"], PROMPTS, ordered=True)
    st = st.sort_values(["class", "prompt"])
    st.round(3).to_csv(out / f"consistency_per_class_{half}.csv", index=False)
    summ = st.groupby("prompt", observed=True)[["acc_mean", "acc_sd", "modal_agreement", "n_raw_names"]].mean()
    summ.round(3).to_csv(out / f"consistency_summary_{half}.csv")
    mat = acc.pivot_table(index=["prompt", "truth"], columns="dataset", values="ok")
    mat.round(3).to_csv(out / f"accuracy_class_by_cohort_{half}.csv")

    print(f"\n===== {half}: held-out cohorts {sorted(h['dataset'].unique())} =====")
    print("\nPer class (across cohorts):")
    print(st.round(3).to_string(index=False))
    print("\nMean over classes (higher acc_mean / modal_agreement, lower acc_sd / n_raw_names = more consistent):")
    print(summ.round(3).to_string())

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ps = [p for p in PROMPTS if p in acc["prompt"].unique()]
        fig, axes = plt.subplots(1, len(ps), figsize=(4.2 * len(ps), 3.8), sharey=True)
        axes = np.atleast_1d(axes)
        for ax, p in zip(axes, ps):
            m = acc[acc["prompt"] == p].pivot(index="truth", columns="dataset", values="ok")
            m = m.reindex([c for c in CLASSES if c in m.index])
            m = m[sorted(m.columns, key=lambda x: int(x[1:]))]
            im = ax.imshow(m.values, vmin=0, vmax=1, cmap="viridis", aspect="auto")
            ax.set_xticks(range(m.shape[1]), m.columns, rotation=45)
            ax.set_yticks(range(m.shape[0]), m.index)
            ax.set_title(p)
            for i in range(m.shape[0]):
                for j in range(m.shape[1]):
                    v = m.values[i, j]
                    if not np.isnan(v):
                        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                                color="white" if v < 0.5 else "black")
        fig.colorbar(im, ax=axes, shrink=0.8, label="cluster accuracy")
        fig.suptitle(f"Cross-cohort label consistency per cell class ({half} split)")
        from figterms import relabel
        relabel(fig)
        fig_dir = R / "figures"
        fig_dir.mkdir(exist_ok=True)
        for ext in ("png", "pdf"):
            fig.savefig(fig_dir / f"fig6c_consistency_{half}.{ext}", dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"figure: {fig_dir}/fig6c_consistency_{half}.png")
    except Exception as e:
        print("figure skipped:", e)

print(f"\ntables in {out}/")
