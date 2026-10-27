"""Extra analyses on SAVED annotations (no LLM calls, no CellTypist runs; CPU, a few minutes).

  A5  Impure clusters: how does CellAPO do on clusters we exclude from scoring (purity < 0.6)?
  A6  When does CellAPO fail? Accuracy vs cluster size and marker strength (CellAPO vs default prompt).
  A10 Agreement with reference mapping: accept a label when CellAPO and CellTypist agree, flag the rest.

  python -u scripts/extra_cpu.py                                   brain (config/full12_extpanel.yaml)
  python -u scripts/extra_cpu.py --config config/hlca.yaml --ct-dir results_hlca/annotations/celltypist_airway   lung

Needs: <out>/annotations/{main,swap}_check/optimized_<D>.json      (scripts/panel_check.py)
       <out>/annotations/{main,swap}_resolve/default_<D>.json       (cli test --resolve)
       <ct-dir>/<D>.json                                            (reference_mapping.py / lung_celltypist.py)
Writes <out>/extra_cpu/*.csv, extra_cpu_summary.txt and figures/paper/Fig_extra_<tissue>.pdf/.png
Only aggregate numbers are printed (no per-cluster labels or markers).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from llmanno.cli import _cfg, _out, _split          # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config/full12_extpanel.yaml")
ap.add_argument("--ct-dir", default="results_full12/annotations/celltypist")
args = ap.parse_args()

cfg = _cfg(args.config)
from llmanno.scoring import score                    # noqa: E402  (after _cfg: lung switches the classes)
from llmanno.standardize import CLASSES              # noqa: E402

out = _out(cfg)
MP = cfg["optimize"]["min_cluster_purity"]
LUNG = cfg.get("level") == "lung"
TIS = "lung" if LUNG else "brain"
OD = out / "extra_cpu"; OD.mkdir(exist_ok=True)
log = []


def say(s=""):
    print(s, flush=True); log.append(s)


def load(half, sub, label, d):
    f = out / "annotations" / f"{half}_{sub}" / f"{label}_{d}.json"
    return pd.DataFrame(json.loads(f.read_text())) if f.exists() else None


rows = []
for half, swap in (("main", False), ("swap", True)):
    _, test_ids = _split(cfg, swap)
    for d in test_ids:
        a = load(half, "check", "optimized", d)
        if a is None:
            continue
        b = load(half, "resolve", "default", d)
        a = a.assign(dataset=d, half=half)
        a["n_cells"] = a["n_cells"].astype(int); a["purity"] = a["purity"].astype(float)
        if b is not None:
            a = a.merge(b[["cluster", "pred"]].rename(columns={"pred": "pred_default"}), on="cluster", how="left")
        # marker strength: mean log fold-change and mean % expressing of the top 10 markers
        a["lfc10"] = a["logfc"].map(lambda v: float(np.mean(v[:10])) if isinstance(v, list) and v else np.nan)
        a["pct10"] = a["pct"].map(lambda v: float(np.mean(v[:10])) if isinstance(v, list) and v else np.nan)
        rows.append(a)
if not rows:
    sys.exit(f"no annotations found under {out}/annotations/*_check")
A = pd.concat(rows, ignore_index=True)
A = A[A["truth"].isin(CLASSES)].copy()
A["ok"] = A["pred"] == A["truth"]
if "pred_default" in A:
    A["ok_default"] = A["pred_default"] == A["truth"]
# within-cohort percentile of marker strength (log-FC scales differ between normalized and count data)
A["strength_pct"] = A.groupby("dataset")["lfc10"].rank(pct=True)
say(f"== {TIS}: {A.dataset.nunique()} held-out cohorts, {len(A)} clusters with a clear reference class ==")

# ---------------- A5 impure clusters ----------------
say("\n== A5 · Impure clusters (normally excluded, purity < %.1f) ==" % MP)
A["purity_bin"] = pd.cut(A["purity"], [0, 0.6, 0.8, 0.95, 1.0001], right=False,
                         labels=["<0.60", "0.60-0.80", "0.80-0.95", ">=0.95"])
t5 = A.groupby("purity_bin", observed=True).agg(clusters=("ok", "size"), CellAPO=("ok", "mean"),
                                                 **({"Default": ("ok_default", "mean")} if "ok_default" in A else {}))
say("Accuracy against the majority label, by cluster purity:\n" + t5.round(3).to_string())
t5.to_csv(OD / f"A5_purity_bins_{TIS}.csv")
pc = []
for d, x in A.groupby("dataset"):
    pc.append({"dataset": d, "macro_f1_pure": score(x, MP)["macro_f1"], "macro_f1_all": score(x, 0.0)["macro_f1"],
               "n_impure": int((x.purity < MP).sum())})
pc = pd.DataFrame(pc)
pc.to_csv(OD / f"A5_macro_f1_all_clusters_{TIS}.csv", index=False)
dd = pc.macro_f1_all - pc.macro_f1_pure
say(f"Macro-F1 scoring pure clusters only {pc.macro_f1_pure.mean():.3f} vs ALL clusters {pc.macro_f1_all.mean():.3f} "
    f"(mean change {dd.mean():+.3f}; {int(pc.n_impure.sum())} impure clusters added)")

# ---------------- A6 cluster size and marker strength ----------------
say("\n== A6 · When does CellAPO fail? (clusters with purity >= %.1f) ==" % MP)
P = A[A.purity >= MP].copy()
P["size_bin"] = pd.cut(P["n_cells"], [0, 200, 1000, 5000, 10 ** 9], right=False, labels=["<200", "200-1k", "1k-5k", ">5k"])
P["strength_bin"] = pd.cut(P["strength_pct"], [0, 1 / 3, 2 / 3, 1.0001], right=False,
                           labels=["weak", "medium", "strong"])
for col, name in (("size_bin", "cluster size (nuclei/cells)"), ("strength_bin", "marker strength (within-cohort tercile)")):
    t = P.groupby(col, observed=True).agg(clusters=("ok", "size"), CellAPO=("ok", "mean"),
                                          **({"Default": ("ok_default", "mean")} if "ok_default" in P else {}))
    say(f"Accuracy by {name}:\n" + t.round(3).to_string())
    t.to_csv(OD / f"A6_{col}_{TIS}.csv")
for feat, lab in (("n_cells", "cluster size"), ("lfc10", "top-10 log-FC"), ("pct10", "top-10 % expressing"), ("purity", "purity")):
    x = P.dropna(subset=[feat])
    if x.ok.nunique() == 2:
        u = mannwhitneyu(x.loc[x.ok, feat], x.loc[~x.ok, feat])
        say(f"  {lab}: median correct {x.loc[x.ok, feat].median():.3g} vs wrong {x.loc[~x.ok, feat].median():.3g}, "
            f"Mann-Whitney P = {u.pvalue:.2g} (errors: {(~x.ok).sum()})")

# ---------------- A10 agreement with CellTypist ----------------
say("\n== A10 · CellAPO + CellTypist agreement (accept if they agree, flag if not) ==")
ct_rows = []
for d in P.dataset.unique():
    f = Path(args.ct_dir) / f"{d}.json"
    if f.exists():
        c = pd.DataFrame(json.loads(f.read_text()))[["cluster", "pred"]].rename(columns={"pred": "pred_ct"})
        ct_rows.append(P[P.dataset == d].merge(c, on="cluster", how="inner"))
if ct_rows:
    C = pd.concat(ct_rows, ignore_index=True)
    C["agree"] = C["pred"] == C["pred_ct"]
    C["ok_ct"] = C["pred_ct"] == C["truth"]
    per = []
    for d, x in C.groupby("dataset"):
        ag = x[x.agree]
        per.append({"dataset": d, "clusters": len(x), "agree_share": x.agree.mean(),
                    "acc_CellAPO": x.ok.mean(), "acc_CellTypist": x.ok_ct.mean(),
                    "acc_when_agree": ag.ok.mean() if len(ag) else np.nan,
                    "flagged": int((~x.agree).sum()), "CellAPO_errors": int((~x.ok).sum()),
                    "errors_in_flagged": int((~x.ok & ~x.agree).sum())})
    per = pd.DataFrame(per)
    per = per.iloc[per.dataset.str[1:].astype(int).argsort().values]
    per.to_csv(OD / f"A10_agreement_per_cohort_{TIS}.csv", index=False)
    say(f"Clusters with both labels: {len(C)} in {C.dataset.nunique()} cohorts")
    say(f"  Agree: {C.agree.mean():.1%} of clusters; accuracy when they agree {C.loc[C.agree, 'ok'].mean():.3f}")
    say(f"  Disagree (flag for review): {(~C.agree).sum()} clusters; there CellAPO right {C.loc[~C.agree, 'ok'].mean():.3f}, "
        f"CellTypist right {C.loc[~C.agree, 'ok_ct'].mean():.3f}")
    say(f"  CellAPO errors caught by the flag: {int((~C.ok & ~C.agree).sum())}/{int((~C.ok).sum())}; "
        f"CellTypist errors caught: {int((~C.ok_ct & ~C.agree).sum())}/{int((~C.ok_ct).sum())}")
    say(f"  Accuracy alone: CellAPO {C.ok.mean():.3f}, CellTypist {C.ok_ct.mean():.3f}; "
        f"accepted clusters {C.loc[C.agree, 'ok'].mean():.3f} with {(~C.agree).mean():.1%} sent to review")
    say("  Per cohort:\n" + per.round(3).to_string(index=False))
else:
    C = None
    say(f"  (no CellTypist annotations found in {args.ct_dir})")

# ---------------- figure ----------------
import matplotlib                                    # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                     # noqa: E402
MM = 1 / 25.4
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
                     "font.size": 6, "axes.titlesize": 6.5, "axes.labelsize": 6, "xtick.labelsize": 5.5, "ytick.labelsize": 5.5,
                     "axes.linewidth": 0.5, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "savefig.dpi": 600, "legend.frameon": False, "legend.fontsize": 5.5})
fig, ax = plt.subplots(1, 4, figsize=(183 * MM, 50 * MM), gridspec_kw={"wspace": 0.45})


def bars(a, t, title, xlab):
    x = np.arange(len(t)); w = 0.38
    if "Default" in t:
        a.bar(x - w / 2, t["Default"], w, color="#8C8C8C", label="Default prompt")
    a.bar(x + (w / 2 if "Default" in t else 0), t["CellAPO"], w, color="#7F2704", label="CellAPO")
    for i, n in enumerate(t["clusters"]):
        a.text(i, 1.02, f"n={n}", ha="center", fontsize=5)
    a.set_xticks(x, t.index.astype(str), rotation=0); a.set_ylim(0, 1.1); a.set_title(title, pad=8); a.set_xlabel(xlab)
    a.set_ylabel("Cluster accuracy")


bars(ax[0], t5, "a  Cluster purity", "purity")
bars(ax[1], P.groupby("size_bin", observed=True).agg(clusters=("ok", "size"), CellAPO=("ok", "mean"),
            **({"Default": ("ok_default", "mean")} if "ok_default" in P else {})), "b  Cluster size", "nuclei / cells")
bars(ax[2], P.groupby("strength_bin", observed=True).agg(clusters=("ok", "size"), CellAPO=("ok", "mean"),
            **({"Default": ("ok_default", "mean")} if "ok_default" in P else {})), "c  Marker strength", "top-10 log-FC (within-cohort tercile)")
h0, l0 = ax[0].get_legend_handles_labels()
if C is not None:
    g = [("Agree", C[C.agree]), ("Disagree", C[~C.agree])]
    x = np.arange(2); w = 0.38
    ax[3].bar(x - w / 2, [s.ok.mean() for _, s in g], w, color="#7F2704", label="CellAPO")
    ax[3].bar(x + w / 2, [s.ok_ct.mean() for _, s in g], w, color="#3E6B7A", label="CellTypist")
    for i, (_, s) in enumerate(g):
        ax[3].text(i, 1.02, f"n={len(s)}", ha="center", fontsize=5)
    ax[3].set_xticks(x, [k for k, _ in g]); ax[3].set_ylim(0, 1.1); ax[3].set_title("d  CellAPO vs CellTypist", pad=8)
    ax[3].set_ylabel("Cluster accuracy")
    h3, l3 = ax[3].get_legend_handles_labels(); h0 += h3[1:]; l0 += l3[1:]
else:
    ax[3].set_axis_off()
fig.legend(h0, l0, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
fig.subplots_adjust(left=0.06, right=0.99, top=0.85, bottom=0.3)
FD = Path("results_full12/figures/paper") if not LUNG else out / "figures"
FD.mkdir(parents=True, exist_ok=True)
for e in ("pdf", "png"):
    fig.savefig(FD / f"Fig_extra_{TIS}.{e}")
(OD / f"extra_cpu_summary_{TIS}.txt").write_text("\n".join(log) + "\n")
say(f"\nok: tables in {OD}, figure {FD}/Fig_extra_{TIS}.png")
