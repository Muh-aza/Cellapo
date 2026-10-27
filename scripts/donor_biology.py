"""Donor-level biology: do CellAPO labels give the same Alzheimer's-disease findings as the expert labels?

For every cohort, the exact cell subset and Leiden clusters of the markers stage are rebuilt (same filters, seed,
subsample; checked against markers/<D>.json). Each nucleus gets
  * the expert (reference) label of that nucleus, and
  * the label its cluster received from CellAPO, the default prompt and the GPTCelltype prompt (held-out annotations).
Per donor, cell-class proportions are computed for each labelling (donors with >= --min-nuclei nuclei).

  1. Agreement: correlation of donor proportions from CellAPO vs expert labels, per class and cohort.
  2. Disease effects: per class, AD vs control (log2 ratio of median proportions, Mann-Whitney P) and, where available,
     Spearman correlation with Braak stage. Compared between expert and CellAPO labels (same sign, correlation of effects,
     significant expert findings reproduced).
  3. Pooled test with UNIQUE donors: ROSMAP cohorts share donors, so donor IDs are compared across cohorts; overlapping
     donors are kept only once (first cohort in --priority order) before pooling.

CPU only, no LLM. Only aggregate statistics are printed and written (no per-donor rows).
  python -u scripts/donor_biology.py                 (config/full12_extpanel.yaml)
Writes <out>/donor_biology/*.csv, donor_biology_summary.txt, figures/paper/Fig_donor_biology.pdf/.png
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, pearsonr, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from llmanno.cli import _cfg, _out, _split                      # noqa: E402
from llmanno.markers import _looks_like_counts, load_clusters   # noqa: E402
from llmanno.standardize import CLASSES, standardize            # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config/full12_extpanel.yaml")
ap.add_argument("--datasets", nargs="*", default=None)
ap.add_argument("--min-nuclei", type=int, default=30)
ap.add_argument("--priority", nargs="*", default=["D3", "D4", "D6", "D7", "D8", "D1", "D2", "D5", "D9", "D10", "D11", "D12"],
                help="when a donor appears in several cohorts, keep it in the first cohort of this list")
ap.add_argument("--clinical", default="<path-to-your-data>",
                help="ROSMAP clinical table (projid, individualID, braaksc, cogdx): links donor IDs across ROSMAP cohorts")
ap.add_argument("--no-cache", action="store_true", help="rebuild clusters even if a cached copy exists")
args = ap.parse_args()

cfg = _cfg(args.config)
out = _out(cfg)
mcfg, seed, MP = cfg["markers"], cfg["project"]["seed"], cfg["optimize"]["min_cluster_purity"]
OD = out / "donor_biology"; OD.mkdir(exist_ok=True)
# obs columns per cohort (checked with scripts/inspect_obs.py). "clinical" = from the ROSMAP clinical table.
DONOR = {"D1": "id", "D2": "source_file", "D3": "projid", "D4": "projid", "D5": "Patient", "D6": "projid",
         "D7": "individualID", "D8": "individualID", "D9": "individualID", "D10": "individualID", "D11": "SampleID",
         "D12": "individualID"}
DX = {"D1": "Diagnosis", "D2": None, "D3": "clinical", "D4": "disease", "D5": "disease", "D6": "clinical",
      "D7": "Diagnosis", "D8": "Diagnosis", "D9": "Diagnosis", "D10": "Diagnosis", "D11": "Diagnosis", "D12": "Diagnosis"}
BRAAK = {"D1": "Braak", "D5": "braak", "D11": "Tangle.Stage"}       # ROSMAP cohorts: braaksc from the clinical table
log = []


def say(s=""):
    print(s, flush=True); log.append(s)


def pick(obs, preferred, cands, lo=2, hi=10 ** 6):
    for c in ([preferred] if preferred else []) + cands:
        if c and c in obs.columns and lo <= obs[c].nunique() <= hi:
            return c
    return None


def rebuild(info):
    """Same cell subset and clusters as llmanno.cli.cmd_markers + markers.cluster_and_markers; keeps obs."""
    import anndata as ad
    import scanpy as sc
    full = ad.read_h5ad(info["path"], backed="r")
    keep = np.ones(full.n_obs, dtype=bool)
    for col, val in (info.get("obs_filter") or {}).items():
        keep &= full.obs[col].astype(str).isin([str(v) for v in np.atleast_1d(val)]).to_numpy()
    keep &= full.obs[info["label_key"]].notna().to_numpy()
    if info.get("label_agree_with"):
        a1 = full.obs[info["label_key"]].astype(str).map(standardize)
        a2 = full.obs[info["label_agree_with"]].astype(str).map(standardize)
        keep &= (a1 == a2).to_numpy()
    idx = np.where(keep)[0]
    if len(idx) > mcfg["max_cells"]:
        idx = np.sort(np.random.default_rng(seed).choice(idx, mcfg["max_cells"], replace=False))
    a = full[idx].to_memory()
    full.file.close()
    if a.n_obs > mcfg["max_cells"]:
        a = a[np.sort(np.random.default_rng(seed).choice(a.n_obs, mcfg["max_cells"], replace=False))]
    a = a.copy()
    if _looks_like_counts(a.X):
        sc.pp.normalize_total(a, target_sum=1e4); sc.pp.log1p(a)
    sc.pp.highly_variable_genes(a, n_top_genes=min(mcfg["n_hvg"], a.n_vars - 1))
    h = a[:, a.var.highly_variable].copy()
    sc.pp.scale(h, max_value=10)
    n_pcs = min(mcfg["n_pcs"], h.n_vars - 1, h.n_obs - 1)
    sc.pp.pca(h, n_comps=n_pcs, random_state=seed)
    sc.pp.neighbors(h, n_pcs=n_pcs, random_state=seed)
    sc.tl.leiden(h, resolution=mcfg["leiden_resolution"], random_state=seed, flavor="igraph", n_iterations=2, directed=False)
    o = a.obs.copy()
    o["leiden"] = h.obs["leiden"].values
    sizes = o["leiden"].value_counts()
    o = o[o["leiden"].isin(sizes[sizes >= mcfg["min_cluster_size"]].index)].copy()
    o["leiden"] = "c" + o["leiden"].astype(str)
    return o


def cluster_labels(d):
    """cluster -> label for each labelling, from the held-out annotations of the split where d was held out."""
    res = {}
    for half, swap in (("main", False), ("swap", True)):
        if d not in _split(cfg, swap)[1]:
            continue
        for name, sub, lab in (("CellAPO", "check", "optimized"), ("Default", "resolve", "default"),
                               ("GPTCelltype", "resolve", "baseline")):
            f = out / "annotations" / f"{half}_{sub}" / f"{lab}_{d}.json"
            if f.exists():
                a = pd.DataFrame(json.loads(f.read_text()))
                res[name] = dict(zip(a["cluster"].astype(str), a["pred"]))
    return res


def props(df, col):
    x = df[df[col].isin(CLASSES)]
    t = pd.crosstab(x["_donor"], x[col]).reindex(columns=CLASSES, fill_value=0)
    t = t[t.sum(1) > 0]
    return t.div(t.sum(1), axis=0)


def ad_status(v):
    s = str(v).strip().lower()
    if not s or s in ("nan", "none"):
        return None
    if "mci" in s:
        return "MCI"
    if "other" in s or "unknown" in s:
        return None
    if any(k in s for k in ("control", "ctrl", "nci", "normal", "healthy", "unaffected", "non-ad", "nonad", "no ad", "not ad")):
        return "Control"
    if s in ("ad", "ad dementia") or "alzheimer" in s or "dementia" in s or s.startswith("ad") or " ad" in s:
        return "AD"
    return None


def braak_num(v):
    s = str(v).strip().upper().replace("BRAAK", "").replace("STAGE", "").strip()
    rom = {"0": 0, "I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6}
    if s in rom:
        return rom[s]
    try:
        f = float(s)
        return f if 0 <= f <= 6 else np.nan
    except ValueError:
        return np.nan


def norm_id(v):
    v = str(v).strip()
    v = v[:-2] if v.endswith(".0") else v
    return v.lstrip("0") or "0"


CL = None
if args.clinical and Path(args.clinical).exists():
    CL = pd.read_csv(args.clinical, usecols=["projid", "individualID", "braaksc", "cogdx"])
    CL["projid"] = CL["projid"].map(norm_id)
    ind2proj = dict(zip(CL["individualID"].astype(str).str.strip(), CL["projid"]))
    proj_braak = dict(zip(CL["projid"], CL["braaksc"]))
    # clinical consensus diagnosis: 1 = no cognitive impairment, 2-3 = MCI, 4-5 = AD dementia, 6 = other dementia
    proj_dx = dict(zip(CL["projid"], CL["cogdx"].map({1: "Control", 2: "MCI", 3: "MCI", 4: "AD", 5: "AD"})))
    say(f"ROSMAP clinical table: {len(CL)} donors")
else:
    say("WARNING: ROSMAP clinical table not found; ROSMAP donors cannot be linked across cohorts")

CACHE = OD / "cache"; CACHE.mkdir(exist_ok=True)
cells, donors_by_cohort, info_rows = [], {}, []
for d in (args.datasets or list(cfg["datasets"])):
    info = cfg["datasets"][d]
    labs = cluster_labels(d)
    if "CellAPO" not in labs:
        say(f"{d}: no held-out CellAPO annotations, skipped"); continue
    ref, _ = load_clusters(out / "markers" / f"{d}.json")
    cf = CACHE / f"{d}.pkl"
    if cf.exists() and not args.no_cache:
        o = pd.read_pickle(cf)
    else:
        o = rebuild(info); o.to_pickle(cf)
    n_obs = o["leiden"].value_counts()
    same = set(n_obs.index) == set(ref["cluster"].astype(str)) and all(
        int(n_obs[c]) == int(n) for c, n in zip(ref["cluster"].astype(str), ref["n_cells"]) if c in n_obs.index)
    dk = DONOR.get(d) if DONOR.get(d) in o.columns else pick(
        o, None, ["projid", "individualID", "donor_id", "donor", "Patient", "SampleID", "id"], lo=3, hi=5000)
    dxc = DX.get(d) if (DX.get(d) == "clinical" or DX.get(d) in o.columns) else (
        info.get("diagnosis_key") if info.get("diagnosis_key") in o.columns else None)
    bkc = BRAAK.get(d) if BRAAK.get(d) in o.columns else (info.get("braak_key") if info.get("braak_key") in o.columns else None)
    if dk is None:
        say(f"{d}: no donor column found, skipped"); continue
    rosmap = str(info.get("source", "")).upper() == "ROSMAP"
    rid = o[dk].astype(str).str.strip()
    pur = dict(zip(ref["cluster"].astype(str), ref["purity"].astype(float)))
    if rosmap and CL is not None:
        proj = rid.map(norm_id) if dk == "projid" else rid.map(ind2proj)
        linked = proj.notna() & proj.isin(set(CL["projid"]))
        # linked ROSMAP donors get one shared ID (ROS:<projid>) in every cohort; unlinked ones stay cohort-specific
        donor = np.where(linked, "ROS:" + proj.astype(str), d + ":" + rid)
        dx = proj.map(proj_dx) if (dxc == "clinical" or dxc is None) else o[dxc].map(ad_status)
        braak = pd.to_numeric(proj.map(proj_braak), errors="coerce")
        n_link = pd.Series(donor).str.startswith("ROS:").groupby(rid.values).first().mean()
        bk, dxk = "braaksc (clinical)", ("cogdx (clinical)" if (dxc == "clinical" or dxc is None) else dxc)
    else:
        donor = (d + ":" + rid).values
        dxk = dxc if dxc != "clinical" else None
        bk = bkc
        dx = o[dxk].map(ad_status) if dxk else pd.Series([None] * len(o), index=o.index)
        braak = o[bk].map(braak_num) if bk else pd.Series(np.nan, index=o.index)
        n_link = np.nan
    c = pd.DataFrame({"_donor": np.asarray(donor), "cluster": o["leiden"].values,
                      "Expert": o[info["label_key"]].astype(str).map(standardize).values})
    for name, m in labs.items():
        c[name] = c["cluster"].map(m)
    c["purity"] = c["cluster"].map(pur)
    c["dataset"] = d
    c["dx"] = np.asarray(dx, dtype=object)
    c["braak"] = np.asarray(braak, dtype=float)
    cells.append(c)
    donors_by_cohort[d] = set(c["_donor"])
    g = c.groupby("_donor")["dx"].first()
    info_rows.append({"dataset": d, "name": info["name"], "rosmap": rosmap, "clusters_identical": same, "donor_key": dk,
                      "diagnosis": dxk, "braak": bk, "nuclei": len(c), "donors": c["_donor"].nunique(),
                      "donors_AD": int((g == "AD").sum()), "donors_control": int((g == "Control").sum()),
                      "donors_with_braak": int(c.groupby("_donor")["braak"].first().notna().sum()),
                      "rosmap_linked_fraction": n_link})
    say(f"{d} {info['name']}: {len(c)} nuclei, {c['_donor'].nunique()} donors ({dk}"
        + (f", {n_link:.0%} linked to ROSMAP projid" if rosmap and CL is not None else "") + f"); "
        f"AD {int((g == 'AD').sum())} / control {int((g == 'Control').sum())} donors (diagnosis: {dxk}); braak: {bk}; "
        f"clusters identical to markers stage: {same}")
C = pd.concat(cells, ignore_index=True)
pd.DataFrame(info_rows).to_csv(OD / "cohorts.csv", index=False)

# ---- donor overlap between cohorts ----
ds = list(donors_by_cohort)
ov = pd.DataFrame(0, index=ds, columns=ds)
for a_ in ds:
    for b_ in ds:
        ov.loc[a_, b_] = len(donors_by_cohort[a_] & donors_by_cohort[b_])
ov.to_csv(OD / "donor_overlap.csv")
pairs = [(a_, b_, ov.loc[a_, b_]) for i, a_ in enumerate(ds) for b_ in ds[i + 1:] if ov.loc[a_, b_] > 0]
say("\n== Donor overlap between cohorts (same ROSMAP projid) ==")
say("\n".join(f"  {a_} & {b_}: {n} shared donors" for a_, b_, n in pairs) if pairs else "  none detected")
order = [d for d in args.priority if d in ds] + [d for d in ds if d not in args.priority]
IS_ROS = {r["dataset"]: r["rosmap"] for r in info_rows}
seen, uniq = set(), {}
for d in order:
    # ROSMAP donors that could not be linked to a projid are left out of pooled tests (they might be duplicates)
    ok_ids = {x for x in donors_by_cohort[d] if x.startswith("ROS:") or not IS_ROS[d]}
    uniq[d] = ok_ids - seen
    seen |= ok_ids
say("Unique donors used for pooled tests (each donor counted once): "
    + ", ".join(f"{d} {len(uniq[d])}/{len(donors_by_cohort[d])}" for d in order)
    + f"; total {sum(len(v) for v in uniq.values())}")

# ---- per donor proportions ----
LAB = ["Expert", "CellAPO", "Default", "GPTCelltype"]
P = {}
for d, x in C.groupby("dataset"):
    big = x["_donor"].value_counts()
    x = x[x["_donor"].isin(big[big >= args.min_nuclei].index)]
    for lab in LAB:
        if lab in x:
            P[(d, lab)] = props(x, lab)
    meta = x.groupby("_donor").agg(dx=("dx", "first"), braak=("braak", "first"))
    P[(d, "meta")] = meta

# 1. agreement of donor proportions with expert labels
agree = []
for d in C.dataset.unique():
    if (d, "Expert") not in P:
        continue
    E = P[(d, "Expert")]
    for lab in LAB[1:]:
        if (d, lab) not in P:
            continue
        L = P[(d, lab)].reindex(E.index)
        for cl in CLASSES:
            e, l = E[cl].values, L[cl].values
            if len(e) >= 5 and np.std(e) > 0 and np.std(l) > 0:
                agree.append({"dataset": d, "labels": lab, "class": cl, "donors": len(e), "pearson_r": pearsonr(e, l)[0],
                              "mean_abs_diff": float(np.mean(np.abs(e - l)))})
A = pd.DataFrame(agree)
A.to_csv(OD / "proportion_agreement.csv", index=False)
say("\n== 1 · Donor cell-class proportions: agreement with expert labels (median over cohorts) ==")
say(A.groupby(["labels", "class"]).pearson_r.median().unstack("labels").reindex(CLASSES).round(3).to_string())
say("Mean absolute difference in proportion (all classes, cohorts): "
    + ", ".join(f"{k} {v:.3f}" for k, v in A.groupby("labels").mean_abs_diff.mean().items()))


# 2. disease effects per cohort
def effects(Pr, meta):
    rows = []
    m = meta.reindex(Pr.index)
    for cl in CLASSES:
        v = Pr[cl]
        ad_, ct = v[m.dx == "AD"], v[m.dx == "Control"]
        if len(ad_) >= 3 and len(ct) >= 3:
            eps = 1e-3
            rows.append({"class": cl, "test": "AD vs control", "effect": float(np.log2((ad_.median() + eps) / (ct.median() + eps))),
                         "P": float(mannwhitneyu(ad_, ct).pvalue), "n": len(ad_) + len(ct)})
        b = m.braak.astype(float)
        ok = b.notna()
        if ok.sum() >= 8 and b[ok].nunique() >= 3 and v[ok].std() > 0:
            r, p = spearmanr(v[ok], b[ok])
            rows.append({"class": cl, "test": "Braak (Spearman)", "effect": float(r), "P": float(p), "n": int(ok.sum())})
    return rows


E_rows = []
for d in C.dataset.unique():
    meta = P[(d, "meta")]
    for lab in LAB:
        if (d, lab) in P:
            for r in effects(P[(d, lab)], meta):
                E_rows.append({"dataset": d, "labels": lab, **r})
# pooled, unique donors (each donor once)
pool = []
for d in C.dataset.unique():
    if (d, "Expert") not in P:
        continue
    keep = [x for x in P[(d, "Expert")].index if x in uniq.get(d, set())]
    pool.append((d, keep))
for lab in LAB:
    prs = [P[(d, lab)].loc[[k for k in keep if k in P[(d, lab)].index]] for d, keep in pool if (d, lab) in P]
    mts = [P[(d, "meta")].loc[keep] for d, keep in pool if (d, lab) in P]
    if prs:
        Pr = pd.concat(prs); Pr.index = [f"{i}_{j}" for i, j in enumerate(Pr.index)]
        Mt = pd.concat(mts); Mt.index = Pr.index
        for r in effects(Pr, Mt):
            E_rows.append({"dataset": "POOLED (unique donors)", "labels": lab, **r})
EF = pd.DataFrame(E_rows)
EF.to_csv(OD / "disease_effects.csv", index=False)

say("\n== 2 · Disease effects: expert labels vs label-derived proportions ==")
comp = []
for lab in LAB[1:]:
    w = EF[EF.labels.isin(["Expert", lab]) & (EF.dataset != "POOLED (unique donors)")].pivot_table(
        index=["dataset", "test", "class"], columns="labels", values=["effect", "P"])
    w = w.dropna()
    if not len(w):
        continue
    e, l = w["effect"]["Expert"], w["effect"][lab]
    sig = w["P"]["Expert"] < 0.05
    rep = sig & (np.sign(e) == np.sign(l)) & (w["P"][lab] < 0.05)
    comp.append({"labels": lab, "effects compared": len(w), "same direction": f"{int((np.sign(e) == np.sign(l)).sum())}/{len(w)}",
                 "r (effect sizes)": round(pearsonr(e, l)[0], 3) if len(w) > 2 else np.nan,
                 "significant expert findings": int(sig.sum()), "reproduced (same sign, P<0.05)": int(rep.sum()),
                 "new significant (not in expert)": int(((w["P"][lab] < 0.05) & ~sig).sum())})
CP = pd.DataFrame(comp)
CP.to_csv(OD / "effect_agreement.csv", index=False)
say(CP.to_string(index=False))
pooled = EF[EF.dataset == "POOLED (unique donors)"]
if len(pooled):
    say("\nPooled over cohorts, each donor counted once (effect: log2 AD/control or Spearman rho; P):")
    pv = pooled.pivot_table(index=["test", "class"], columns="labels", values=["effect", "P"])
    say(pv.round(4).to_string())

# 3. cohort-adjusted pooled tests (each donor once) + Holm correction
#    AD vs control: within-cohort rank of the proportion regressed on AD status with cohort fixed effects (OLS t-test).
#    Braak: partial Spearman = Pearson of within-cohort ranks of proportion and Braak stage.
from scipy.stats import t as tdist   # noqa: E402


def holm(ps):
    ps = np.asarray(ps, float); out = np.full(len(ps), np.nan); ok = ~np.isnan(ps)
    idx = np.argsort(ps[ok]); m = ok.sum(); adj = np.empty(m); run = 0.0
    for k, i in enumerate(idx):
        run = max(run, min(1.0, (m - k) * ps[ok][i])); adj[i] = run
    out[ok] = adj
    return out


def adjusted(lab):
    frames = []
    for d, keep in pool:
        if (d, lab) not in P:
            continue
        pr = P[(d, lab)].reindex(keep).dropna(how="all")
        mt = P[(d, "meta")].reindex(pr.index)
        f = pr.copy(); f["dx"] = mt["dx"].values; f["braak"] = mt["braak"].astype(float).values; f["cohort"] = d
        frames.append(f)
    if not frames:
        return []
    F = pd.concat(frames)
    rows = []
    for cl in CLASSES:
        # AD vs control, cohort fixed effects; only cohorts that have both groups
        g = F[F.dx.isin(["AD", "Control"])].copy()
        g = g[g.groupby("cohort").dx.transform("nunique") == 2]
        if len(g) >= 10 and g[cl].std() > 0:
            y = g.groupby("cohort")[cl].rank(pct=True).values
            X = np.column_stack([(g.dx == "AD").astype(float).values] + [(g.cohort == c).astype(float).values for c in g.cohort.unique()])
            beta, *_ = np.linalg.lstsq(X, y, rcond=None)
            res = y - X @ beta; dof = len(y) - X.shape[1]
            se = np.sqrt((res @ res / dof) * np.linalg.pinv(X.T @ X)[0, 0])
            tv = beta[0] / se if se > 0 else np.nan
            rows.append({"class": cl, "test": "AD vs control (cohort-adjusted)", "effect": float(beta[0]),
                         "P": float(2 * tdist.sf(abs(tv), dof)) if np.isfinite(tv) else np.nan, "n": len(y),
                         "cohorts": g.cohort.nunique()})
        b = F[F.braak.notna()].copy()
        b = b[b.groupby("cohort").braak.transform("nunique") >= 3]
        if len(b) >= 10 and b[cl].std() > 0:
            ry = b.groupby("cohort")[cl].rank(pct=True) - 0.5
            rx = b.groupby("cohort")["braak"].rank(pct=True) - 0.5
            if ry.std() > 0 and rx.std() > 0:
                r, pv = pearsonr(rx, ry)
                rows.append({"class": cl, "test": "Braak (cohort-adjusted)", "effect": float(r), "P": float(pv), "n": len(b),
                             "cohorts": b.cohort.nunique()})
    return rows


AD_rows = []
for lab in LAB:
    for r in adjusted(lab):
        AD_rows.append({"labels": lab, **r})
ADJ = pd.DataFrame(AD_rows)
for lab in LAB:
    m = ADJ.labels == lab
    ADJ.loc[m, "P_holm"] = holm(ADJ.loc[m, "P"].values)
ADJ.to_csv(OD / "pooled_cohort_adjusted.csv", index=False)
say("\n== 3 · Pooled, each donor once, COHORT-ADJUSTED, Holm-corrected over all tests of one labelling ==")
say("cohorts used: AD vs control " + str(ADJ[ADJ.test.str.startswith("AD")].cohorts.max())
    + ", Braak " + str(ADJ[ADJ.test.str.startswith("Braak")].cohorts.max()))
say(ADJ.pivot_table(index=["test", "class"], columns="labels", values=["effect", "P_holm"]).round(4).to_string())
W = ADJ.pivot_table(index=["test", "class"], columns="labels", values=["effect", "P_holm"])
for alpha, nm in ((0.05, "Holm P<0.05"),):
    es = W["P_holm"]["Expert"] < alpha
    say(f"Expert findings ({nm}): {int(es.sum())}")
    for lab in LAB[1:]:
        if lab not in W["effect"]:
            continue
        same = np.sign(W["effect"]["Expert"]) == np.sign(W["effect"][lab])
        rep = es & same & (W["P_holm"][lab] < alpha)
        new = (W["P_holm"][lab] < alpha) & ~es
        say(f"  {lab}: reproduced {int(rep.sum())}/{int(es.sum())}; extra significant (not in expert) {int(new.sum())}"
            + (f" -> {', '.join(f'{a}|{b}' for a, b in W.index[new])}" if new.any() else ""))

# 4. check of CellAPO Peri/VLMC (nuclei counts only)
say("\n== 4 · Peri/VLMC check: expert label of nuclei that CellAPO called VLMC/Per, and vice versa (all cohorts) ==")
x = C[C["CellAPO"] == "VLMC/Per"]
say("CellAPO VLMC/Per nuclei by expert label: " + ", ".join(f"{k} {v}" for k, v in x["Expert"].value_counts().items()))
y = C[C["Expert"] == "VLMC/Per"]
say("Expert VLMC/Per nuclei by CellAPO label: " + ", ".join(f"{k} {v}" for k, v in y["CellAPO"].fillna("none").value_counts().items()))
say("Cohorts with CellAPO VLMC/Per clusters: " + ", ".join(f"{k} {v}" for k, v in x.groupby("dataset").cluster.nunique().items()))

# ---- effect-size agreement of the cohort-adjusted pooled tests ----
say("\n== 5 · Cohort-adjusted pooled effects: agreement with expert effects ==")
EA = []
for lab in LAB[1:]:
    w = ADJ[ADJ.labels.isin(["Expert", lab])].pivot_table(index=["test", "class"], columns="labels", values="effect").dropna()
    if lab not in w or len(w) < 3:
        continue
    EA.append({"labels": lab, "tests": len(w), "r": round(pearsonr(w["Expert"], w[lab])[0], 3),
               "same direction": f"{int((np.sign(w['Expert']) == np.sign(w[lab])).sum())}/{len(w)}",
               "mean |difference|": round(float(np.mean(np.abs(w["Expert"] - w[lab]))), 4),
               "classes not measurable": int(len(CLASSES) * 2 - len(w))})
EA = pd.DataFrame(EA)
EA.to_csv(OD / "pooled_adjusted_effect_agreement.csv", index=False)
say(EA.to_string(index=False))

# ---- figures ----
import matplotlib                                   # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                     # noqa: E402
MM = 1 / 25.4
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 6,
                     "axes.titlesize": 6.5, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.5,
                     "xtick.major.width": 0.5, "ytick.major.width": 0.5, "pdf.fonttype": 42, "savefig.dpi": 600})
COL = {"CellAPO": "#7F2704", "Default": "#8C8C8C", "GPTCelltype": "#C6C6C6"}
CLN = {"Exc": "Exc", "Inh": "Inh", "Oli": "Oligo", "OPC": "OPC", "Ast": "Astro", "Mic": "Micro", "End": "Endo", "VLMC/Per": "Peri/VLMC"}
FD = Path("results_full12/figures/paper"); FD.mkdir(parents=True, exist_ok=True)

# main figure: a = donor proportions agreement per class; b-d = cohort-adjusted disease effects vs expert
fig = plt.figure(figsize=(183 * MM, 58 * MM))
gs = fig.add_gridspec(1, 4, width_ratios=[1.35, 1, 1, 1], wspace=0.45)
ax = fig.add_subplot(gs[0])
med = A.groupby(["class", "labels"]).pearson_r.median().unstack().reindex(CLASSES)
x = np.arange(len(CLASSES)); bw = 0.27
for i, lab in enumerate(["GPTCelltype", "Default", "CellAPO"]):
    v = med[lab].values if lab in med else np.full(len(CLASSES), np.nan)
    ax.bar(x + (i - 1) * bw, np.nan_to_num(v, nan=0), bw, color=COL[lab], label=lab, edgecolor="none")
    for j in np.where(np.isnan(v))[0]:
        ax.text(x[j] + (i - 1) * bw, 0.02, "×", ha="center", va="bottom", fontsize=5, color=COL[lab] if lab != "GPTCelltype" else "#888")
ax.set_xticks(x, [CLN[c] for c in CLASSES], rotation=45, ha="right"); ax.set_ylim(0, 1.05)
ax.set_ylabel("Donor proportions vs expert\n(median Pearson r over cohorts)")
ax.legend(frameon=False, fontsize=5.5, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, handlelength=1, columnspacing=0.8)
ax.text(-0.32, 1.13, "a", transform=ax.transAxes, fontsize=8, fontweight="bold")
for k, lab in enumerate(["CellAPO", "Default", "GPTCelltype"]):
    ax = fig.add_subplot(gs[k + 1])
    w = ADJ[ADJ.labels.isin(["Expert", lab])].pivot_table(index=["test", "class"], columns="labels", values="effect").dropna()
    if lab not in w or len(w) < 3:
        ax.set_axis_off(); continue
    lim = float(np.nanmax(np.abs(w.values))) * 1.15
    ax.plot([-lim, lim], [-lim, lim], color="#999", lw=0.5, ls=":")
    ax.axhline(0, color="#ddd", lw=0.4, zorder=0); ax.axvline(0, color="#ddd", lw=0.4, zorder=0)
    for (tst, cl), row in w.iterrows():
        mk = "o" if tst.startswith("AD") else "^"
        ax.scatter(row["Expert"], row[lab], s=12, marker=mk, color=COL[lab], edgecolor="#333" if lab == "GPTCelltype" else "none",
                   linewidth=0.3)
    r = pearsonr(w["Expert"], w[lab])[0]
    same = int((np.sign(w["Expert"]) == np.sign(w[lab])).sum())
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_title(f"{lab}\nr = {r:.2f}; same sign {same}/{len(w)}", pad=3)
    ax.set_xlabel("Effect, expert labels")
    if k == 0:
        ax.set_ylabel("Effect, predicted labels")
        ax.text(-0.42, 1.13, "b", transform=ax.transAxes, fontsize=8, fontweight="bold")
        ax.scatter([], [], marker="o", s=10, color="#555", label="AD vs control")
        ax.scatter([], [], marker="^", s=10, color="#555", label="Braak stage")
        ax.legend(frameon=False, fontsize=5, loc="upper left", handletextpad=0.2, borderaxespad=0.1)
for e in ("pdf", "png"):
    fig.savefig(FD / f"Fig_donor_biology.{e}", bbox_inches="tight")
plt.close(fig)

# supplementary: per-cohort effects (log2 AD/control of medians and Spearman rho per cohort)
fig, axs = plt.subplots(1, 3, figsize=(183 * MM, 60 * MM), gridspec_kw={"wspace": 0.35})
for ax, lab in zip(axs, ["CellAPO", "Default", "GPTCelltype"]):
    w = EF[EF.labels.isin(["Expert", lab]) & (EF.dataset != "POOLED (unique donors)")].pivot_table(
        index=["dataset", "test", "class"], columns="labels", values="effect").dropna()
    if lab not in w:
        ax.set_axis_off(); continue
    ax.scatter(w["Expert"], w[lab], s=6, color=COL[lab], edgecolor="#333" if lab == "GPTCelltype" else "none", linewidth=0.3)
    lim = np.nanmax(np.abs(w.values)) * 1.05
    ax.plot([-lim, lim], [-lim, lim], "k:", lw=0.5); ax.axhline(0, color="#ccc", lw=0.4); ax.axvline(0, color="#ccc", lw=0.4)
    r = pearsonr(w["Expert"], w[lab])[0] if len(w) > 2 else np.nan
    same = int((np.sign(w["Expert"]) == np.sign(w[lab])).sum())
    ax.set_title(f"{lab} labels\nr = {r:.2f}; same direction {same}/{len(w)}")
    ax.set_xlabel("Disease effect per cohort, expert labels"); ax.set_ylabel(f"Disease effect per cohort, {lab} labels")
for e in ("pdf", "png"):
    fig.savefig(FD / f"FigS_donor_biology_per_cohort.{e}", bbox_inches="tight")
plt.close(fig)
(OD / "donor_biology_summary.txt").write_text("\n".join(log) + "\n")
say(f"\nok: tables in {OD}, figures {FD}/Fig_donor_biology.png and FigS_donor_biology_per_cohort.png")
