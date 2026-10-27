"""M4 · Marker-score baselines without an LLM, on the same held-out clusters and the same inputs.

Question a reviewer will ask: "could simple marker scoring reach the same accuracy without an LLM?"
All rules are fixed a priori (textbook genes), never tuned on any cohort, and never look at the reference labels.
Genes that only appear in the reference label NAMES (e.g. LINC02306, IL1RAPL2, DPP10) are not used.

L1 (8 classes, brain) and lung
  panel-argmax   fixed canonical panel (2 genes per class, % of nuclei expressing per cluster): argmax of the mean %.
  marker-overlap the cluster's ranked marker list (top 50, the list the LLM sees) vs a textbook list per class,
                 rank-weighted (gene at rank k adds 1/log2(k+1)); argmax.   (brain only)
  combined       panel score + overlap score scaled to 0-1; argmax.          (brain only)
L2 (23 subtypes) and L3 (5 glial states): hierarchical, as an expert would do it
  step 1  parent class (Exc / Inh / Ast / Oli / OPC / Mic / vascular / immune; L3: Mic / Ast) from parent genes,
  step 2  child = argmax among the children of that parent. Panel scores are z-scored across the clusters of the
          cohort first (relative enrichment, as in scType), because state / subtype genes are often expressed by
          every cluster of the parent class.

Compared with CellAPO (L1: optimized+check; L2/L3: optimized), the Default prompt and the GPTCelltype prompt.
Reads markers/<D>.json, saved score tables and annotations only; CPU, seconds, no LLM.
  python scripts/marker_baseline.py                              brain L1   (config/full12_extpanel.yaml)
  python scripts/marker_baseline.py config/hlca.yaml             lung
  python scripts/marker_baseline.py config/full12_l2v2.yaml      L2 subtypes
  python scripts/marker_baseline.py config/full12_l3.yaml        L3 glial states (also config/full12_l3_donor.yaml)
Writes <out>/marker_baseline_scores.csv, marker_baseline_per_class.csv, marker_baseline_summary.txt
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from llmanno.cli import _cfg, _out, _split   # noqa: E402

cfg = _cfg(sys.argv[1] if len(sys.argv) > 1 else "config/full12_extpanel.yaml")   # activates lung before imports below
LEVEL = cfg.get("level", "L1")
LEVEL = LEVEL if LEVEL in ("L2", "L3") else "L1"   # lung is flat like L1
if LEVEL == "L2":
    from llmanno.level2 import activate
    activate()
elif LEVEL == "L3":
    from llmanno.level3 import activate
    activate()
from llmanno import lung                       # noqa: E402
from llmanno import standardize as st          # noqa: E402
from llmanno.markers import load_clusters      # noqa: E402
from llmanno.scoring import per_class, score   # noqa: E402

CLASSES = list(st.CLASSES)
out, MP = _out(cfg), cfg["optimize"]["min_cluster_purity"]
TOPN = 50
L1_TEXT = {
    "Exc": ["SLC17A7", "SATB2", "CAMK2A", "NRGN", "SLC17A6", "CUX2", "RORB", "TBR1", "LDB2"],
    "Inh": ["GAD1", "GAD2", "SLC32A1", "SST", "PVALB", "VIP", "LAMP5", "ADARB2", "LHX6"],
    "Oli": ["MBP", "MOBP", "PLP1", "MOG", "MAG", "ST18", "OPALIN", "CNP", "ERMN"],
    "OPC": ["PDGFRA", "CSPG4", "VCAN", "OLIG1", "OLIG2", "PCDH15", "MEGF11", "GPR17", "BCAN"],
    "Ast": ["AQP4", "GJA1", "GFAP", "SLC1A2", "SLC1A3", "ALDH1L1", "ADGRV1", "SLC4A4", "GPC5"],
    "Mic": ["P2RY12", "CSF1R", "CX3CR1", "C3", "TMEM119", "PTPRC", "APBB1IP", "DOCK8", "CD74"],
    "End": ["CLDN5", "FLT1", "VWF", "PECAM1", "ABCB1", "ATP10A", "MECOM", "ITM2A", "SLC2A1"],
    "VLMC/Per": ["PDGFRB", "DCN", "COL1A2", "LUM", "RGS5", "KCNJ8", "ABCC9", "NOTCH3", "CEMIP"]}

if LEVEL == "L1":
    HIER = False
    PANEL = lung.CHECK_GENES if lung.ACTIVE else {
        "Exc": ["SLC17A7", "SATB2"], "Inh": ["GAD1", "GAD2"], "Oli": ["MBP", "MOBP"], "OPC": ["PDGFRA", "CSPG4"],
        "Ast": ["AQP4", "GJA1"], "Mic": ["P2RY12", "CSF1R"], "End": ["CLDN5", "FLT1"], "VLMC/Per": ["PDGFRB", "DCN"]}
    TEXT = None if lung.ACTIVE else L1_TEXT
elif LEVEL == "L2":
    HIER = True
    PARENT = {**{c: "Exc" for c in ["L2/3 IT", "L4/5 IT", "L6 IT", "L5 ET", "L5/6 NP", "L6 CT", "L6b"]},
              **{c: "Inh" for c in ["PVALB", "Chandelier", "SST", "VIP", "LAMP5", "PAX6"]},
              "Ast": "Ast", "Oli": "Oli", "OPC": "OPC", "Mic": "Mic",
              "End": "Vasc", "Per": "Vasc", "SMC": "Vasc", "Fib": "Vasc", "T cell": "Imm", "CAM": "Imm"}
    # parent genes: panel genes measured in the L2 markers stage (config panel_genes) / textbook lists for overlap
    PARENT_PANEL = {"Exc": ["SLC17A7"], "Inh": ["GAD1", "GAD2"], "Ast": ["AQP4"], "Oli": ["MBP"], "OPC": ["PDGFRA"],
                    "Mic": ["P2RY12"], "Vasc": ["CLDN5", "PDGFRB", "ACTA2", "DCN"], "Imm": ["CD3E", "MRC1"]}
    PARENT_TEXT = {**{k: v for k, v in L1_TEXT.items() if k in ("Exc", "Inh", "Ast", "Oli", "OPC", "Mic")},
                   "Vasc": ["CLDN5", "FLT1", "VWF", "PDGFRB", "RGS5", "ACTA2", "MYH11", "DCN", "COL1A2", "LUM"],
                   "Imm": ["CD3E", "CD247", "IL7R", "MRC1", "F13A1", "LYVE1"]}
    PANEL = {"L2/3 IT": ["CUX2"], "L4/5 IT": ["RORB"], "L6 IT": ["THEMIS"], "L5 ET": ["FEZF2"], "L5/6 NP": ["TSHZ2"],
             "L6 CT": ["FOXP2"], "L6b": [], "PVALB": ["PVALB"], "Chandelier": [], "SST": ["SST"], "VIP": ["VIP"],
             "LAMP5": ["LAMP5"], "PAX6": ["PAX6"], "Ast": ["AQP4"], "Oli": ["MBP"], "OPC": ["PDGFRA"], "Mic": ["P2RY12"],
             "End": ["CLDN5"], "Per": ["PDGFRB"], "SMC": ["ACTA2"], "Fib": ["DCN"], "T cell": ["CD3E"], "CAM": ["MRC1"]}
    TEXT = {"L2/3 IT": ["CUX2", "LINC00507", "CBLN2"], "L4/5 IT": ["RORB", "RSPO1"], "L6 IT": ["THEMIS", "CARTPT"],
            "L5 ET": ["FEZF2", "POU3F1", "BCL11B"], "L5/6 NP": ["TSHZ2", "NXPH2"], "L6 CT": ["FOXP2", "SYT6", "TLE4"],
            "L6b": ["CCN2", "CTGF", "NXPH4", "CPLX3"], "PVALB": ["PVALB", "TAC1", "KCNS3"], "Chandelier": ["UNC5B", "PTHLH"],
            "SST": ["SST", "NPY", "CHODL"], "VIP": ["VIP", "CRH"], "LAMP5": ["LAMP5", "NDNF"], "PAX6": ["PAX6"],
            "Ast": ["AQP4", "GFAP", "SLC1A2"], "Oli": ["MBP", "MOBP", "PLP1"], "OPC": ["PDGFRA", "VCAN", "CSPG4"],
            "Mic": ["P2RY12", "CSF1R", "CX3CR1"], "End": ["CLDN5", "FLT1", "VWF"], "Per": ["PDGFRB", "RGS5", "KCNJ8"],
            "SMC": ["ACTA2", "MYH11", "TAGLN"], "Fib": ["DCN", "COL1A2", "LUM"], "T cell": ["CD3E", "CD247", "IL7R"],
            "CAM": ["MRC1", "F13A1", "LYVE1"]}
else:   # L3
    HIER = True
    PARENT = {"Mic homeo": "Mic", "Mic prolif": "Mic", "Mic stress": "Mic", "Ast reactive": "Ast", "Ast homeo": "Ast"}
    PARENT_PANEL = {"Mic": ["P2RY12", "CX3CR1"], "Ast": ["AQP4", "SLC1A2"]}
    PARENT_TEXT = {"Mic": L1_TEXT["Mic"], "Ast": L1_TEXT["Ast"]}
    PANEL = {"Mic homeo": ["P2RY12", "CX3CR1", "TMEM119"], "Mic prolif": ["MKI67", "TOP2A"],
             "Mic stress": ["DUSP1", "FOS", "HSPA1A"], "Ast reactive": ["CHI3L1", "SERPINA3", "VIM", "GFAP"],
             "Ast homeo": ["GRM3", "SLC1A2"]}
    TEXT = {"Mic homeo": ["P2RY12", "CX3CR1", "TMEM119", "P2RY13", "GPR34", "SELPLG"],
            "Mic prolif": ["MKI67", "TOP2A", "CENPF", "ASPM", "TPX2", "NUSAP1"],
            "Mic stress": ["DUSP1", "FOS", "JUN", "HSPA1A", "HSPA1B", "EGR1", "IER2"],
            "Ast reactive": ["CHI3L1", "SERPINA3", "VIM", "GFAP", "CD44", "OSMR", "C3"],
            "Ast homeo": ["GRM3", "SLC1A2", "GJA1", "SLC4A4"]}


def mean_pct(p, gs):
    v = [p.get(g) for g in gs if g in p]
    return float(np.mean(v)) if v else np.nan


def overlap(markers, gs):
    rank = {g: k for k, g in enumerate(list(markers)[:TOPN], start=1)}
    return float(sum(1 / np.log2(rank[g] + 1) for g in gs if g in rank))


def argmax(s):
    s = {k: v for k, v in s.items() if np.isfinite(v)}
    return max(s, key=s.get) if s and max(s.values()) > 0 else "Unknown"


def marg(s):
    v = sorted([x for x in s.values() if np.isfinite(x)], reverse=True)
    return float(v[0] - v[1]) if len(v) > 1 else (float(v[0]) if v else 0.0)


MARGINS = []   # margin (top - second score) of the last prediction call, per cluster: rule confidence


def flat_predict(df, method):
    pred = []
    MARGINS.clear()
    for r in df.itertuples(index=False):
        p = r.panel if isinstance(r.panel, dict) else {}
        ps = {c: mean_pct(p, gs) for c, gs in PANEL.items()}
        os_ = {c: overlap(r.markers, gs) for c, gs in TEXT.items()} if TEXT else {}
        if method == "panel-argmax":
            sc = ps
        elif method == "marker-overlap":
            sc = os_
        else:
            mx = max(os_.values()) or 1.0
            sc = {c: np.nan_to_num(ps[c]) + os_[c] / mx for c in CLASSES}
        pred.append(argmax(sc)); MARGINS.append(marg(sc))
    return pred


def hier_predict(df, method):
    P = pd.DataFrame([r if isinstance(r, dict) else {} for r in df["panel"]])
    Z = (P - P.mean()) / P.std(ddof=0).replace(0, np.nan)          # relative enrichment across clusters of this cohort
    pred = []
    MARGINS.clear()
    for i, r in enumerate(df.itertuples(index=False)):
        raw, z = P.iloc[i].to_dict(), Z.iloc[i].to_dict()
        par_p = {k: mean_pct(raw, gs) for k, gs in PARENT_PANEL.items()}
        ch_p = {c: mean_pct(z, gs) if gs else np.nan for c, gs in PANEL.items()}
        ch_o = {c: overlap(r.markers, gs) for c, gs in TEXT.items()}
        # parent evidence from the marker list = parent genes + the best child list of that parent
        # (a cluster's DE list vs the other clusters often shows only the child genes)
        par_o = {k: overlap(r.markers, gs) + max(ch_o[c] for c in CLASSES if PARENT[c] == k) for k, gs in PARENT_TEXT.items()}
        if method == "panel-argmax":
            par, ch = argmax(par_p), ch_p
        elif method == "marker-overlap":
            par, ch = argmax(par_o), ch_o
        else:
            mo, mc = max(par_o.values()) or 1.0, max(ch_o.values()) or 1.0
            par = argmax({k: np.nan_to_num(par_p[k]) + par_o[k] / mo for k in PARENT_PANEL})
            ch = {c: np.nan_to_num(ch_p[c]) + ch_o[c] / mc for c in CLASSES}
        kids = {c: ch[c] for c in CLASSES if PARENT[c] == par}
        kids = {c: v for c, v in kids.items() if np.isfinite(v)}
        MARGINS.append(marg(kids) if len(kids) > 1 else 1.0)
        if len(kids) == 1:
            pred.append(next(iter(kids)))
        elif kids:
            best = max(kids, key=kids.get)
            pred.append(best if method != "marker-overlap" or kids[best] > 0 else "Unknown")
        else:
            pred.append("Unknown")
    return pred


methods = ["panel-argmax"] + ([] if (LEVEL == "L1" and lung.ACTIVE) else ["marker-overlap", "combined"])
CAPO = "optimized+check" if LEVEL == "L1" else "optimized"
rows, pcs, mcn, hyb = [], [], [], []
for half, swap in (("main", False), ("swap", True)):
    _, test_ids = _split(cfg, swap)
    for d in test_ids:
        f = out / "markers" / f"{d}.json"
        if not f.exists():
            print(f"{d}: markers file missing"); continue
        df, _ = load_clusters(f)
        if "panel" not in df:
            print(f"{d}: no panel in markers file"); continue
        # CellAPO answers per cluster (for a paired cluster-level test)
        af = out / "annotations" / (f"{half}_check" if LEVEL == "L1" else f"{half}_resolve") / f"optimized_{d}.json"
        capo = dict(zip(*[pd.DataFrame(json.loads(af.read_text()))[k].astype(str) for k in ("cluster", "pred")])) \
            if af.exists() else {}
        for m in methods:
            pr = hier_predict(df, m) if HIER else flat_predict(df, m)
            a = df.assign(pred=pr, repeat_agreement=1.0, margin=list(MARGINS))
            s = score(a, MP)
            rows.append({"half": half, "dataset": d, "prompt": m, "accuracy": s.get("accuracy"), "macro_f1": s.get("macro_f1"),
                         "n_clusters": s.get("n_clusters")})
            pcs.append(per_class(a, MP).assign(prompt=m, dataset=d))
            ok = a[(a.purity >= MP) & a.truth.isin(CLASSES)]
            if capo:
                ok = ok[ok.cluster.astype(str).isin(capo)]
                c_ok = ok.cluster.astype(str).map(capo) == ok.truth
                r_ok = ok.pred == ok.truth
                mcn.append({"method": m, "dataset": d, "capo_only": int((c_ok & ~r_ok).sum()), "rule_only": int((~c_ok & r_ok).sum()),
                            "paired_clusters": len(ok)})
                # hybrids (label-free): agree -> that label; disagree -> rule, LLM, or rule only if its margin is in the
                # top half of this cohort's margins (confident rule), else LLM. Scored on all clusters like the rest.
                full = a.copy()
                cp = full.cluster.astype(str).map(capo).fillna("Unknown")
                med = float(np.median(full.margin))
                for hname, choose in (("hybrid: disagree->rule", lambda r, c: r), ("hybrid: disagree->LLM", lambda r, c: c),
                                      ("hybrid: confident rule else LLM", None)):
                    if choose is None:
                        hp = np.where(full.pred == cp, full.pred, np.where(full.margin >= med, full.pred, cp))
                    else:
                        hp = np.where(full.pred == cp, full.pred, choose(full.pred, cp))
                    hs = score(full.assign(pred=hp), MP)
                    hyb.append({"rule": m, "hybrid": hname, "dataset": d, "macro_f1": hs.get("macro_f1"), "accuracy": hs.get("accuracy")})
                agree = (ok.pred.values == ok.cluster.astype(str).map(capo).values)
                hyb.append({"rule": m, "hybrid": "_agreement", "dataset": d, "n": len(ok), "agree": int(agree.sum()),
                            "agree_correct": int((agree & r_ok.values).sum()),
                            "disagree_capo_right": int((~agree & c_ok.values).sum()),
                            "disagree_rule_right": int((~agree & r_ok.values).sum())})
B = pd.DataFrame(rows)

# LLM results on the same held-out clusters
llm = []
for half in ("main", "swap"):
    for fn, keep in ((f"test_scores_{half}_check.csv", ["optimized+check"]),
                     (f"test_scores_{half}_resolve.csv", ["default", "baseline"] + ([] if LEVEL == "L1" else ["optimized"]))):
        p = out / fn
        if p.exists():
            t = pd.read_csv(p)
            llm.append(t[t.prompt.isin(keep)][["dataset", "prompt", "accuracy", "macro_f1"]].assign(half=half))
L = pd.concat(llm) if llm else pd.DataFrame(columns=["dataset", "prompt", "accuracy", "macro_f1", "half"])
L = L[L.prompt.isin([CAPO, "default", "baseline"])]
L["prompt"] = L["prompt"].map({CAPO: "CellAPO", "default": "Default prompt", "baseline": "GPTCelltype prompt"})
ALL = pd.concat([B, L], ignore_index=True)
ALL.to_csv(out / "marker_baseline_scores.csv", index=False)
PC = pd.concat(pcs, ignore_index=True)
PC.to_csv(out / "marker_baseline_per_class.csv", index=False)

log = []


def say(s=""):
    print(s, flush=True); log.append(s)


order = ["GPTCelltype prompt", "Default prompt"] + methods + ["CellAPO"]
say(f"== M4 · Marker-score baselines (no LLM) vs LLM prompts · level {LEVEL}{' (lung)' if lung.ACTIVE else ''} · "
    f"{ALL.dataset.nunique()} held-out cohorts, purity >= {MP} ==")
say(ALL.groupby("prompt")[["macro_f1", "accuracy"]].mean().reindex([o for o in order if o in set(ALL.prompt)]).round(3).to_string())
W = ALL.pivot_table(index="dataset", columns="prompt", values="macro_f1")
if len(W) <= 4:
    say("\nPer held-out cohort (macro-F1):")
    say(W.reindex(columns=[o for o in order if o in W]).round(3).to_string())
if "CellAPO" in W and len(W) >= 5:
    say("\nCellAPO vs each baseline (macro-F1 per held-out cohort, paired Wilcoxon):")
    for m in methods + ["Default prompt", "GPTCelltype prompt"]:
        if m in W:
            dd = (W["CellAPO"] - W[m]).dropna()
            p = wilcoxon(dd).pvalue if (dd != 0).any() else 1.0
            say(f"  vs {m:18s}: better {(dd > 0).sum()}/{len(dd)}, worse {(dd < 0).sum()}, mean {dd.mean():+.3f}, P = {p:.4f}")
if mcn:
    M = pd.DataFrame(mcn).groupby("method")[["capo_only", "rule_only", "paired_clusters"]].sum()
    say("\nCluster-level paired comparison (all held-out clusters): correct only by CellAPO vs only by the rule (exact McNemar):")
    for m, r in M.iterrows():
        n = r.capo_only + r.rule_only
        p = binomtest(int(r.capo_only), int(n)).pvalue if n else 1.0
        say(f"  {m:15s}: {r.paired_clusters} clusters; CellAPO-only correct {r.capo_only}, rule-only correct {r.rule_only}, P = {p:.4f}")
if hyb:
    H = pd.DataFrame(hyb)
    H.to_csv(out / "hybrid_scores.csv", index=False)
    say("\n== Hybrid CellAPO + rule (label-free) · mean macro-F1 / accuracy over held-out cohorts ==")
    S = H[H.hybrid != "_agreement"].groupby(["rule", "hybrid"])[["macro_f1", "accuracy"]].mean().round(3)
    ref = ALL[ALL.prompt.isin(["CellAPO"] + methods)].groupby("prompt")[["macro_f1", "accuracy"]].mean().round(3)
    say("reference:\n" + ref.to_string())
    say(S.to_string())
    Wh = H[H.hybrid != "_agreement"].pivot_table(index="dataset", columns=["rule", "hybrid"], values="macro_f1")
    if len(Wh) >= 5 and "CellAPO" in W:
        say("each hybrid vs CellAPO and vs its rule (macro-F1 per cohort, Wilcoxon; primary, fixed a priori: "
            "'confident rule else LLM'):")
        for m in methods:
            if m not in Wh.columns.get_level_values(0):
                continue
            for hb, ref_name in [(h, r) for h in Wh[m].columns for r in ("CellAPO", m)]:
                dd = (Wh[(m, hb)] - W[ref_name]).dropna()
                pv = wilcoxon(dd).pvalue if (dd != 0).any() else 1.0
                say(f"  {m} | {hb} vs {ref_name}: better {(dd > 0).sum()}/{len(dd)}, worse {(dd < 0).sum()}, "
                    f"mean {dd.mean():+.3f}, P = {pv:.4f}")
    A = H[H.hybrid == "_agreement"].groupby("rule")[["n", "agree", "agree_correct", "disagree_capo_right", "disagree_rule_right"]].sum()
    A["agree %"] = (100 * A.agree / A.n).round(1)
    A["accuracy when agree"] = (A.agree_correct / A.agree).round(3)
    say("Agreement CellAPO vs rule (clusters): when they disagree, who is right?")
    say(A.to_string())
say("\nPer-class accuracy of the marker baselines (clusters pooled over held-out cohorts; n = clusters):")
g = PC.assign(k=PC.accuracy * PC.n_clusters).groupby(["truth", "prompt"]).agg(k=("k", "sum"), n=("n_clusters", "sum"))
tab = (g.k / g.n).round(2).unstack()
tab["n"] = g.n.groupby(level=0).max()
say(tab.reindex([c for c in CLASSES if c in tab.index]).to_string())
(out / "marker_baseline_summary.txt").write_text("\n".join(log) + "\n")
say(f"\nok: {out}/marker_baseline_scores.csv, marker_baseline_per_class.csv, marker_baseline_summary.txt")
