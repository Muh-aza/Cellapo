"""Command-line entry point.

  python -m llmanno.cli markers  --config config/config.yaml [--datasets D1 D2]
  python -m llmanno.cli baseline --config config/config.yaml
  python -m llmanno.cli optimize --config config/config.yaml --objective label_free   # the method
  python -m llmanno.cli optimize --config config/config.yaml --objective macro_f1     # supervised reference
  python -m llmanno.cli audit    --config config/config.yaml   # E1: open labels after, reward vs. truth
  python -m llmanno.cli test     --config config/config.yaml   # E2/E3 on held-out cohorts

--swap optimizes on D7–D12 and tests on D1–D6 (the "then swap halves" step).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from .annotate import annotate
from .llm import LLMClient, check_nih_compliance
from .markers import cluster_and_markers, load_clusters, save_clusters
from .optimize import optimize, save_history
from .prompts import PromptSpec
from .scoring import score


def _cfg(path):
    cfg = yaml.safe_load(Path(path).read_text())
    if cfg.get("level") == "lung":   # second tissue (HLCA): switch classes, rules and prompt texts
        from .lung import activate
        activate()
    return cfg


def _client(cfg, ids=None):
    c = cfg["llm"]
    ids = ids or list(cfg["datasets"])
    check_nih_compliance(c["provider"], c.get("base_url"), {d: cfg["datasets"][d] for d in ids})
    return LLMClient(c["provider"], c["model"], Path(cfg["project"]["cache_dir"]) / c["model"].replace("/", "_"),
                     c["temperature"], c["max_tokens"], c.get("base_url"), c.get("enable_thinking"))


def _out(cfg):
    p = Path(cfg["project"]["out_dir"])
    p.mkdir(parents=True, exist_ok=True)
    return p


def _load(cfg, ids):
    return {d: load_clusters(_out(cfg) / "markers" / f"{d}.json")[0] for d in ids}


def _split(cfg, swap, loco=None):
    if loco:  # leave-one-cohort-out: tune on the other 11, test on this one
        return [d for d in cfg["datasets"] if d != loco], [loco]
    opt, test = cfg["split"]["optimize"], cfg["split"]["test"]
    return (test, opt) if swap else (opt, test)


def _half(args):
    return f"loco_{args.loco}" if getattr(args, "loco", None) else ("swap" if args.swap else "main")


def _tag(cfg, args):
    return f"{cfg['optimize']['objective']}_{_half(args)}"


def cmd_markers(cfg, args):
    import anndata as ad
    ids = args.datasets or list(cfg["datasets"])
    import numpy as np
    from .standardize import standardize
    for d in ids:
        info = cfg["datasets"][d]
        # read lazily: large files (e.g. 80 GB) are subsampled before loading into memory
        full = ad.read_h5ad(info["path"], backed="r")
        keep = np.ones(full.n_obs, dtype=bool)
        for col, val in (info.get("obs_filter") or {}).items():   # e.g. {brain_region: PFC}
            keep &= full.obs[col].astype(str).isin([str(v) for v in np.atleast_1d(val)]).to_numpy()
        keep &= full.obs[info["label_key"]].notna().to_numpy()
        ds = info.get("donor_split")   # e.g. {key: projid, half: 0, seed: 0}: one random half of the donors
        if ds:
            don = full.obs[ds["key"]].astype(str)
            perm = list(np.random.default_rng(ds.get("seed", 0)).permutation(sorted(don.unique())))
            n0 = len(perm) // 2
            half = set(perm[:n0]) if int(ds["half"]) == 0 else set(perm[n0:])
            keep &= don.isin(half).to_numpy()
            print(f"{d}: donor split half {ds['half']} -> {len(half)} of {len(perm)} donors ({ds['key']})")
        if info.get("label_agree_with"):   # consensus truth: keep cells where two label columns agree
            from .standardize import standardize as _std
            a1 = full.obs[info["label_key"]].astype(str).map(_std)
            a2 = full.obs[info["label_agree_with"]].astype(str).map(_std)
            agree = (a1 == a2).to_numpy()
            print(f"{d}: {agree.mean():.1%} of cells have agreeing labels "
                  f"({info['label_key']} vs {info['label_agree_with']}); keeping only those")
            keep &= agree
        idx = np.where(keep)[0]
        n_max = cfg["markers"]["max_cells"]
        if len(idx) > n_max:
            idx = np.sort(np.random.default_rng(cfg["project"]["seed"]).choice(idx, n_max, replace=False))
        adata = full[idx].to_memory()
        full.file.close()
        lab = adata.obs[info["label_key"]].astype(str)
        mapping = lab.groupby(lab).size().rename("n").to_frame()
        mapping["class"] = [standardize(x) for x in mapping.index]
        unk = mapping[mapping["class"].isin(["Unknown", "Neuron"])]
        print(f"{d}: {adata.n_obs} cells loaded; label map -> "
              f"{mapping.groupby('class')['n'].sum().to_dict()}")
        if len(unk):
            print(f"   labels not mapped to a class: {list(unk.index)[:15]}")
        strata = {k: info[f"{k}_key"] for k in ("diagnosis", "braak", "sex") if info.get(f"{k}_key")}
        mcfg = {**cfg["markers"], "gene_whitelist": info.get("gene_whitelist") or cfg["markers"].get("gene_whitelist")}
        df = cluster_and_markers(adata, info["label_key"], mcfg, cfg["project"]["seed"], strata)
        save_clusters(df, _out(cfg) / "markers" / f"{d}.json",
                      {"dataset": d, **info, "n_cells_used": int(df["n_cells"].sum())})
        print(f"{d} {info['name']}: {len(df)} clusters, median purity {df['purity'].median():.2f}")


def _score_table(cfg, data, client, spec, label, half="all", resolve=False):
    rows = []
    mp = cfg["optimize"]["min_cluster_purity"]
    (_out(cfg) / "annotations" / half).mkdir(parents=True, exist_ok=True)
    for d, cl in data.items():
        ann = annotate(cl, client, spec, cfg["llm"]["n_repeats"], resolve=resolve)
        ann.to_json(_out(cfg) / "annotations" / f"{half}" / f"{label}_{d}.json", orient="records", indent=1)
        rows.append({"dataset": d, "name": cfg["datasets"][d]["name"], "prompt": label, **score(ann, mp)})
    return pd.DataFrame(rows)


def cmd_baseline(cfg, args):
    client = _client(cfg)
    tab = _score_table(cfg, _load(cfg, list(cfg["datasets"])), client, None, "baseline")
    tab.to_csv(_out(cfg) / "baseline_scores.csv", index=False)
    print(tab.to_string(index=False))
    print("usage:", client.usage)


def cmd_optimize(cfg, args):
    opt_ids, _ = _split(cfg, args.swap, args.loco)
    client = _client(cfg, opt_ids)
    tag = _tag(cfg, args)
    cfg["optimize"]["_progress_file"] = str(_out(cfg) / f"optimize_history_{tag}.partial.json")
    best, val, hist = optimize(_load(cfg, opt_ids), client, cfg["optimize"], cfg["llm"]["n_repeats"],
                               cfg["project"]["seed"])
    save_history(hist, _out(cfg) / f"optimize_history_{tag}.json")
    (_out(cfg) / f"best_prompt_{tag}.json").write_text(json.dumps(best.__dict__, indent=1))
    print(f"[{tag}] best {cfg['optimize']['objective']} on {opt_ids}: {val:.3f}\n{best}")
    print("usage:", client.usage)


def cmd_audit(cfg, args):
    """E1 — labels opened only now: does the label-free reward track true accuracy?"""
    from scipy.stats import spearmanr
    opt_ids, _ = _split(cfg, args.swap)
    client = _client(cfg, opt_ids)
    tag = f"label_free_{'swap' if args.swap else 'main'}"
    hist = json.loads((_out(cfg) / f"optimize_history_{tag}.json").read_text())
    data = _load(cfg, opt_ids)
    mp = cfg["optimize"]["min_cluster_purity"]
    rows = []
    for h in hist:
        spec = PromptSpec(**h["spec"])
        per = [score(annotate(c, client, spec, cfg["llm"]["n_repeats"]), mp) for c in data.values()]
        rows.append({"trial": h["trial"], **h["spec"], **{k: v for k, v in h["info"].items() if not k.startswith("n_")},
                     "true_macro_f1": sum(p["macro_f1"] for p in per) / len(per),
                     "true_accuracy": sum(p["accuracy"] for p in per) / len(per)})
    tab = pd.DataFrame(rows)
    tab.to_csv(_out(cfg) / f"audit_{tag}.csv", index=False)
    print(tab.sort_values("reward", ascending=False).head(10).round(3).to_string(index=False))
    for col in ["reward", "A_agreement", "D_distinctness", "R_repeat", "P_paraphrase"]:
        if tab[col].nunique() > 1:
            rho, p = spearmanr(tab[col], tab["true_macro_f1"])
            print(f"Spearman {col:15s} vs true macro-F1: rho={rho:.2f}  p={p:.1e}")
    print("usage:", client.usage)


def cmd_test(cfg, args):
    _, test_ids = _split(cfg, args.swap, args.loco)
    client = _client(cfg, test_ids)
    half = _half(args)
    data = _load(cfg, test_ids)
    rs = bool(getattr(args, "resolve", False))   # --resolve: ask again when an answer is not one of the 8 classes
    ah = f"{half}_resolve" if rs else half        # annotations / scores of the resolve variant are kept separate
    tabs = [_score_table(cfg, data, client, None, "baseline", ah, rs),
            _score_table(cfg, data, client, PromptSpec(), "default", ah, rs)]
    for obj in ("macro_f1", "label_free"):
        f = _out(cfg) / f"best_prompt_{obj}_{half}.json"
        if f.exists():
            tabs.append(_score_table(cfg, data, client, PromptSpec(**json.loads(f.read_text())), f"optimized" if obj == "macro_f1" else "optimized_label_free", ah, rs))
    tab = pd.concat(tabs)
    tab.to_csv(_out(cfg) / f"test_scores_{ah}.csv", index=False)
    summary = tab.groupby("prompt", sort=False)[["accuracy", "macro_f1", "partial_credit", "repeat_agreement"]].mean()
    print(tab.round(3).to_string(index=False))
    print("\nmean over held-out datasets:\n", summary.round(3).to_string())
    print("usage:", client.usage)


def cmd_ablate(cfg, args):
    """One-factor-at-a-time ablation on held-out cohorts: start from the best prompt and change
    one category at a time to each of its other options. Confirms A1 category importance
    without the optimizer's sampling bias."""
    from .prompts import space
    SEARCH_SPACE = space(cfg["optimize"].get("search_space"))
    half = _half(args)
    _, test_ids = _split(cfg, args.swap, args.loco)
    client = _client(cfg, test_ids)
    data = _load(cfg, test_ids)
    mp = cfg["optimize"]["min_cluster_purity"]
    best = json.loads((_out(cfg) / f"best_prompt_macro_f1_{half}.json").read_text())
    rows = []
    def run(spec_dict, cat, opt):
        per = [score(annotate(c, client, PromptSpec(**spec_dict), cfg["llm"]["n_repeats"]), mp) for c in data.values()]
        rows.append({"category": cat, "option": str(opt), "is_best": spec_dict == best,
                     "macro_f1": sum(p.get("macro_f1", 0) for p in per) / len(per),
                     "accuracy": sum(p.get("accuracy", 0) for p in per) / len(per)})
        print(f"{cat:12s} {str(opt):16s} macro_f1={rows[-1]['macro_f1']:.3f}", flush=True)
    run(best, "best", "-")
    for cat, opts in SEARCH_SPACE.items():
        for o in opts:
            if o != best[cat]:
                run({**best, cat: o}, cat, o)
    tab = pd.DataFrame(rows)
    ref = tab.loc[tab["category"] == "best", "macro_f1"].iloc[0]
    tab["drop_vs_best"] = ref - tab["macro_f1"]
    tab.to_csv(_out(cfg) / f"ablation_{half}.csv", index=False)
    summ = (tab[tab["category"] != "best"].groupby("category")["drop_vs_best"]
            .agg(["mean", "max"]).sort_values("mean", ascending=False).round(3))
    print("\nbest prompt held-out macro-F1:", round(ref, 3))
    print("mean / max drop in held-out macro-F1 when this one category is changed:\n", summ.to_string())
    print("usage:", client.usage)


def cmd_analyze(cfg, args):
    """Extended analyses on saved test annotations + optimization history (no new LLM calls)."""
    from .analysis import run_all
    half = _half(args)
    _, test_ids = _split(cfg, args.swap, args.loco)
    run_all(cfg, _out(cfg), test_ids, half)


def main(argv=None):
    import warnings
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(prog="llmanno")
    ap.add_argument("stage", choices=["markers", "baseline", "optimize", "audit", "test", "analyze", "ablate"])
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--objective", help="override optimize.objective (label_free | macro_f1 | accuracy)")
    ap.add_argument("--swap", action="store_true")
    ap.add_argument("--resolve", action="store_true", help="test: ask again when an answer is not one of the scored classes")
    ap.add_argument("--loco", help="leave-one-cohort-out: test on this dataset ID, tune on the other 11")
    args = ap.parse_args(argv)
    cfg = _cfg(args.config)
    if cfg.get("level") == "L2":   # subtype-level annotation (D3/D6 Mathys high-resolution labels)
        from .level2 import activate
        activate()
    elif cfg.get("level") == "L3":   # glial states (D3/D6 Mathys microglia / astrocyte state labels)
        from .level3 import activate as activate3
        activate3()
    if args.objective:
        cfg["optimize"]["objective"] = args.objective
    {"markers": cmd_markers, "baseline": cmd_baseline, "optimize": cmd_optimize,
     "audit": cmd_audit, "test": cmd_test, "analyze": cmd_analyze, "ablate": cmd_ablate}[args.stage](cfg, args)


if __name__ == "__main__":
    main()
