"""Head-to-head with general-purpose prompt optimizers from DSPy (slides 5 and 7).

Same LLM (Qwen3-32B on the local vLLM server), same tuning clusters (D1-D6), same held-out test
clusters (D7-D12), same scoring code (macro-F1 per cohort, purity >= 0.6, 8 classes) and an LLM-call
budget no larger than our Bayesian search (100 trials x all tuning clusters).

Methods
  zeroshot  DSPy program with the starting instruction, no optimization (DSPy's own baseline)
  mipro     MIPROv2: proposes instructions + selects few-shot demos, Bayesian search over them
  gepa      GEPA: reflective prompt evolution (LLM reads its mistakes and rewrites the instruction)

Fairness: every DSPy program sees the SAME evidence as our richest prompt option - 20 ranked
markers with % expressing and logFC, plus 5 depleted genes - so differences come from how the
prompt is optimized, not from what data the model gets.

Run with the DSPy environment (not singleCell):
  PYTHONPATH=src ~/dspy_env/bin/python scripts/dspy_compare.py --method gepa
Outputs: results_full12_dspy/<method>/{test_scores.csv, program.json, summary.json}
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import pandas as pd
import yaml

from llmanno.prompts import CLASS_NAMES
from llmanno.scoring import score
from llmanno.standardize import CLASSES, standardize

START_INSTRUCTION = "Identify the cell type of this cluster from its marker genes."


def marker_text(c: dict) -> str:
    items = [f"{g} ({round(100 * p)}%, logFC {l:.1f})" for g, p, l in zip(c["markers"][:20], c["pct"][:20], c["logfc"][:20])]
    neg = ", ".join(c.get("neg_markers") or [])
    return "Markers (ranked): " + ", ".join(items) + (f"\nNot expressed (depleted): {neg}" if neg else "")


def load_split(cfg: dict, out: Path, ids: list[str], min_purity: float):
    import dspy
    rows, examples = [], []
    for d in ids:
        obj = json.loads((out / "markers" / f"{d}.json").read_text())
        for c in obj["clusters"]:
            rows.append({"dataset": d, **{k: c[k] for k in ("cluster", "n_cells", "truth", "purity")}})
            ex = dspy.Example(markers=marker_text(c), truth=c["truth"], dataset=d,
                              cell_type=CLASS_NAMES.get(c["truth"], c["truth"])).with_inputs("markers")
            examples.append(ex)
    keep = [i for i, r in enumerate(rows) if r["purity"] >= min_purity and r["truth"] in CLASSES]
    return rows, examples, keep


def make_program():
    import dspy

    class Annotate(dspy.Signature):
        __doc__ = START_INSTRUCTION
        markers: str = dspy.InputField(desc="marker genes of one cluster from human prefrontal cortex snRNA-seq")
        cell_type: str = dspy.OutputField(desc="the cell type of this cluster")

    return dspy.Predict(Annotate)


def metric(example, pred, trace=None, pred_name=None, pred_trace=None):
    import dspy
    ans = str(getattr(pred, "cell_type", "") or "")
    ok = float(standardize(ans) == example.truth)
    if pred_name is None and trace is None:
        return ok
    fb = ("Correct." if ok else
          f"Wrong: you answered '{ans}', but this cluster is {CLASS_NAMES[example.truth]}. "
          f"Look at which canonical markers in the list point to {CLASS_NAMES[example.truth]}.")
    return dspy.Prediction(score=ok, feedback=fb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["zeroshot", "mipro", "gepa"])
    ap.add_argument("--config", default="config/full12.yaml")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--trials", type=int, default=100, help="budget = trials x tuning clusters LLM calls")
    ap.add_argument("--swap", action="store_true", help="tune on the test cohorts and test on the tuning cohorts")
    args = ap.parse_args()

    # the vLLM endpoint is local (SSH tunnel); never route it through an HTTP proxy
    for v in ("NO_PROXY", "no_proxy"):
        os.environ[v] = ",".join(x for x in [os.environ.get(v, ""), "localhost", "127.0.0.1"] if x)
    import dspy
    cfg = yaml.safe_load(open(args.config))
    out = Path(cfg["project"]["out_dir"])
    res = Path(str(out) + "_dspy") / (args.method + ("_swap" if args.swap else ""))
    res.mkdir(parents=True, exist_ok=True)
    mp = cfg["optimize"]["min_cluster_purity"]

    llm = cfg["llm"]
    # NIH NOT-OD-25-081 safety lock: controlled-access derived data may only go to a local/private server
    host = str(llm.get("base_url") or "").split("//")[-1].split("/")[0].split(":")[0]
    if llm.get("provider") != "vllm" or not (host in ("localhost", "127.0.0.1") or host.startswith(("10.", "192.168.", "129.106."))):
        raise SystemExit(f"refusing to run: llm.base_url '{llm.get('base_url')}' is not a local vLLM server")
    kf = Path("~/.vllm_key").expanduser()
    key = os.environ.get("VLLM_API_KEY") or (kf.read_text().strip() if kf.exists() else "EMPTY")
    extra = {"chat_template_kwargs": {"enable_thinking": bool(llm.get("enable_thinking"))}}
    task_lm = dspy.LM(f"openai/{llm['model']}", api_base=llm["base_url"], api_key=key, temperature=0,
                      max_tokens=llm.get("max_tokens", 1024), extra_body=extra, cache=True)
    prop_lm = dspy.LM(f"openai/{llm['model']}", api_base=llm["base_url"], api_key=key, temperature=1.0,
                      max_tokens=4000, extra_body=extra, cache=True)
    dspy.configure(lm=task_lm)

    tune_ids, test_ids = cfg["split"]["optimize"], cfg["split"]["test"]
    if args.swap:
        tune_ids, test_ids = test_ids, tune_ids
    _, tune_ex, tune_keep = load_split(cfg, out, tune_ids, mp)
    trainset = [tune_ex[i] for i in tune_keep]
    budget = args.trials * len(trainset)
    print(f"[{args.method}] tuning clusters: {len(trainset)} | LLM-call budget: {budget}", flush=True)

    prog, t0 = make_program(), time.time()
    if args.method == "gepa":
        opt = dspy.GEPA(metric=metric, max_metric_calls=budget, reflection_lm=prop_lm,
                        num_threads=args.threads, seed=0, track_stats=True, log_dir=str(res / "gepa_log"))
        prog = opt.compile(prog, trainset=trainset, valset=trainset)
    elif args.method == "mipro":
        opt = dspy.MIPROv2(metric=metric, prompt_model=prop_lm, task_model=task_lm, auto=None,
                           num_candidates=12, max_bootstrapped_demos=3, max_labeled_demos=3,
                           num_threads=args.threads, seed=0, verbose=False)
        # each trial scores a 35-example minibatch; every 5th trial adds a full evaluation -> ~35 + N/5 calls
        n_trials = max(10, budget // (35 + len(trainset) // 5))
        prog = opt.compile(prog, trainset=trainset, valset=trainset, num_trials=n_trials,
                           minibatch=True, requires_permission_to_run=False)
    minutes = (time.time() - t0) / 60
    prog.save(str(res / "program.json"))
    n_calls_opt = len(task_lm.history) + len(prop_lm.history)

    def evaluate(ids):
        rows, ex, _ = load_split(cfg, out, ids, mp)
        preds = dspy.Parallel(num_threads=args.threads)([(prog, e.inputs()) for e in ex])
        ann = pd.DataFrame(rows)
        ann["raw"] = [str(getattr(p, "cell_type", "") or "") if p is not None else "" for p in preds]
        ann["pred"] = ann["raw"].map(standardize)
        ann["repeat_agreement"] = 1.0
        tab = pd.DataFrame([{"dataset": d, "name": cfg["datasets"][d]["name"], "prompt": f"dspy_{args.method}",
                             **score(g.drop(columns="dataset"), mp)} for d, g in ann.groupby("dataset", sort=False)])
        return ann, tab

    ann_tune, tab_tune = evaluate(tune_ids)
    ann_test, tab_test = evaluate(test_ids)
    tab_test.to_csv(res / "test_scores.csv", index=False)
    tab_tune.to_csv(res / "tune_scores.csv", index=False)
    ann_test.to_json(res / "test_annotations.json", orient="records", indent=1)
    summary = {"method": args.method, "swap": args.swap, "tune_cohorts": tune_ids, "test_cohorts": test_ids, "tuning_clusters": len(trainset), "budget_llm_calls": budget,
               "llm_calls_optimization": n_calls_opt, "minutes": round(minutes, 1),
               "tune_macro_f1": float(tab_tune.macro_f1.mean()), "test_macro_f1": float(tab_test.macro_f1.mean()),
               "test_accuracy": float(tab_test.accuracy.mean()), "test_partial_credit": float(tab_test.partial_credit.mean())}
    (res / "summary.json").write_text(json.dumps(summary, indent=1))
    print(tab_test.round(3).to_string(index=False))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
