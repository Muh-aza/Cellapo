"""Panel D — automatic prompt optimization on the optimize datasets.

objective:
  label_free  mean(A, D, R, P) from reward.py — never reads ground-truth labels (the method)
  macro_f1    / accuracy / partial_credit — supervised reference, reads labels
Methods: tpe (Bayesian, Optuna), random (Optuna), genetic (small GA over SEARCH_SPACE).
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .annotate import annotate
from .llm import LLMClient
from .prompts import PromptSpec, space
from .reward import build_pairs, label_free_reward
from .scoring import score


def make_objective(data: dict[str, pd.DataFrame], client: LLMClient, cfg_opt: dict,
                   n_repeats: int) -> Callable[[PromptSpec], tuple[float, dict]]:
    obj = cfg_opt["objective"]
    if obj == "label_free":
        lf = cfg_opt.get("label_free", {})
        # Matching uses marker sets only; 'truth' and 'purity' columns are never touched.
        pairs = build_pairs({d: c[["markers"]] for d, c in data.items()},
                            k=lf.get("k", 20), match_min=lf.get("match_min", 0.2),
                            diff_max=lf.get("diff_max", 0.02))
        n_para = lf.get("n_paraphrases", 1)

        def f(spec):
            ann = {d: annotate(c[["cluster", "n_cells", "markers"]], client, spec, n_repeats,
                               n_paraphrases=n_para) for d, c in data.items()}
            info = label_free_reward(ann, pairs)
            return info["reward"], {**info, **pairs.summary()}
        return f

    def f(spec):
        per = {d: score(annotate(c, client, spec, n_repeats), cfg_opt["min_cluster_purity"])
               for d, c in data.items()}
        return float(np.mean([m.get(obj, 0.0) for m in per.values()])), {"per_dataset": per}
    return f


def _log(history: list, cfg_opt: dict) -> None:
    h = history[-1]
    best = max(x["objective"] for x in history)
    print(f"trial {h['trial']:3d}  {cfg_opt['objective']}={h['objective']:.3f}  best={best:.3f}  "
          f"{json.dumps(h['spec'])}", flush=True)
    if cfg_opt.get("_progress_file"):
        save_history(history, Path(cfg_opt["_progress_file"]))


def _optuna(fobj, cfg_opt, sampler_name, seed):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = (optuna.samplers.TPESampler(seed=seed) if sampler_name == "tpe"
               else optuna.samplers.RandomSampler(seed=seed))
    study = optuna.create_study(direction="maximize", sampler=sampler)
    SP = space(cfg_opt.get("search_space"))
    study.enqueue_trial({k: getattr(PromptSpec(), k) for k in SP})  # start from default
    history = []

    def obj(trial):
        spec = PromptSpec(**{k: trial.suggest_categorical(k, v) for k, v in SP.items()})
        val, info = fobj(spec)
        history.append({"trial": trial.number, "spec": spec.__dict__, "objective": val, "info": info})
        _log(history, cfg_opt)
        return val

    study.optimize(obj, n_trials=cfg_opt["n_trials"])
    return PromptSpec(**study.best_params), study.best_value, history


def _genetic(fobj, cfg_opt, seed, pop_size=8, mut_rate=0.25):
    rng = random.Random(seed)
    SP = space(cfg_opt.get("search_space"))
    keys = list(SP)
    seen: dict[str, float] = {}
    history = []
    space_size = int(np.prod([len(v) for v in SP.values()]))

    def fit(spec):
        k = spec.key()
        if k not in seen:
            val, info = fobj(spec)
            seen[k] = val
            history.append({"trial": len(history), "spec": spec.__dict__, "objective": val, "info": info})
            _log(history, cfg_opt)
        return seen[k]

    pop = [PromptSpec()] + [PromptSpec(**{k: rng.choice(SP[k]) for k in keys}) for _ in range(pop_size - 1)]
    while len(history) < cfg_opt["n_trials"] and len(seen) < space_size:
        pop.sort(key=fit, reverse=True)
        parents = pop[: max(2, pop_size // 2)]
        children = []
        while len(children) < pop_size - len(parents):
            a, b = rng.sample(parents, 2)
            child = {k: getattr(rng.choice([a, b]), k) for k in keys}
            for k in keys:
                if rng.random() < mut_rate:
                    child[k] = rng.choice(SP[k])
            children.append(PromptSpec(**child))
        pop = parents + children
    best_key = max(seen, key=seen.get)
    return PromptSpec(**json.loads(best_key)), seen[best_key], history


def optimize(data: dict[str, pd.DataFrame], client: LLMClient, cfg_opt: dict, n_repeats: int,
             seed: int = 0) -> tuple[PromptSpec, float, list]:
    fobj = make_objective(data, client, cfg_opt, n_repeats)
    m = cfg_opt["method"]
    if m in ("tpe", "random"):
        return _optuna(fobj, cfg_opt, m, seed)
    if m == "genetic":
        return _genetic(fobj, cfg_opt, seed)
    raise ValueError(f"unknown optimize.method {m}")


def save_history(history: list, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(history, indent=1, default=str))
