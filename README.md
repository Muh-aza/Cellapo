# CellAPO — Automatic Prompt Optimization for LLM-based cell type annotation

CellAPO treats the prompt given to a large language model (LLM) as a set of design choices, searches that space with Bayesian optimisation (Optuna TPE) on labelled **tuning** cohorts, and then annotates **new** single-cell / single-nucleus cohorts at the cluster level with a **locally hosted, open-weight LLM** (vLLM). No model training is needed and no data leave the institution.

> Azam M, …, Zhao Z. *CellAPO: Automatic Prompt Optimization for LLM-Based Cell Type Annotation Across Independent Human Brain Cohorts* (2026, in preparation).

## Key results (12 held-out human prefrontal-cortex cohorts, 336 clusters)

| Prompt | Held-out macro-F1 |
|---|---|
| Default prompt | 0.51 |
| GPTCelltype-style prompt | 0.43 |
| CellTypeAI (published prompt, same local LLM) | 0.80 |
| **CellAPO v1** (prompt + panel check) | **0.92** |
| **CellAPO v2** (textbook examples, publishable prompt) | **0.94** |
| CellAPO v2 (examples retrieved from your own labelled reference) | 0.96 |

Human lung (HLCA, 11 studies): 0.87. Prompts transfer to other open LLMs (GPT-OSS-120B 0.95).

## Repository layout

```
src/llmanno/        core package: marker extraction, prompt space, annotation, optimisation, scoring
scripts/            experiments, baselines and figure scripts used in the paper
config/             example configurations (dataset paths removed; fill in your own)
prompts/            tuned prompts: v1 (main/swap) and v2 (main/swap, textbook and reference)
```

## Install

```
conda create -n cellapo python=3.11
conda activate cellapo
pip install -e .            # or: pip install -r requirements.txt
pip install vllm            # on the GPU machine that serves the LLM
```

## Quick start

1. Serve an open-weight LLM locally, e.g. `vllm serve Qwen/Qwen3-32B --port 8000`.
2. Copy `config/example.yaml`, set your dataset paths, label keys and `llm.base_url`.
3. Run the stages:

```
python -m llmanno.cli markers  --config config/my.yaml     # cluster + marker evidence
python -m llmanno.cli optimize --config config/my.yaml --objective macro_f1   # on tuning cohorts
python -m llmanno.cli test     --config config/my.yaml --resolve              # held-out cohorts
```

To annotate an unlabelled cohort with a published prompt only, use the JSON files in `prompts/` with `llmanno.annotate.annotate`.

## Data and privacy

Controlled-access cohorts (e.g. ROSMAP) are **not** included and must be obtained from their portals. In line with NIH notice NOT-OD-25-081, CellAPO refuses third-party LLM APIs when any dataset is not marked `access: open`, and all inference in the paper ran on institutional GPUs. The v2 "reference" variant inserts labelled clusters from *your own* reference data at run time; those examples are never stored in the published prompts.

## Citation

Please cite the paper above (citation to be updated on publication).

## License

MIT — see `LICENSE`.
