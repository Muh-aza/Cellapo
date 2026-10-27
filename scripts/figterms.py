"""Concise scientific wording for every label on every figure (titles, legends, axes, ticks).
Called by save() just before a figure is written; the printed tables keep the short internal names."""
import re
import textwrap

TERMS = {
    # prompts and methods (legend entries)
    "baseline": "GPTCelltype prompt",
    "default": "Default prompt",
    "optimized": "TPE-optimized prompt",
    "handmade": "Expert prompt",
    "best hand-made": "Expert prompt",
    "main search": "TPE, core space",
    "main run": "TPE, core space",
    "optimized (main search)": "TPE, core space",
    "extended search": "TPE, extended space",
    "optimized (extended)": "TPE, extended space",
    "+ panel option": "TPE + marker panel",
    "with panel option": "TPE + marker panel",
    "optimized (extended + panel)": "TPE + marker panel",
    "ours (extended + panel)": "TPE (ours)",
    "final method": "Final pipeline",
    "final method (+ panel check)": "Final pipeline",
    "final: + panel check": "Final pipeline",
    "before": "Single query",
    "after ask-again": "Constrained re-query",
    "Qwen3-32B (tuned on)": "Qwen3-32B (source)",
    # metrics
    "macro_f1": "Macro-F1", "accuracy": "Accuracy", "partial_credit": "Partial credit",
    # axis titles
    "cluster accuracy": "Cluster accuracy",
    "cluster accuracy (held-out)": "Cluster accuracy",
    "macro-F1 (held-out)": "Macro-F1",
    "held-out macro-F1": "Macro-F1",
    "macro-F1 (held-out, 12 cohorts)": "Macro-F1",
    "macro-F1 (held-out, + ask-again)": "Macro-F1",
    "macro-F1 (held-out D7–D12)": "Macro-F1 (D7–D12)",
    "macro-F1 (tuning cohorts)": "Macro-F1 (tuning cohorts)",
    "mean over held-out cohorts": "Mean score",
    "mean over 12 held-out cohorts": "Mean score",
    "LLM answer": "Predicted class",
    "true class": "Reference class",
    "trial": "Trial",
    "spread of mean macro-F1 across options": "Macro-F1 range across options",
    "mean drop in held-out macro-F1 when changed": "Macro-F1 loss when changed",
    "number of marker genes": "Marker genes",
    "number of worked examples": "Few-shot examples",
    # prompt components
    "instruction": "Persona", "n_markers": "Marker number", "expr_stats": "Expression statistics",
    "context": "Context", "label_set": "Label set", "reasoning": "Reasoning",
    "few_shot": "Few-shot examples", "self_check": "Self-check", "fmt": "Output format",
    "panel": "Marker panel",
    # cell classes (standard abbreviations)
    "Oli": "Oligo", "Ast": "Astro", "Mic": "Micro", "End": "Endo", "VLMC/Per": "Peri/\nVLMC",
    "Per": "Peri", "Fib": "Fibro",
}

TITLES = [   # (regex on the title written by the script, concise title)
    (r"^Annotation performance on each unseen cohort", "Per-cohort performance (held-out)"),
    (r"^Prompt optimization improves annotation", "Prompt optimization (held-out cohorts)"),
    (r"^Stepwise gains", "Stepwise gains (12 held-out cohorts)"),
    (r"^Bayesian \(TPE\) search", "TPE optimization trajectory"),
    (r"^Influence of each prompt component", "Prompt-component importance"),
    (r"^Ablation: .*\(best = ([\d.]+)\)", r"One-factor ablation (best = \1)"),
    (r"^Effect of the number of marker genes", "Marker-number effect"),
    (r"^Leave-one-cohort-out validation \((\d+) cohorts\)", r"Leave-one-cohort-out (\1 cohorts)"),
    (r"^Annotation accuracy per major cell class", "Accuracy per cell class"),
    (r"^Annotation accuracy by clinical diagnosis", "Accuracy by diagnosis"),
    (r"^Constrained re-query", "Constrained re-query"),
    (r"^Sensitivity to marker-gene number", "Sensitivity to marker number and few-shot examples"),
    (r"^Extended vs main search space.*\(n = (\d+)\)", r"Extended vs core search space (\1 cohorts)"),
    (r"^Confusion matrix of the final method", "Confusion matrix, final pipeline"),
    (r"^Canonical marker panel and marker-consistency check", "Marker panel and consistency check"),
    (r"^Subtype-level \(L2\)", "Subtype (L2) accuracy, cohorts D3 and D6"),
    (r"^Comparison with DSPy", "Comparison with DSPy optimizers"),
    (r"^Cross-model transfer", "Cross-LLM transfer (no re-tuning)"),
    (r"^Cross-cohort label consistency.*\((\w+) split\)", r"Cross-cohort consistency (\1 split)"),
]


def term(s: str) -> str:
    if s in TERMS:
        return TERMS[s]
    m = re.match(r"^(.+?)(\n\(n=\d+\))$", s)          # "Exc\n(n=134)" tick labels
    if m:
        return TERMS.get(m.group(1), m.group(1)) + m.group(2)
    m = re.match(r"^seed (\d+)(.*)$", s)
    if m:
        return f"Seed {m.group(1)}{m.group(2)}"
    return s


def title(s: str) -> str:
    for pat, new in TITLES:
        if re.match(pat, s):
            return re.sub(pat + r".*$", new, s, count=1, flags=re.S)
    return TERMS.get(s, s)


def _wrap(s: str, w: int = 14) -> str:
    return "\n".join(textwrap.fill(part, w, break_on_hyphens=False, break_long_words=False) for part in s.split("\n"))


def relabel(fig):
    fig.canvas.draw()
    for ax in fig.axes:
        for axis in ("x", "y"):
            get = getattr(ax, f"get_{axis}ticklabels")
            old = [t.get_text() for t in get()]
            if not any(old):
                continue
            rot = get()[0].get_rotation(); ha = get()[0].get_ha()
            new = [term(s) for s in old]
            if axis == "x" and rot == 0 and len(new) > 1:     # horizontal category labels: wrap, never overlap
                new = [_wrap(s) for s in new]
            if new != old:
                getattr(ax, f"set_{axis}ticks")(getattr(ax, f"get_{axis}ticks")())
                fs = 8 if any("(n=" in x for x in new) else None
                getattr(ax, f"set_{axis}ticklabels")(new, rotation=rot, ha=ha, fontsize=fs)
        ax.set_xlabel(term(ax.get_xlabel())); ax.set_ylabel(term(ax.get_ylabel()))
        if ax.get_title():
            ax.set_title(title(ax.get_title()))
        leg = ax.get_legend()
        if leg:
            for t in leg.get_texts():
                t.set_text(term(t.get_text()))
    if getattr(fig, "_suptitle", None) is not None:
        fig._suptitle.set_text(title(fig._suptitle.get_text()))
