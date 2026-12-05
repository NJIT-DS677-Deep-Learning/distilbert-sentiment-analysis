"""Summarize completed Wulver runs, without inventing missing measurements.

Run locally or on Wulver after copying JSON results to experiments/results/wulver.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiments" / "results" / "wulver"
MODELS = ("tfidf", "published", "independent")
DATASETS = ("sst2", "besstie")
NAMES = {"tfidf": "TF-IDF + LR", "published": "Published DistilBERT", "independent": "Our DistilBERT"}


def load_results():
    found = {}
    for model in MODELS:
        for dataset in DATASETS:
            path = RESULTS / f"{model}_{dataset}_metrics.json"
            if path.is_file():
                result = json.loads(path.read_text(encoding="utf-8"))
                if result.get("smoke_limit") is not None:
                    raise ValueError(f"Refusing smoke-test result: {path}")
                if result.get("model") != model or result.get("dataset") != dataset:
                    raise ValueError(f"Unexpected model/dataset in {path}")
                expected = 872 if dataset == "sst2" else 1211
                if result["n"] != expected:
                    raise ValueError(f"Incomplete evaluation {path}: {result['n']} rows")
                found[(model, dataset)] = result
    return found


def group_chart(results, group, title, filename):
    series = {model: results[(model, "besstie")]["subgroups"][group]
              for model in MODELS if (model, "besstie") in results}
    if not series:
        return
    groups = sorted(set().union(*(set(g.keys()) for g in series.values())))
    xs = np.arange(len(groups))
    width = 0.8 / len(series)
    fig, ax = plt.subplots(figsize=(max(8, 2.2 * len(groups)), 5))
    for i, (model, values) in enumerate(series.items()):
        ys = [100 * values[g]["accuracy"] if g in values else np.nan for g in groups]
        ax.bar(xs - 0.4 + width / 2 + i * width, ys, width, label=NAMES[model])
    ax.set_xticks(xs, groups)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(RESULTS / filename, dpi=200)
    plt.close(fig)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    results = load_results()
    if not results:
        raise SystemExit(f"No completed Wulver metrics found in {RESULTS}")
    lines = ["# Wulver robustness probe: SST-2 vs BESSTIE", "",
             "Only measured results are displayed. All models remain fixed when switching datasets.", "",
             "| Model | SST-2 accuracy | BESSTIE accuracy | BESSTIE - SST-2 (pp) | SST-2 macro F1 | BESSTIE macro F1 |",
             "|---|---:|---:|---:|---:|---:|"]
    for model in MODELS:
        a = results.get((model, "sst2"))
        b = results.get((model, "besstie"))
        acc_a = f"{100*a['accuracy']:.2f}%" if a else "not run"
        acc_b = f"{100*b['accuracy']:.2f}%" if b else "not run"
        delta = f"{100*(b['accuracy']-a['accuracy']):+.2f}" if a and b else "—"
        f1a = f"{a['macro_f1']:.4f}" if a else "—"
        f1b = f"{b['macro_f1']:.4f}" if b else "—"
        lines.append(f"| {NAMES[model]} | {acc_a} | {acc_b} | {delta} | {f1a} | {f1b} |")
    lines.extend(["", "## BESSTIE subgroup accuracy", ""])
    for model in MODELS:
        m = results.get((model, "besstie"))
        if not m:
            continue
        lines.append(f"### {NAMES[model]}")
        for group in ("sarcasm", "variety", "source"):
            bits = [f"{key}: {value['accuracy']:.2%} (n={value['n']})"
                    for key, value in m["subgroups"][group].items()]
            lines.append(f"- {group}: " + "; ".join(bits))
        lines.append("")
    lines.extend([
        "## Interpretation cautions", "",
        "- SST-2 and BESSTIE differ in topic, source, English variety and class balance. The difference is a distribution-shift effect, not an isolated causal effect of sarcasm.",
        "- Sarcastic and non-sarcastic subgroups may have different class balances. Compare accuracy and macro F1, and include subgroup sample counts and uncertainty intervals.",
        "- Deterministic inference with fixed checkpoints and validation examples does not provide independent random-seed replicates; report Wilson 95% intervals instead.",
        "- The BESSTIE and SST-2 validation splits were not used for training or hyperparameter selection in this experiment.",
        "- Results are specific to the fixed checkpoints evaluated, and do not establish an industry-model upper bound.",
        "",
        "BESSTIE dataset: https://huggingface.co/datasets/unswnlporg/BESSTIE",
    ])
    (RESULTS / "wulver_robustness_summary.md").write_text("\n".join(lines)+"\n", encoding="utf-8")

    available_models = [m for m in MODELS if any((m, d) in results for d in DATASETS)]
    if available_models:
        fig, ax = plt.subplots(figsize=(9, 5))
        xs = np.arange(len(available_models))
        width = 0.35
        for offset, dataset, label in ((-width/2, "sst2", "SST-2"), (width/2, "besstie", "BESSTIE")):
            vals = [100*results[(m, dataset)]["accuracy"] if (m, dataset) in results else np.nan for m in available_models]
            ax.bar(xs+offset, vals, width, label=label)
        ax.set_xticks(xs, [NAMES[m] for m in available_models])
        ax.set_ylim(0, 100)
        ax.set_ylabel("Validation accuracy (%)")
        ax.set_title("Fixed-model performance under dataset shift")
        ax.legend()
        ax.grid(axis="y", alpha=0.2)
        fig.tight_layout()
        fig.savefig(RESULTS / "sst2_vs_besstie_accuracy.png", dpi=200)
        plt.close(fig)
    group_chart(results, "sarcasm", "BESSTIE accuracy by sarcasm annotation", "besstie_sarcasm_accuracy.png")
    group_chart(results, "variety", "BESSTIE accuracy by English variety", "besstie_variety_accuracy.png")
    print((RESULTS / "wulver_robustness_summary.md").read_text(encoding="utf-8"))
    print("Figures and summary saved to", RESULTS)


if __name__ == "__main__":
    main()
