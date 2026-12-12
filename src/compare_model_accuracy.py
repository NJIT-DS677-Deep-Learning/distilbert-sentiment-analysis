"""Export an offline comparison with explicit evaluation-source sample sizes."""

import csv
import json
import logging
import math
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("sst2", "go_emotions", "tweeteval", "BESSTIE")
SPLITS = {
    "sst2": "validation", "go_emotions": "test",
    "tweeteval": "test", "BESSTIE": "validation",
}
MODELS = {
    "base": "DistilBERT (random-head control)",
    "published": "DistilBERT (published SST-2)",
    "local": "DistilBERT (local fine-tuned)",
    "tfidf": "TF-IDF + logistic regression",
    "azure": "Azure Language sentiment",
    "agent": "Azure sentiment agent",
}
PANEL_TITLES = {
    "sst2": "SST-2 validation | n = 872",
    "go_emotions": "GoEmotions test | n = 872",
    "tweeteval": "TweetEval test | n = 872",
    "BESSTIE": "BESSTIE validation | mixed sample sizes",
}
STYLES = {
    "base": ("#999999", "//"),
    "published": ("#0072B2", ""),
    "local": ("#009E73", "\\\\"),
    "tfidf": ("#E69F00", ".."),
    "azure": ("#CC79A7", "xx"),
    "agent": ("#56B4E9", "++"),
}


@dataclass(frozen=True)
class Score:
    """One model's saved score, or an explicitly unavailable evaluation."""

    panel: str
    dataset: str
    model: str
    label: str
    split: str
    samples: int
    correct: int | None
    source: str
    note: str = ""

    @property
    def accuracy_percent(self) -> float | None:
        """Return percentage accuracy without converting missing scores to zero."""
        return None if self.correct is None else 100 * self.correct / self.samples


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _check_counts(samples: int, correct: int, accuracy: float, context: str) -> None:
    if (type(samples) is not int or samples <= 0 or type(correct) is not int
            or not 0 <= correct <= samples or not math.isfinite(accuracy)
            or not math.isclose(accuracy, correct / samples, abs_tol=1e-10)):
        raise ValueError(f"{context}: inconsistent sample count, correct count, or accuracy")


def _signature(row: dict) -> tuple[str, str, str]:
    return row["source_id"], row["text"], row["expected_sentiment"]


def _load_run(path: Path, dataset: str) -> dict:
    run = _read_json(path)
    meta = run["metadata"]
    if (run["status"] != "complete" or run["sample_count"] != 872
            or meta["dataset"] != dataset or meta["sample_size"] != 872
            or meta["seed"] != 42 or meta["selection_policy"] != "fixed_seed_sample"
            or meta["source"]["split"] != SPLITS[dataset]):
        raise ValueError(f"{path}: expected a complete fixed-seed 872-row {dataset} evaluation")
    samples, records = run["samples"], run["records"]
    if (len(samples) != 872 or len(records) != 872
            or len({_signature(row)[0] for row in samples}) != 872
            or [_signature(row) for row in samples] != [_signature(row) for row in records]):
        raise ValueError(f"{path}: saved samples and records do not align")
    for row in records:
        if (row["expected_sentiment"] not in ("negative", "positive")
                or type(row["correct"]) is not bool
                or row["correct"] != (row["predicted_sentiment"] == row["expected_sentiment"])):
            raise ValueError(f"{path}: invalid binary target or inconsistent correctness flag")
    return run


def _check_alignment(run: dict, reference: dict, context: str) -> None:
    keys = ("source", "sample_size", "selection_policy", "seed")
    if (any(run["metadata"][key] != reference["metadata"][key] for key in keys)
            or [_signature(row) for row in run["samples"]]
            != [_signature(row) for row in reference["samples"]]):
        raise ValueError(f"{context}: evaluation samples differ from the primary comparison")


def _table_by_dataset(path: Path, expected: set[str]) -> dict[str, dict[str, str]]:
    rows = _read_csv(path)
    table = {row["dataset"]: row for row in rows}
    if len(table) != len(rows) or set(table) != expected:
        raise ValueError(f"{path}: missing, duplicate, or unexpected datasets")
    return table


def _tfidf_score(root: Path, dataset: str, reference: dict) -> Score:
    relative = Path("experiments") / "results" / f"tfidf_lr_{dataset}_metrics.json"
    metrics = _read_json(root / relative)
    if (metrics["split"] != SPLITS[dataset] or metrics["num_examples"] != 872
            or metrics["revision"] != reference["metadata"]["source"]["revision"]
            or metrics["dataset"] != ("stanfordnlp/sst2" if dataset == "sst2" else dataset)):
        raise ValueError(f"{relative}: TF-IDF dataset, split, revision, or size mismatch")
    if dataset != "sst2" and metrics["sample_seed"] != 42:
        raise ValueError(f"{relative}: TF-IDF sampling seed mismatch")
    _check_counts(metrics["num_examples"], metrics["correct"], metrics["accuracy"], str(relative))
    predictions_path = relative.with_name(f"tfidf_lr_{dataset}_predictions.csv")
    predictions = _read_csv(root / predictions_path)
    text_column = "sentence" if dataset == "sst2" else "text"
    actual = Counter()
    correct = 0
    for row in predictions:
        if row["true_label"] not in ("0", "1") or row["predicted_label"] not in ("0", "1"):
            raise ValueError(f"{predictions_path}: non-binary prediction or target")
        actual[(row[text_column], "positive" if row["true_label"] == "1" else "negative")] += 1
        correct += row["true_label"] == row["predicted_label"]
    expected = Counter((row["text"], row["expected_sentiment"]) for row in reference["samples"])
    if actual != expected or correct != metrics["correct"]:
        raise ValueError(f"{predictions_path}: TF-IDF samples or correct count do not match")
    return Score(dataset, dataset, "tfidf", MODELS["tfidf"], SPLITS[dataset],
                 872, correct, f"{relative.as_posix()};{predictions_path.as_posix()}")


def load_scores(root: Path = ROOT) -> list[Score]:
    """Read and validate all saved scores without inference or network access."""
    base_path = Path("experiments") / "base_distilbert_results" / "accuracy_summary.csv"
    comparison_path = base_path.with_name("checkpoint_comparison_accuracy.csv")
    base = _table_by_dataset(root / base_path, set(DATASETS))
    comparison = _table_by_dataset(root / comparison_path, set(DATASETS) - {"BESSTIE"})
    wulver_path = Path("experiments") / "results" / "wulver" / "overall_statistical_summary.json"
    wulver = _read_json(root / wulver_path)["datasets"]["besstie"]
    if wulver["n"] != 1211:
        raise ValueError(f"{wulver_path}: expected the 1,211-row BESSTIE protocol")
    scores = []
    for dataset in DATASETS:
        runs = {}
        for model, folder in (
            ("azure", "azure_sentiment_results"),
            ("agent", "azure_sentiment_agent_results"),
            ("local", "finetuned_distilbert_results"),
        ):
            relative = Path("experiments") / folder / f"{dataset}_results.json"
            run = _load_run(root / relative, dataset)
            if runs:
                _check_alignment(run, runs["azure"], str(relative))
            runs[model] = run
        row = base[dataset]
        count, correct = int(row["samples"]), int(row["correct"])
        _check_counts(count, correct, float(row["accuracy_percent"]) / 100, str(base_path))
        if count != 872 or row["split"] != SPLITS[dataset]:
            raise ValueError(f"{base_path}: unexpected {dataset} sample size or split")
        primary = {
            "base": Score(dataset, dataset, "base", MODELS["base"], SPLITS[dataset],
                          count, correct, base_path.as_posix(), "Summary-level evidence; random-head control."),
        }
        for model, run in runs.items():
            folder = {"azure": "azure_sentiment_results", "agent": "azure_sentiment_agent_results",
                      "local": "finetuned_distilbert_results"}[model]
            primary[model] = Score(
                dataset, dataset, model, MODELS[model], SPLITS[dataset], 872,
                sum(record["correct"] for record in run["records"]),
                (Path("experiments") / folder / f"{dataset}_results.json").as_posix(),
            )
        if dataset == "BESSTIE":
            for model in ("published", "tfidf"):
                metrics = wulver["models"][model]
                _check_counts(metrics["n"], metrics["correct"], metrics["accuracy"], str(wulver_path))
                if metrics["n"] != wulver["n"]:
                    raise ValueError(f"{wulver_path}: Wulver model sample count mismatch")
                primary[model] = Score(
                    dataset, dataset, model, f"{MODELS[model]} (Wulver)", SPLITS[dataset],
                    metrics["n"], metrics["correct"], wulver_path.as_posix(),
                    "Wulver validation run on 1,211 rows; other BESSTIE bars use 872-row samples. "
                    "Summary-level evidence; not a same-sample comparison.",
                )
        else:
            row = comparison[dataset]
            if int(row["samples"]) != 872:
                raise ValueError(f"{comparison_path}: unexpected comparison sample count")
            for model, column in (
                ("base", "base_random_head"), ("local", "local_finetuned"),
                ("azure", "azure_language"), ("agent", "azure_agent"),
                ("published", "finetuned_sst2"),
            ):
                correct = int(row[f"{column}_correct"])
                _check_counts(872, correct, float(row[f"{column}_accuracy_percent"]) / 100,
                              f"{comparison_path}: {dataset}/{model}")
                if model != "published" and primary[model].correct != correct:
                    raise ValueError(f"{comparison_path}: stale {dataset}/{model} comparison")
            primary["published"] = Score(
                dataset, dataset, "published", MODELS["published"], SPLITS[dataset], 872,
                int(row["finetuned_sst2_correct"]), comparison_path.as_posix(),
                "Summary-level evidence; source notebook checked sample alignment.",
            )
            primary["tfidf"] = _tfidf_score(root, dataset, runs["azure"])
        scores.extend(primary[model] for model in MODELS)

    return scores


def export_comparison(scores: list[Score], output: Path) -> list[Path]:
    """Write a provenance CSV and a four-panel figure in PNG, PDF, and SVG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    output.mkdir(parents=True, exist_ok=True)
    stem = output / "model_accuracy_comparison"
    csv_path = stem.with_suffix(".csv")
    rows = [
        {**asdict(score), "accuracy_percent": score.accuracy_percent,
         "status": "unavailable" if score.correct is None else "available"}
        for score in scores
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    with plt.rc_context({"font.size": 11, "svg.fonttype": "none", "pdf.fonttype": 42}):
        fig, axes = plt.subplots(2, 2, figsize=(18, 10))
        fig.subplots_adjust(left=0.20, right=0.96, top=0.86, bottom=0.15, hspace=0.65, wspace=0.85)
        fig.suptitle("Sentiment classification accuracy by model and dataset", fontsize=20, y=0.97)
        fig.text(0.5, 0.925, "BESSTIE includes labeled Wulver results on 1,211 examples; other results use 872 examples",
                 ha="center", fontsize=12)
        for ax, (panel, title) in zip(axes.flat, PANEL_TITLES.items()):
            panel_scores = [score for score in scores if score.panel == panel]
            for position, score in enumerate(panel_scores):
                value = score.accuracy_percent
                if value is None:
                    ax.text(2, position, "N/A - no same-sample result", va="center", fontsize=10, color="#555555")
                    continue
                color, hatch = STYLES[score.model]
                ax.barh(position, value, height=0.65, color=color, hatch=hatch,
                        edgecolor="#333333", linewidth=0.5)
                ax.text(value + 1, position, f"{value:.1f}%", va="center", fontsize=10)
            labels = [
                f"{score.label}\nn = {score.samples:,}" if panel == "BESSTIE" else score.label
                for score in panel_scores
            ]
            ax.set_yticks(range(len(panel_scores)), labels, fontsize=10)
            ax.set_ylim(len(panel_scores) - 0.4, -0.6)
            ax.set_xlim(0, 110)
            ax.set_xticks(range(0, 101, 25))
            ax.xaxis.set_major_formatter(PercentFormatter(100))
            ax.set_xlabel("Accuracy")
            ax.set_title(title, fontsize=12, fontweight="bold", loc="left", pad=12)
            ax.set_axisbelow(True)
            ax.grid(axis="x", alpha=0.25)
            for edge in ("top", "right", "left"):
                ax.spines[edge].set_visible(False)
            ax.tick_params(axis="y", length=0, pad=8)
        fig.text(
            0.02, 0.055,
            "BESSTIE: published DistilBERT and TF-IDF use Wulver validation (n = 1,211); the other four bars use n = 872.\n"
            "BESSTIE is therefore not a same-sample comparison across all models. Values are descriptive, not significance claims.\n"
            "The base random head is an untrained control. Local SST-2 accuracy uses a validation-selected checkpoint.",
            fontsize=10, va="center",
        )
        paths = [csv_path]
        for extension in ("png", "pdf", "svg"):
            path = stem.with_suffix(f".{extension}")
            fig.savefig(path, dpi=300, facecolor="white")
            paths.append(path)
        plt.close(fig)
    return paths


def main() -> None:
    """Regenerate report artifacts from the repository's existing saved results."""
    paths = export_comparison(load_scores(), ROOT / "report")
    for path in paths:
        logging.info("Saved %s", path.relative_to(ROOT))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    main()
