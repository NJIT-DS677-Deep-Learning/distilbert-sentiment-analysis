"""Statistical analysis of the six fixed Wulver evaluations.

Standard-library only. Does not retrain or modify any classifier.
"""

import csv
import hashlib
import json
import math
from fractions import Fraction
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "wulver"
ASSETS = ROOT / "wulver" / "assets"

MODELS = ("published", "independent", "tfidf")

DATASETS = {
    "sst2": {
        "n": 872,
        "sha256": "3dd3b2ce78f9777bde3953869daf6847e7e9bcc5ace45b4d7f90c61031b2626f",
    },
    "besstie": {
        "n": 1211,
        "sha256": "532454cdbfd77e4abb29bee1c3c516df0c36e49c0b7340d67100689bac995c5b",
    },
}


def wilson_interval(correct, total):
    """Wilson score confidence interval, 95%, for accuracy."""
    z = 1.959963984540054
    p = correct / total
    z2 = z * z
    denominator = 1 + z2 / total

    center = (p + z2 / (2 * total)) / denominator
    margin = (
        z
        * math.sqrt(
            p * (1 - p) / total + z2 / (4 * total * total)
        )
        / denominator
    )

    return center - margin, center + margin


def exact_mcnemar_p(a_only, b_only):
    """Two-sided exact McNemar p-value via binomial probabilities."""
    discordant = a_only + b_only

    if discordant == 0:
        return 1.0

    lower = min(a_only, b_only)

    tail_numerator = sum(
        math.comb(discordant, k)
        for k in range(lower + 1)
    )

    p_value = Fraction(
        2 * tail_numerator,
        2 ** discordant,
    )

    return min(1.0, float(p_value))


def load_dataset(dataset, expected):
    path = ASSETS / f"{dataset}_validation.jsonl"

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == expected["sha256"]

    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    reference = {
        str(row["sample_id"]): row
        for row in records
    }

    assert len(records) == expected["n"]
    assert len(reference) == expected["n"]

    return reference


def load_predictions(model, dataset, reference, expected):
    prefix = RESULTS / f"{model}_{dataset}"

    metrics = json.loads(
        Path(f"{prefix}_metrics.json").read_text()
    )

    with Path(f"{prefix}_predictions.csv").open(
        newline="", encoding="utf-8"
    ) as f:
        rows = list(csv.DictReader(f))

    predictions = {
        row["sample_id"]: row
        for row in rows
    }

    assert len(rows) == expected["n"]
    assert len(predictions) == expected["n"]
    assert set(predictions) == set(reference)

    assert metrics["model"] == model
    assert metrics["dataset"] == dataset
    assert metrics["n"] == expected["n"]
    assert metrics["data_sha256"] == expected["sha256"]

    correct = 0
    confusion = [[0, 0], [0, 0]]

    for sample_id, original in reference.items():
        row = predictions[sample_id]

        assert row["text"] == original["text"]

        true = int(row["true_label"])
        pred = int(row["predicted_label"])

        assert true == int(original["true_label"])
        assert true in (0, 1)
        assert pred in (0, 1)

        is_correct = int(true == pred)
        assert int(row["correct"]) == is_correct

        correct += is_correct
        confusion[true][pred] += 1

    assert correct == metrics["correct"]
    assert confusion == metrics["confusion_matrix"]
    assert math.isclose(
        metrics["accuracy"],
        correct / expected["n"],
        abs_tol=1e-10,
    )

    return predictions, metrics


def compare_models(a_name, b_name, a_preds, b_preds):
    a_only = 0
    b_only = 0
    both_correct = 0
    both_wrong = 0

    for sample_id in a_preds:
        a_correct = int(a_preds[sample_id]["correct"]) == 1
        b_correct = int(b_preds[sample_id]["correct"]) == 1

        if a_correct and b_correct:
            both_correct += 1
        elif a_correct:
            a_only += 1
        elif b_correct:
            b_only += 1
        else:
            both_wrong += 1

    total = len(a_preds)

    return {
        "model_a": a_name,
        "model_b": b_name,
        "both_correct": both_correct,
        "a_only_correct": a_only,
        "b_only_correct": b_only,
        "both_wrong": both_wrong,
        "discordant": a_only + b_only,
        "accuracy_difference_pp": 100 * (a_only - b_only) / total,
        "mcnemar_exact_p": exact_mcnemar_p(a_only, b_only),
    }


def main():
    report = {
        "confidence_level": 0.95,
        "datasets": {},
        "paired_tests": [],
    }

    for dataset, expected in DATASETS.items():
        reference = load_dataset(dataset, expected)
        all_predictions = {}

        report["datasets"][dataset] = {
            "n": expected["n"],
            "data_sha256": expected["sha256"],
            "models": {},
        }

        print(f"\n=== {dataset.upper()} ===")
        print("Overall accuracy and Wilson 95% intervals:")

        for model in MODELS:
            predictions, metrics = load_predictions(
                model, dataset, reference, expected
            )

            all_predictions[model] = predictions

            correct = metrics["correct"]
            accuracy = correct / expected["n"]
            low, high = wilson_interval(
                correct, expected["n"]
            )

            report["datasets"][dataset]["models"][model] = {
                "n": expected["n"],
                "correct": correct,
                "accuracy": accuracy,
                "macro_f1": metrics["macro_f1"],
                "wilson_95_lower": low,
                "wilson_95_upper": high,
            }

            print(
                f"  {model:12s} "
                f"{accuracy * 100:7.3f}% "
                f"[{low * 100:.3f}%, {high * 100:.3f}%]"
            )

        for a_name, b_name in combinations(MODELS, 2):
            comparison = compare_models(
                a_name,
                b_name,
                all_predictions[a_name],
                all_predictions[b_name],
            )
            comparison["dataset"] = dataset
            report["paired_tests"].append(comparison)

    # Holm correction over all six preplanned paired tests.
    tests = report["paired_tests"]
    ordered = sorted(
        tests,
        key=lambda row: row["mcnemar_exact_p"],
    )

    adjusted_so_far = 0.0

    for rank, test in enumerate(ordered):
        candidate = min(
            1.0,
            (len(tests) - rank) * test["mcnemar_exact_p"],
        )
        adjusted_so_far = max(adjusted_so_far, candidate)
        test["mcnemar_holm_p"] = adjusted_so_far

    print("\n=== PAIRED MODEL COMPARISONS ===")

    for test in tests:
        print(
            f"{test['dataset']:7s} "
            f"{test['model_a']:12s} vs "
            f"{test['model_b']:12s}: "
            f"discordant={test['discordant']:4d}, "
            f"A-only={test['a_only_correct']:4d}, "
            f"B-only={test['b_only_correct']:4d}, "
            f"delta={test['accuracy_difference_pp']:+.3f} pp, "
            f"p={test['mcnemar_exact_p']:.6g}, "
            f"Holm p={test['mcnemar_holm_p']:.6g}"
        )

    print("\n=== ACCURACY CHANGE: SST-2 TO BESSTIE ===")

    for model in MODELS:
        sst2 = report["datasets"]["sst2"]["models"][model]
        besstie = report["datasets"]["besstie"]["models"][model]

        difference = 100 * (
            besstie["accuracy"] - sst2["accuracy"]
        )

        print(f"  {model:12s}: {difference:+.3f} pp")

    output = RESULTS / "overall_statistical_summary.json"
    output.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"\nSaved: {output}")
    print("STATISTICAL ANALYSIS COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
