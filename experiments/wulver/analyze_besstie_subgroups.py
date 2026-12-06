"""BESSTIE subgroup analysis for three fixed sentiment classifiers.

Computes accuracy Wilson intervals, macro F1, confusion matrices,
class support, and class-specific recall. No model retraining.
"""

import json
import math

from analyze_robustness import (
    DATASETS,
    MODELS,
    RESULTS,
    load_dataset,
    load_predictions,
    wilson_interval,
)

DATASET = "besstie"
GROUP_FIELDS = ("sarcasm", "variety", "source")


def calculate_group_metrics(predictions, sample_ids, reference):
    """Compute subgroup metrics from aligned predictions."""
    confusion = [[0, 0], [0, 0]]

    for sample_id in sample_ids:
        true = int(reference[sample_id]["true_label"])
        pred = int(predictions[sample_id]["predicted_label"])
        confusion[true][pred] += 1

    total = len(sample_ids)
    correct = confusion[0][0] + confusion[1][1]

    negative_count = sum(confusion[0])
    positive_count = sum(confusion[1])

    assert negative_count + positive_count == total

    accuracy = correct / total
    low, high = wilson_interval(correct, total)

    f1_scores = []
    recalls = {}

    for label, name in ((0, "negative"), (1, "positive")):
        tp = confusion[label][label]
        fn = sum(confusion[label]) - tp
        fp = sum(confusion[row][label] for row in (0, 1)) - tp

        denominator = 2 * tp + fp + fn
        f1 = 2 * tp / denominator if denominator else 0.0
        f1_scores.append(f1)

        support = tp + fn

        if support:
            recall = tp / support
            recall_low, recall_high = wilson_interval(tp, support)
        else:
            recall = None
            recall_low = None
            recall_high = None

        recalls[name] = {
            "support": support,
            "correct": tp,
            "recall": recall,
            "wilson_95_lower": recall_low,
            "wilson_95_upper": recall_high,
        }

    return {
        "n": total,
        "correct": correct,
        "accuracy": accuracy,
        "wilson_95_lower": low,
        "wilson_95_upper": high,
        "macro_f1": sum(f1_scores) / 2,
        "confusion_matrix": confusion,
        "class_recall": recalls,
    }


def main():
    expected = DATASETS[DATASET]
    reference = load_dataset(DATASET, expected)

    predictions_by_model = {}
    metrics_by_model = {}

    for model in MODELS:
        predictions, metrics = load_predictions(
            model, DATASET, reference, expected
        )
        predictions_by_model[model] = predictions
        metrics_by_model[model] = metrics

    report = {
        "dataset": DATASET,
        "n": expected["n"],
        "data_sha256": expected["sha256"],
        "confidence_level": 0.95,
        "groups": {},
    }

    for field in GROUP_FIELDS:
        groups = {}

        for sample_id, original in reference.items():
            value = str(original[field])
            groups.setdefault(value, []).append(sample_id)

        assert sum(len(ids) for ids in groups.values()) == expected["n"]

        report["groups"][field] = {}

        print(f"\n=== {field.upper()} ===")

        for value, sample_ids in sorted(groups.items()):
            negatives = sum(
                int(reference[sid]["true_label"]) == 0
                for sid in sample_ids
            )
            positives = len(sample_ids) - negatives

            subgroup_result = {
                "n": len(sample_ids),
                "negative_support": negatives,
                "positive_support": positives,
                "models": {},
            }

            print(
                f"\n{value}: n={len(sample_ids)}, "
                f"negative={negatives}, positive={positives}"
            )

            for model in MODELS:
                predictions = predictions_by_model[model]

                # Verify metadata agreement between the original
                # dataset and each model's saved prediction CSV.
                for sample_id in sample_ids:
                    assert str(predictions[sample_id][field]) == value

                stats = calculate_group_metrics(
                    predictions, sample_ids, reference
                )

                # Independently reproduce the subgroup statistics
                # recorded during the original Wulver evaluation.
                saved = metrics_by_model[model]["subgroups"][field][value]

                assert stats["n"] == saved["n"]
                assert math.isclose(
                    stats["accuracy"],
                    saved["accuracy"],
                    rel_tol=0,
                    abs_tol=1e-10,
                )
                assert math.isclose(
                    stats["macro_f1"],
                    saved["macro_f1"],
                    rel_tol=0,
                    abs_tol=1e-10,
                )

                subgroup_result["models"][model] = stats

                positive_recall = stats["class_recall"]["positive"]["recall"]

                print(
                    f"  {model:12s} "
                    f"accuracy={stats['accuracy']:.2%} "
                    f"CI=[{stats['wilson_95_lower']:.2%}, "
                    f"{stats['wilson_95_upper']:.2%}] "
                    f"macro_F1={stats['macro_f1']:.4f} "
                    f"positive_recall="
                    f"{positive_recall:.2%}"
                    if positive_recall is not None
                    else (
                        f"  {model:12s} "
                        f"accuracy={stats['accuracy']:.2%} "
                        f"positive_recall=N/A"
                    )
                )

            report["groups"][field][value] = subgroup_result

    # Explicit check for the severely imbalanced sarcasm group.
    sarcastic = report["groups"]["sarcasm"]["1"]
    assert sarcastic["n"] == 175
    assert sarcastic["negative_support"] == 171
    assert sarcastic["positive_support"] == 4

    output = RESULTS / "besstie_subgroup_statistical_summary.json"
    output.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"\nSaved: {output}")
    print("ALL BESSTIE SUBGROUP ANALYSIS CHECKS PASSED.")


if __name__ == "__main__":
    main()
