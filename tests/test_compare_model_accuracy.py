import csv
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from src.compare_model_accuracy import (
    DATASETS,
    MODELS,
    SPLITS,
    Score,
    _check_alignment,
    _load_run,
    _tfidf_score,
    export_comparison,
    load_scores,
)


def saved_run() -> dict:
    samples = [
        {"source_id": f"sst2:{index}", "text": f"Example {index}",
         "expected_sentiment": "positive" if index % 2 else "negative"}
        for index in range(872)
    ]
    return {
        "status": "complete", "sample_count": 872,
        "metadata": {
            "dataset": "sst2", "sample_size": 872, "seed": 42,
            "selection_policy": "fixed_seed_sample",
            "source": {"split": "validation", "revision": "test-revision"},
        },
        "samples": samples,
        "records": [
            {**row, "predicted_sentiment": row["expected_sentiment"], "correct": True}
            for row in samples
        ],
    }


class SavedEvaluationTests(unittest.TestCase):
    def test_incomplete_or_inconsistent_saved_records_are_rejected(self) -> None:
        for mutation, message in (
            (lambda run: run.update(status="partial"), "complete fixed-seed"),
            (lambda run: run["records"].pop(), "do not align"),
            (lambda run: run["records"][0].update(correct=False), "correctness flag"),
        ):
            with self.subTest(message=message), tempfile.TemporaryDirectory() as directory:
                run = saved_run()
                mutation(run)
                path = Path(directory) / "run.json"
                path.write_text(json.dumps(run), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, message):
                    _load_run(path, "sst2")

    def test_different_samples_and_revisions_are_rejected(self) -> None:
        reference = saved_run()
        for field in ("text", "revision"):
            run = deepcopy(reference)
            if field == "text":
                run["samples"][0]["text"] = "Different evaluation example"
            else:
                run["metadata"]["source"]["revision"] = "different-revision"
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "samples differ"):
                _check_alignment(run, reference, "comparison")

    def test_tfidf_aligns_shuffled_rows_but_rejects_wrong_text_or_accuracy(self) -> None:
        reference = saved_run()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "experiments" / "results"
            output.mkdir(parents=True)
            metrics = {
                "dataset": "stanfordnlp/sst2", "split": "validation", "num_examples": 872,
                "revision": "test-revision", "correct": 872, "accuracy": 1.0,
            }
            metrics_path = output / "tfidf_lr_sst2_metrics.json"
            metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
            rows = [
                {"sentence": row["text"], "true_label": str(index % 2),
                 "predicted_label": str(index % 2)}
                for index, row in enumerate(reference["samples"])
            ][::-1]
            predictions_path = output / "tfidf_lr_sst2_predictions.csv"

            def write_predictions() -> None:
                with predictions_path.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)

            write_predictions()
            score = _tfidf_score(root, "sst2", reference)
            self.assertEqual(score.correct, 872)
            rows[0]["sentence"] = "Not in the evaluation sample"
            write_predictions()
            with self.assertRaisesRegex(ValueError, "samples or correct count"):
                _tfidf_score(root, "sst2", reference)
            metrics["accuracy"] = 0.5
            metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "inconsistent sample count"):
                _tfidf_score(root, "sst2", reference)

    def test_loader_uses_wulver_only_for_two_besstie_scores_without_loading_seeds(self) -> None:
        base = {
            dataset: {"samples": "872", "correct": "872", "accuracy_percent": "100",
                      "split": SPLITS[dataset]}
            for dataset in DATASETS
        }
        comparison = {}
        for dataset in DATASETS[:-1]:
            row = {"samples": "872"}
            for column in ("base_random_head", "finetuned_sst2", "local_finetuned",
                           "azure_language", "azure_agent"):
                row[f"{column}_correct"] = "872"
                row[f"{column}_accuracy_percent"] = "100"
            comparison[dataset] = row
        wulver = {"datasets": {"besstie": {
            "n": 1211,
            "models": {
                "published": {"n": 1211, "correct": 1018, "accuracy": 1018 / 1211},
                "tfidf": {"n": 1211, "correct": 893, "accuracy": 893 / 1211},
            },
        }}}
        with (
            patch("src.compare_model_accuracy._table_by_dataset", side_effect=[base, comparison]),
            patch("src.compare_model_accuracy._load_run", return_value=saved_run()),
            patch("src.compare_model_accuracy._read_json", return_value=wulver) as read_json,
            patch("src.compare_model_accuracy._tfidf_score", side_effect=lambda root, dataset, reference:
                  Score(dataset, dataset, "tfidf", MODELS["tfidf"], SPLITS[dataset],
                        872, 872, "tfidf.json")),
        ):
            scores = load_scores(Path("unused"))
        self.assertEqual(len(scores), 24)
        self.assertEqual({score.panel for score in scores}, set(DATASETS))
        read_json.assert_called_once()
        self.assertEqual(read_json.call_args.args[0].name, "overall_statistical_summary.json")
        besstie = {score.model: score for score in scores if score.dataset == "BESSTIE"}
        self.assertEqual((besstie["published"].correct, besstie["published"].samples), (1018, 1211))
        self.assertEqual((besstie["tfidf"].correct, besstie["tfidf"].samples), (893, 1211))
        for model in ("base", "local", "azure", "agent"):
            self.assertEqual((besstie[model].correct, besstie[model].samples), (872, 872))

    def test_export_labels_mixed_besstie_samples_in_four_panels(self) -> None:
        scores = [
            Score("BESSTIE", "BESSTIE", "published", "Published (Wulver)", "validation",
                  1211, 1018, "wulver.json", "Different sample"),
            Score("BESSTIE", "BESSTIE", "tfidf", "TF-IDF (Wulver)", "validation",
                  1211, 893, "wulver.json", "Different sample"),
            Score("BESSTIE", "BESSTIE", "local", "Local", "validation",
                  872, 727, "local.json"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            paths = export_comparison(scores, Path(directory))
            self.assertEqual({path.suffix for path in paths}, {".csv", ".png", ".pdf", ".svg"})
            self.assertTrue(all(path.stat().st_size > 0 for path in paths))
            with paths[0].open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), len(scores))
            self.assertTrue(all(row["status"] == "available" for row in rows))
            self.assertEqual([row["samples"] for row in rows], ["1211", "1211", "872"])
            self.assertAlmostEqual(float(rows[0]["accuracy_percent"]), 100 * 1018 / 1211)
            svg = Path(directory, "model_accuracy_comparison.svg").read_text(encoding="utf-8")
            self.assertIn("Published (Wulver)", svg)
            self.assertIn("n = 1,211", svg)
            self.assertIn("n = 872", svg)
            self.assertIn('id="axes_4"', svg)
            self.assertNotIn('id="axes_5"', svg)
            self.assertNotIn("replication runs", svg)
            self.assertNotIn("N/A - no same-sample result", svg)


if __name__ == "__main__":
    unittest.main()
