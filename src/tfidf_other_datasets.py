import csv
import hashlib
import json
import random
from io import StringIO
from pathlib import Path
from urllib.request import urlopen

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

# Same samples as Jeff's notebooks (experiments/azure_sentiment_eval.ipynb):
# 872 rows per dataset, chosen with random.Random(42) from the eligible rows.
sample_size = 872
seed = 42
go_revision = "7951440944924ac61b6e2f9a2a3c715834005c40"
go_url = f"https://raw.githubusercontent.com/google-research/google-research/{go_revision}/goemotions/data"
tweeteval_revision = "b3a375baf0f409c77e6bc7aa35102b7b3534f8be"

# Expected negative/positive counts provide a basic sampling check.
# Matching counts alone do not confirm identical examples.
expected_counts = {"go_emotions": (297, 575), "tweeteval": (526, 346)}

root = Path(__file__).resolve().parents[1]
output = root / "experiments" / "results"
model_path = output / "tfidf_lr_sst2_pipeline.joblib"


def read_go_file(name):
    with urlopen(f"{go_url}/{name}", timeout=60) as response:
        return response.read().decode("utf-8")


def load_go_emotions():
    names = read_go_file("emotions.txt").splitlines()
    groups = json.loads(read_go_file("sentiment_mapping.json"))
    mapping = {emotion: group for group, emotions in groups.items() for emotion in emotions}
    mapping["neutral"] = "neutral"
    reader = csv.reader(StringIO(read_go_file("test.tsv")), delimiter="\t", quoting=csv.QUOTE_NONE)
    rows = []
    for text, emotion_ids, source_id in reader:
        found = {mapping[names[int(i)]] for i in emotion_ids.split(",")}
        # Keep a comment only when all of its emotions are positive or all are negative.
        if found in ({"positive"}, {"negative"}):
            rows.append({"sample_id": source_id, "text": text, "true_label": int(found == {"positive"})})
    return rows


def load_tweeteval():
    from datasets import load_dataset

    data = load_dataset("cardiffnlp/tweet_eval", "sentiment", split="test", revision=tweeteval_revision)
    rows = []
    for index, row in enumerate(data):
        if row["label"] == 1:  # 0 = negative, 1 = neutral (dropped), 2 = positive
            continue
        rows.append({"sample_id": f"sentiment:{index}", "text": row["text"], "true_label": int(row["label"] == 2)})
    return rows


def evaluate(name, split, revision, rows, model, model_sha256):
    sample = pd.DataFrame(random.Random(seed).sample(rows, sample_size))
    counts = (int((sample.true_label == 0).sum()), int((sample.true_label == 1).sum()))
    if counts != expected_counts[name]:
        raise RuntimeError(f"{name}: got {counts} negative/positive rows, Jeff's sample has {expected_counts[name]}")

    sample["predicted_label"] = model.predict(sample.text)
    sample["positive_probability"] = model.predict_proba(sample.text)[:, 1]
    sample.to_csv(output / f"tfidf_lr_{name}_predictions.csv", index=False)

    y, y_pred = sample.true_label, sample.predicted_label
    correct = int((y == y_pred).sum())
    metrics = {
        "model": "TF-IDF + logistic regression",
        "trained_on": "stanfordnlp/sst2 train (not retrained)",
        "dataset": name,
        "split": split,
        "revision": revision,
        "num_examples": len(sample),
        "negative_examples": counts[0],
        "positive_examples": counts[1],
        "sample_seed": seed,
        "correct": correct,
        "accuracy": accuracy_score(y, y_pred),
        "f1_positive": f1_score(y, y_pred),
        "f1_macro": f1_score(y, y_pred, average="macro"),
        "confusion_matrix": confusion_matrix(y, y_pred, labels=[0, 1]).tolist(),
        "model_sha256": model_sha256,
    }
    (output / f"tfidf_lr_{name}_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def main():
    if not model_path.exists():
        raise SystemExit(f"Missing {model_path}. Run src/tfidf_baseline.py first.")
    model = joblib.load(model_path)
    model_sha256 = hashlib.sha256(model_path.read_bytes()).hexdigest()

    results = [
        evaluate("go_emotions", "test", go_revision, load_go_emotions(), model, model_sha256),
        evaluate("tweeteval", "test", tweeteval_revision, load_tweeteval(), model, model_sha256),
    ]

    # Summary in the same layout as Jeff's accuracy_summary.csv files, with SST-2 included.
    sst2 = json.loads((output / "tfidf_lr_sst2_metrics.json").read_text())
    matrix = sst2["confusion_matrix"]
    summary = [{
        "dataset": "sst2", "split": "validation", "samples": sst2["num_examples"],
        "negative_samples": sum(matrix[0]), "positive_samples": sum(matrix[1]),
        "correct": sst2["correct"], "accuracy": sst2["accuracy"],
    }]
    for m in results:
        summary.append({
            "dataset": m["dataset"], "split": m["split"], "samples": m["num_examples"],
            "negative_samples": m["negative_examples"], "positive_samples": m["positive_examples"],
            "correct": m["correct"], "accuracy": m["accuracy"],
        })
    table = pd.DataFrame(summary).sort_values("dataset")
    table["accuracy_percent"] = table.accuracy * 100
    table.to_csv(output / "tfidf_lr_accuracy_summary.csv", index=False)

    for row in table.itertuples():
        print(f"{row.dataset}: {row.correct}/{row.samples} correct ({row.accuracy_percent:.2f}%)")
    print(f"Results saved to {output}")


if __name__ == "__main__":
    main()
