import json
from pathlib import Path
from urllib.request import urlretrieve

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

revision = "8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb"
base_url = f"https://huggingface.co/datasets/stanfordnlp/sst2/resolve/{revision}/data"
root = Path(__file__).resolve().parents[1]
data_dir = root / "data"
output = root / "experiments" / "results"
data_dir.mkdir(exist_ok=True)
output.mkdir(parents=True, exist_ok=True)


def load_split(name):
    path = data_dir / f"{name}.parquet"
    if not path.exists():
        print(f"Downloading the SST-2 {name} split...", flush=True)
        temp = path.with_suffix(".part")
        urlretrieve(f"{base_url}/{name}-00000-of-00001.parquet", temp)
        temp.replace(path)
    return pd.read_parquet(path)


train = load_split("train")
validation = load_split("validation")

# Keep identical training phrases together when choosing the regularization.
groups = train.groupby("sentence").label.mean()
fit_text, tune_text = train_test_split(
    groups.index.to_numpy(dtype=object), test_size=0.15, random_state=42, stratify=groups.ge(0.5)
)
fit = train[train.sentence.isin(fit_text)]
tune = train[train.sentence.isin(tune_text)]

model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
    ("classifier", LogisticRegression(
        solver="liblinear", random_state=42, max_iter=500
    )),
])

scores = {}
for c in (1.0, 4.0):
    model.set_params(classifier__C=c)
    model.fit(fit.sentence, fit.label)
    scores[c] = model.score(tune.sentence, tune.label)

best_c = max(scores, key=scores.get)
model.set_params(classifier__C=best_c)
model.fit(train.sentence, train.label)
predictions = model.predict(validation.sentence)

correct = int((predictions == validation.label).sum())
total = len(validation)
accuracy = accuracy_score(validation.label, predictions)
report = classification_report(validation.label, predictions, output_dict=True)
matrix = confusion_matrix(validation.label, predictions, labels=[0, 1]).tolist()

prediction_table = validation[["idx", "sentence", "label"]].rename(
    columns={"label": "true_label"}
)
prediction_table["predicted_label"] = predictions
prediction_table["positive_probability"] = model.predict_proba(validation.sentence)[:, 1]
prediction_table.to_csv(output / "tfidf_lr_sst2_predictions.csv", index=False)
joblib.dump(model, output / "tfidf_lr_sst2_pipeline.joblib", compress=3)

metrics = {
    "model": "TF-IDF + logistic regression",
    "split": "validation",
    "num_examples": total,
    "f1_positive": report["1"]["f1-score"],
    "f1_macro": report["macro avg"]["f1-score"],
    "dataset": "stanfordnlp/sst2",
    "revision": revision,
    "training_rows": len(train),
    "validation_rows": total,
    "tuning_accuracy": scores,
    "selected_C": best_c,
    "correct": correct,
    "accuracy": accuracy,
    "classification_report": report,
    "confusion_matrix": matrix,
}
(output / "tfidf_lr_sst2_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

# DistilBERT figures are from Travis's reported run on the same validation set.
results = f"""# SST-2 validation comparison

| Metric | TF-IDF + logistic regression | DistilBERT |
|---|---:|---:|
| Correct predictions | {correct}/{total} | 794/872 |
| Accuracy | {accuracy:.2%} | 91.06% |
| Error rate | {1 - accuracy:.2%} | 8.94% |
| Positive-class F1 | {report['1']['f1-score']:.2%} | 91.37% |
| Macro F1 | {report['macro avg']['f1-score']:.2%} | 91.04% |

| Actual sentiment | Baseline predicted negative | Baseline predicted positive | DistilBERT predicted negative | DistilBERT predicted positive |
|---|---:|---:|---:|---:|
| Negative | {matrix[0][0]} | {matrix[0][1]} | 381 | 47 |
| Positive | {matrix[1][0]} | {matrix[1][1]} | 31 | 413 |

DistilBERT results were reported by Travis in PR #11.
"""
(output / "tfidf_lr_sst2_comparison.md").write_text(results)
print(f"\nBaseline: {correct}/{total} correct ({accuracy:.2%})")
print(f"Results saved to {output}")
