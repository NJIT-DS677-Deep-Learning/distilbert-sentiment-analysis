# SST-2 validation comparison

| Metric | TF-IDF + logistic regression | DistilBERT |
|---|---:|---:|
| Correct predictions | 716/872 | 794/872 |
| Accuracy | 82.11% | 91.06% |
| Error rate | 17.89% | 8.94% |
| Positive-class F1 | 83.12% | 91.37% |
| Macro F1 | 82.05% | 91.04% |

| Actual sentiment | Baseline predicted negative | Baseline predicted positive | DistilBERT predicted negative | DistilBERT predicted positive |
|---|---:|---:|---:|---:|
| Negative | 332 | 96 | 381 | 47 |
| Positive | 60 | 384 | 31 | 413 |

DistilBERT results were reported by Travis in PR #11.
