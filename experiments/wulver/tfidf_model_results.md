# TF-IDF + Logistic Regression — Wulver Robustness Results

**Evaluation date:** December 5, 2026

**SLURM job ID:** `1748244`

**Model:** Teammate-trained TF-IDF + Logistic Regression classifier

**Artifact:** `experiments/results/tfidf_lr_sst2_pipeline.joblib`

**Artifact SHA-256:** `8bf2acd134840099709e1213cebbe9de7e9c651f686a4bc8a353e90ff971b4b1`

## Model Configuration

The provided artifact is a fitted scikit-learn `Pipeline` containing:

1. `TfidfVectorizer`
2. `LogisticRegression`

Inspection confirmed:

| Property | Value |
|---|---|
| Vocabulary size | 80,595 |
| Classifier coefficient shape | `(1, 80595)` |
| Class labels | `[0, 1]` |
| Serialization scikit-learn version | 1.8.0 |
| Wulver inference scikit-learn version | 1.9.1 |

The provided pipeline was evaluated without retraining, refitting, or modifying the model.

## Evaluation Setup

The fixed pipeline was evaluated on SST-2 validation and BESSTIE validation through the standardized Wulver robustness evaluator.

Both evaluations ran sequentially in a single CPU SLURM job, `1748244`, which completed successfully with exit code `0:0` and an elapsed time of 45 seconds.

## Overall Results

| Metric | SST-2 | BESSTIE |
|---|---:|---:|
| Examples | 872 | 1,211 |
| Correct predictions | 716 | 893 |
| Accuracy | 82.1101% | 73.7407% |
| Macro F1 | 0.8205 | 0.7374 |
| Confusion matrix | `[[332, 96], [60, 384]]` | `[[453, 157], [161, 440]]` |

Accuracy decreased by approximately **8.37 percentage points** from SST-2 to BESSTIE.

The SST-2 accuracy reproduced the teammate's previously reported result of approximately 82.11%.

## Comparison With DistilBERT

| Model | SST-2 Accuracy | BESSTIE Accuracy | Change |
|---|---:|---:|---:|
| Published DistilBERT | 91.06% | 84.06% | −6.99 pp |
| Independent DistilBERT | 89.79% | 84.06% | −5.73 pp |
| TF-IDF + LR | 82.11% | 73.74% | −8.37 pp |

Both DistilBERT checkpoints achieved higher accuracy than TF-IDF on both validation datasets.

TF-IDF showed the largest observed absolute accuracy decrease between the two datasets. These comparisons are descriptive and do not by themselves establish statistical significance.

## BESSTIE Subgroup Analysis

| Subgroup | Examples | Accuracy | Macro F1 |
|---|---:|---:|---:|
| Non-sarcastic | 1,036 | 74.61% | 0.7436 |
| Sarcastic | 175 | 68.57% | 0.4394 |
| Australian English | 371 | 75.74% | 0.7550 |
| Indian English | 454 | 71.81% | 0.7171 |
| British English | 386 | 74.09% | 0.7409 |
| Google reviews | 603 | 77.61% | 0.7465 |
| Reddit comments | 608 | 69.90% | 0.6541 |

### Sarcasm

TF-IDF achieved 68.57% accuracy and 0.4394 macro F1 on the sarcastic subset, compared with 74.61% accuracy and 0.7436 macro F1 on non-sarcastic examples.

The sarcastic subset contains 171 negative examples and only 4 positive examples, making overall accuracy potentially misleading. Macro F1 provides an additional perspective but is also unstable for such a small positive class.

### English Varieties

Accuracy was highest for Australian English (75.74%), followed by British English (74.09%) and Indian English (71.81%).

These observed differences may reflect differences in content, label distributions, and other dataset characteristics rather than effects attributable solely to English variety.

### Data Sources

TF-IDF achieved 77.61% accuracy on Google reviews and 69.90% on Reddit comments.

The observed difference was approximately 7.71 percentage points. Source-specific differences in language and sentiment distributions may contribute to this result.

## Cross-Version Reproducibility Validation

The pipeline was serialized under scikit-learn 1.8.0, while the Wulver evaluation used scikit-learn 1.9.1. Loading the pipeline on Wulver produced version-compatibility warnings.

To investigate these warnings, an isolated local Python 3.11.18 environment was created with scikit-learn 1.8.0.

The original pipeline was loaded without modification, and predictions were recomputed for both pinned validation datasets.

| Check | SST-2 | BESSTIE |
|---|---:|---:|
| Examples compared | 872 | 1,211 |
| Predicted-class disagreements | 0 | 0 |
| Maximum absolute probability difference | 1.11 × 10⁻¹⁶ | 2.78 × 10⁻¹⁶ |
| Probability differences above 10⁻⁶ | 0 | 0 |

Both versions generated identical predicted classes for all 2,083 examples. The negligible probability differences did not affect classification results.

This supports retaining the Wulver results despite the serialization-version warnings. It does not establish general cross-version compatibility for other inputs or environments.

## Reproducibility and Outputs

**SST-2 validation SHA-256:** `3dd3b2ce78f9777bde3953869daf6847e7e9bcc5ace45b4d7f90c61031b2626f`

**BESSTIE validation SHA-256:** `532454cdbfd77e4abb29bee1c3c516df0c36e49c0b7340d67100689bac995c5b`

Generated outputs:

- `experiments/results/wulver/tfidf_sst2_metrics.json`
- `experiments/results/wulver/tfidf_sst2_predictions.csv`
- `experiments/results/wulver/tfidf_besstie_metrics.json`
- `experiments/results/wulver/tfidf_besstie_predictions.csv`

Execution logs:

- `experiments/wulver/logs/ds677_tfidf_robustness.1748244.out`
- `experiments/wulver/logs/ds677_tfidf_robustness.1748244.err`

All output files were validated against dataset checksums, expected sample counts, unique sample IDs, correct-prediction totals, and confusion-matrix counts.

## Limitations

This evaluation measures performance on two fixed validation datasets using a single trained TF-IDF pipeline.

The datasets differ in domain, content, and potentially sentiment-label distributions. Consequently, performance differences should not automatically be attributed to domain shift alone or interpreted as causal effects.

The final comparative analysis will include confidence intervals, paired model comparisons, and subgroup figures.
