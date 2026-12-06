# Independent DistilBERT — Wulver Robustness Results

**Evaluation date:** December 5, 2026

**Evaluation Git commit:** `e0ac3a88a34ff4e42122f2719794256cd3fb1d62`

**Model:** Independently fine-tuned `distilbert/distilbert-base-uncased`

**Checkpoint location:** `experiments/models/distilbert-sst2-finetuned/`

**Model weights SHA-256:** `8c31a7703c011d7ef8827cc005886c25a560b132476368924a27b041a1bc45e5`

## Training Configuration

The independently fine-tuned DistilBERT checkpoint was provided by a project teammate. Its training summary records the following configuration:

| Parameter | Value |
|---|---|
| Training dataset | SST-2 |
| Training examples | 67,349 |
| Validation examples | 872 |
| Epochs | 3 |
| Learning rate | 2e-5 |
| Training batch size | 16 |
| Evaluation batch size | 32 |
| Maximum sequence length | 128 |
| Random seed | 42 |
| Weight decay | 0.01 |
| Model selection metric | Macro F1 |
| Mixed precision training | FP16 |

The provided checkpoint was evaluated without retraining or changing its weights.

## Evaluation Setup

The same independently fine-tuned checkpoint was evaluated on SST-2 validation and BESSTIE validation using the standardized Wulver evaluation pipeline.

Both evaluations ran as SLURM GPU batch jobs using the existing Python environment and an NVIDIA A100 MIG allocation. The tokenizer and inference configuration were held constant across datasets.

## Overall Results

| Metric | SST-2 Validation | BESSTIE Validation |
|---|---:|---:|
| SLURM job ID | 1748143 | 1748149 |
| Examples | 872 | 1,211 |
| Correct predictions | 783 | 1,018 |
| Accuracy | 89.7936% | 84.0628% |
| Macro F1 | 0.8978 | 0.8406 |
| Confusion matrix | [[377, 51], [38, 406]] | [[513, 97], [96, 505]] |

Both jobs completed successfully with exit code `0:0`.

The independent checkpoint reproduced the validation accuracy reported in the teammate's training summary: 89.7936%.

On BESSTIE, accuracy decreased by approximately **5.73 percentage points** relative to SST-2.

## Comparison With Published DistilBERT

| Metric | Published Model | Independent Model |
|---|---:|---:|
| SST-2 accuracy | 91.06% | 89.79% |
| BESSTIE accuracy | 84.06% | 84.06% |
| Accuracy degradation | −6.99 pp | −5.73 pp |

The published model achieved higher SST-2 accuracy, but both models achieved the same BESSTIE accuracy of 84.0628% and macro F1 of approximately 0.8406.

Their predictions were not identical. The classifiers disagreed on 37 of 872 SST-2 examples and 96 of 1,211 BESSTIE examples. On BESSTIE, each model correctly classified 48 examples that the other model misclassified.

This demonstrates that equal aggregate performance does not imply identical predictions.

## BESSTIE Subgroup Results

| Group | Examples | Accuracy | Macro F1 |
|---|---:|---:|---:|
| Non-sarcastic | 1,036 | 83.40% | 0.8309 |
| Sarcastic | 175 | 88.00% | 0.5786 |
| Australian English | 371 | 84.37% | 0.8423 |
| Indian English | 454 | 79.30% | 0.7929 |
| British English | 386 | 89.38% | 0.8935 |
| Google reviews | 603 | 86.40% | 0.8263 |
| Reddit comments | 608 | 81.74% | 0.7641 |

### Sarcasm

The independent model achieved 88.00% accuracy on the sarcastic subgroup, compared with 83.43% for the published checkpoint.

However, the sarcastic subset contains 171 negative examples and only 4 positive examples. The independent model's sarcasm macro F1 was 0.5786.

These results must be interpreted in light of extreme class imbalance. Higher accuracy does not necessarily establish better recognition of sarcasm or positive sentiment.

### English Varieties

The independent model achieved its highest accuracy on British English at 89.38%, followed by Australian English at 84.37% and Indian English at 79.30%.

The observed difference between British and Indian English was approximately 10.08 percentage points. This is descriptive and does not establish statistical significance or causation.

### Data Sources

Accuracy was 86.40% on Google reviews and 81.74% on Reddit comments.

Differences in language, topic, and sentiment-label distribution may contribute to this performance gap.

## Reproducibility

**SST-2 validation SHA-256:** `3dd3b2ce78f9777bde3953869daf6847e7e9bcc5ace45b4d7f90c61031b2626f`

**BESSTIE validation SHA-256:** `532454cdbfd77e4abb29bee1c3c516df0c36e49c0b7340d67100689bac995c5b`

Both datasets and the model checkpoint were transferred to Wulver and verified by SHA-256 checksums.

Evaluation outputs were validated against sample counts, unique sample IDs, correct-prediction totals, confusion matrices, and dataset checksums.

The metrics and predictions are stored under `experiments/results/wulver/`. SLURM execution logs remain in `experiments/wulver/logs/` on Wulver.

## Limitations and Next Steps

This comparison covers two DistilBERT checkpoints. The TF-IDF + Logistic Regression pipeline still needs to be evaluated on SST-2 and BESSTIE.

The final analysis will incorporate all three classifiers, accuracy confidence intervals, subgroup comparisons, and figures.

Observed dataset and subgroup performance differences should not be interpreted as causal effects without additional controls.
