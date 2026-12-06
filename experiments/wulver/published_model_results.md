# Published DistilBERT — Wulver Robustness Results

**Evaluation date:** December 5, 2026
**Git commit:** `b26c5f05d025e704199d5c79dd0fd08ac93cc233`
**Model:** `distilbert/distilbert-base-uncased-finetuned-sst-2-english`
**Model revision:** `714eb0fa89d2f80546fda750413ed43d93601a13`
**Model weights SHA-256:** `7c3919835e442510166d267fe7cbe847e0c51cd26d9ba07b89a57b952b49b8aa`

## Evaluation Setup

The published SST-2-fine-tuned DistilBERT checkpoint was evaluated without retraining on two datasets: SST-2 validation (in-domain) and BESSTIE validation (out-of-domain). The checkpoint, tokenizer, preprocessing, batch size (32), and maximum sequence length (128) were held constant. Evaluation used the existing Wulver Conda environment and NVIDIA A100 MIG GPU allocation through SLURM batch jobs.

Both jobs completed with exit code `0:0`.

## Overall Results

| Metric | SST-2 Validation | BESSTIE Validation |
|---|---:|---:|
| SLURM job ID | 1747998 | 1748006 |
| Examples | 872 | 1,211 |
| Correct predictions | 794 | 1,018 |
| Accuracy | 91.0550% | 84.0628% |
| Macro F1 | 0.9104 | 0.8406 |
| Confusion matrix | [[381, 47], [31, 413]] | [[516, 94], [99, 502]] |

The published model reproduced the previously observed SST-2 accuracy of 91.06% exactly. On BESSTIE, its accuracy decreased by approximately **6.99 percentage points**, while macro F1 decreased by approximately **0.0698**.

These findings indicate reduced performance on the out-of-domain evaluation data. Because the datasets differ in multiple ways, this comparison does not isolate the causal effect of any single linguistic feature.

## BESSTIE Subgroup Results

| Group | Examples | Accuracy | Macro F1 |
|---|---:|---:|---:|
| Non-sarcastic | 1,036 | 84.17% | 0.8393 |
| Sarcastic | 175 | 83.43% | 0.5397 |
| Australian English | 371 | 83.29% | 0.8314 |
| Indian English | 454 | 81.94% | 0.8194 |
| British English | 386 | 87.31% | 0.8729 |
| Google reviews | 603 | 86.90% | 0.8361 |
| Reddit comments | 608 | 81.25% | 0.7602 |

### Sarcasm and Class Imbalance

The sarcastic subgroup contains 171 negative examples and only 4 positive examples. Its confusion matrix is `[[143, 28], [1, 3]]`.

Positive-class precision is 0.0968 and positive-class F1 is 0.1714. Although the subgroup's accuracy is 83.43%, its macro F1 is only 0.5397.

This discrepancy is strongly influenced by extreme label imbalance and false-positive predictions. Conclusions about sarcasm-specific robustness therefore require caution, particularly because the positive class contains only four examples.

### Source Differences

Accuracy on Google reviews was 86.90%, compared with 81.25% on Reddit comments. However, positive sentiment accounts for 450 of 603 Google examples and only 151 of 608 Reddit examples. Differences in label composition may contribute to the performance gap.

### English Varieties

British English achieved the highest observed accuracy at 87.31%, followed by Australian English at 83.29% and Indian English at 81.94%. These are descriptive subgroup differences; no causal attribution or statistical significance is established here.

## Reproducibility and Validation

**SST-2 validation SHA-256:** `3dd3b2ce78f9777bde3953869daf6847e7e9bcc5ace45b4d7f90c61031b2626f`

**BESSTIE validation SHA-256:** `532454cdbfd77e4abb29bee1c3c516df0c36e49c0b7340d67100689bac995c5b`

Both SLURM jobs completed successfully. Metrics JSON and predictions CSV files were generated, and validation checks confirmed example counts, prediction counts, correct-prediction totals, confusion matrices, and dataset checksums.

Results are stored in `experiments/results/wulver/`, with execution logs in `experiments/wulver/logs/` on Wulver.

## Limitations and Next Steps

These results cover the published DistilBERT model only. The independently fine-tuned DistilBERT checkpoint and TF-IDF + Logistic Regression baseline must also be evaluated on SST-2 and BESSTIE before comparing robustness across all three classifiers.

The final analysis should include uncertainty intervals, additional subgroup comparisons, and figures generated from the aggregate metrics.
