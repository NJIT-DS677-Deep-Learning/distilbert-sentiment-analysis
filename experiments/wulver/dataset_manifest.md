# Wulver Perturbation Study — Dataset Manifest

## Experiment Overview

The approved robustness study evaluates three fixed sentiment classification models on the SST-2 and BESSTIE validation datasets.

The controlled change is the evaluation dataset. Model parameters, preprocessing, and prediction configurations remain unchanged within each model comparison.

Both datasets were prepared using `experiments/wulver/prepare_assets.py` on December 5, 2026, with Python 3.11.18 and Hugging Face Datasets 2.21.0.

## 1. SST-2 Validation Dataset

| Property | Value |
|---|---|
| Hugging Face dataset | `stanfordnlp/sst2` |
| Revision | `8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb` |
| Split | `validation` |
| Total examples | 872 |
| Negative examples (0) | 428 |
| Positive examples (1) | 444 |
| Local file | `experiments/wulver/assets/sst2_validation.jsonl` |

**SHA-256:**

`3dd3b2ce78f9777bde3953869daf6847e7e9bcc5ace45b4d7f90c61031b2626f`

## 2. BESSTIE Validation Dataset

| Property | Value |
|---|---|
| Hugging Face dataset | `unswnlporg/BESSTIE` |
| Revision | `4f1c0b2a6e2a3bd02631e6ea0b6e0c9eaa09a0e7` |
| Split | `validation` |
| Total examples | 1,211 |
| Negative examples (0) | 610 |
| Positive examples (1) | 601 |
| Local file | `experiments/wulver/assets/besstie_validation.jsonl` |

**SHA-256:**

`532454cdbfd77e4abb29bee1c3c516df0c36e49c0b7340d67100689bac995c5b`

### English Variety Distribution

| Variety | Examples |
|---|---:|
| Australian English (`en_AU`) | 371 |
| Indian English (`en_IN`) | 454 |
| British English (`en_UK`) | 386 |
| **Total** | **1,211** |

### Sarcasm Distribution

| Annotation | Examples |
|---|---:|
| Non-sarcastic (0) | 1,036 |
| Sarcastic (1) | 175 |

### Data Source Distribution

| Source | Examples |
|---|---:|
| Google | 603 |
| Reddit | 608 |

## 3. Dataset Integrity Verification

The following checks completed successfully:

- Expected validation sample counts.
- Unique sample identifiers.
- Valid binary sentiment labels.
- Valid BESSTIE sarcasm annotations.
- Nonempty text fields.
- SHA-256 checksums matching the generated asset manifest.

Both dataset files are excluded from Git through `.gitignore`.

## 4. Reproducibility

The original datasets are pinned to the revisions listed above.

To regenerate the local files in a compatible preparation environment:

```bash
python experiments/wulver/prepare_assets.py --datasets-only
```

To verify the generated file checksums:

```bash
sha256sum experiments/wulver/assets/*_validation.jsonl
```

The generated files and `manifest.json` are retained locally and will be transferred to the assigned Wulver course workspace before batch evaluation.

This dataset manifest is tracked in Git, while the original text datasets remain excluded through .gitignore.

## 5. Experimental Controls

- No validation examples will be used for training or fine-tuning.
- All three models will evaluate the same SST-2 and BESSTIE validation records.
- Each model remains fixed across both datasets.
- Accuracy, macro F1, confusion matrices, and subgroup results will be collected.
- Changes in accuracy will be reported in percentage points.
- Sarcasm, English variety, and source analyses will be treated as descriptive subgroup comparisons rather than isolated causal effects.
