# distilbert-sentiment-analysis
Test of DistilBERT using sentiment analysis

**Claim -** We claim that DistilBERT fine-tuned on SST-2 achieves higher sentiment classification accuracy than a TF-IDF + logistic regression baseline on the SST-2 validation set.

**Evaluation plan -** We will also test whether this advantage holds on data the models were not trained on. Both models will be trained on SST-2 and then evaluated on several other sentiment datasets. This shows whether fine-tuning on one dataset improves accuracy on data from other domains.

**Stress test -** We will also evaluate both models on a harder dataset. This dataset should include a mix of positive and negative sentiment within a single review, and include elements such as sarcasm that are designed to confuse a classifier.

**Upper bound -** Finally, we will run a sample from each dataset through current state-of-the-art industry models. Their accuracy gives an approximate upper limit on achievable performance.

The candidate datasets are at [Datasets](datasets.md)

## Fine-tuning DistilBERT on SST-2

[Fine-tuning notebook](experiments/finetune_distilbert.ipynb) trains
`distilbert-base-uncased` on the SST-2 `train` split and evaluates on the
`validation` split. Run it from the repository root or `experiments/` directory.
The default parameters use the full dataset; set `TRAIN_EXAMPLES` and
`EVAL_EXAMPLES` to small integers for a smoke run.

Training writes the complete reusable model, tokenizer, configuration, and
`training_summary.json` to
`experiments/models/distilbert-sst2-finetuned/`. The directory is ignored by
Git. Load it later with `AutoTokenizer.from_pretrained(...)` and
`AutoModelForSequenceClassification.from_pretrained(...)` using that local
path.
