# distilbert-sentiment-analysis
Test of DistilBERT using sentiment analysis

**Claim -** We claim that DistilBERT fine-tuned on SST-2 achieves higher sentiment classification accuracy than a TF-IDF + logistic regression baseline on the SST-2 validation set.

**Evaluation plan -** We will also test whether this advantage holds on data the models were not trained on. Both models will be trained on SST-2 and then evaluated on several other sentiment datasets. This shows whether fine-tuning on one dataset improves accuracy on data from other domains.

**Stress test -** We will also evaluate both models on a harder dataset. This dataset should include a mix of positive and negative sentiment within a single review, and include elements such as sarcasm that are designed to confuse a classifier.

**Upper bound -** Finally, we will run a sample from each dataset through current state-of-the-art industry models. Their accuracy gives an approximate upper limit on achievable performance.

The candidate datasets are at [Datasets](datasets.md)

## Run the experiment sequence

[Main notebook](experiments/main.ipynb) runs the
[TF-IDF baseline script](src/tfidf_baseline.py) first, then the six experiment
notebooks in order and displays their fresh graphs, tables, and text outputs after each
finishes. Each child runs in an isolated kernel using the main notebook's
Python interpreter, without rewriting the child notebook. The baseline script
runs in the main kernel with its own namespace and prints its results summary.
Read its prerequisites before using **Run All**: fine-tuning requires CUDA,
its dependency-install toggle should be disabled once packages are ready,
and the Azure evaluators run before the base comparison to provide its saved
results. Fresh Azure calls may incur charges.

## Final report: accuracy across models and datasets

The [model accuracy comparison](report/model_accuracy_comparison.png) combines
the saved evaluations in one figure. Use the [PDF](report/model_accuracy_comparison.pdf)
or [SVG](report/model_accuracy_comparison.svg) for report-quality vector graphics.
The [source table](report/model_accuracy_comparison.csv) contains exact counts,
unrounded percentages, sample sizes, evaluation protocols, and source paths.

Regenerate from the repository root using the project Python environment with
`matplotlib` installed:

```powershell
.\.venv\Scripts\python.exe src\compare_model_accuracy.py
```

The [generator](src/compare_model_accuracy.py) reads existing results only:
it does not train models, download data, or call Azure. Keep the saved per-dataset
JSON files from both Azure evaluators and the local fine-tuned evaluator, the base
summary/comparison CSVs, TF-IDF metrics/predictions, and Wulver statistical summary
in their original locations. Seed-sweep results are not needed. Some result JSON
files are ignored by Git and must be copied separately to regenerate the figure.
Missing required files or inconsistent results raise errors rather than silently
dropping models.

**Suggested caption:** Sentiment classification accuracy across six model
configurations on SST-2 validation, GoEmotions test, TweetEval test, and BESSTIE
validation. Only binary-eligible targets are included. SST-2, GoEmotions, and
TweetEval compare matching 872-example evaluations. In the BESSTIE panel,
published DistilBERT (1,018/1,211; 84.1%) and TF-IDF (893/1,211; 73.7%) use
Wulver validation runs; the other four models retain their 872-example scores.
Each BESSTIE bar identifies its sample size, and Wulver bars identify their source.
BESSTIE is not a same-sample comparison across all models. No separate Wulver
or seed-replication panel is included.

**Interpretation:** The Azure agent has the highest observed accuracy in each
primary dataset panel among models with saved results. The random-head
DistilBERT is an untrained control, not a sentiment-trained baseline.
Local fine-tuning uses SST-2 validation for checkpoint selection,
so that validation score is not an untouched holdout estimate.
Base/published cross-dataset scores and Wulver
scores have summary-level provenance; Azure/local JSON and non-Wulver TF-IDF predictions
support record-level checks. These are descriptive comparisons, not claims of
statistical significance or a universal ranking of the models.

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

[Base DistilBERT evaluation](experiments/test_datasets_with_base_distillbert.ipynb)
tests BESSTIE, GoEmotions, SST-2, and TweetEval using a seeded but **untrained**
two-class head on the base encoder. This is a random-head control, not a
sentiment-trained model. It saves an accuracy table and chart under
`experiments/base_distilbert_results/`.
The same notebook also compares the base random head, the published
`distilbert-base-uncased-finetuned-sst-2-english` checkpoint, and our local
fine-tuned model, Azure Language sentiment, and the Azure sentiment agent on
matching GoEmotions, SST-2, and TweetEval samples (excluding BESSTIE), saving a
comparison table and chart alongside the base results. Run the fine-tuning
notebook first to produce the local model; Azure comparisons read completed
saved results from the two Azure evaluation notebooks without making new calls.
