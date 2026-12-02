---
title: Datasets
description: Sentiment analysis datasets and candidate data sources.
---

## Datasets we will use

## The following are potential datasets.  Have not been evaluated yet (Jeff) will look

-  SST-2 is a widely used dataset for sentiment classification, built from movie-review text.
     - Has a sentiment analysis label.  Labels are negative (0) or positive (1).  There are no neutral datasets.

     **Analysis**
     This is our baseline dataset.  It is designed for sentiment analysis.  Since this dataset only has positive and negative we should exclude neutral sentences from our other datasets.

An example notebook that uses the SST-2 dataset is at [SST-2 Notebook](samples/sst2_test.ipynb)

- TweetEval sentiment - realistic short-form positive/neutral/negative language. Already has irony and sarcasm in it.  [TweetEval](https://huggingface.co/datasets/cardiffnlp/tweet_eval)
     - Tweeteval also has irony in it as a separate configuration
 
     **Analysis**
       - The irony config will not help us since it is testing for irony as a true/false condition, similar in how we test for positive/negative sentement.
       - The sentiment config provides a good dataset for sentiment analysis.  Not sure if it includes sarcasm or other mixed positive/negative statements, but does
              have labels that can be used for training.

  A sample of how to use the Tweeteval sentiment config dataset can be found at [TweetEval Notebook](samples/TweetEval_test.ipynb)
  
- Sarcasm Detection dataset - The Sarcasm Detection Dataset is designed for identifying instances of sarcasm in text. [Sarcasm Detection](https://huggingface.co/datasets/SarcasmNet/sarcasm)
     **Analysis**
       The scarcasm detection dataset is not usable since it only contains labels for sarcasm and not for sentiment analysis
  
- GoEmotions - introduce examples containing more complicated and overlapping emotional information.  This site also has code where they fine tuned a pre-trained BERT model.  [GoEmotions](https://github.com/google-research/google-research/blob/master/goemotions/README.md). GoEmotions has 27 emotion labels plus neutral. The official mapping groups emotions into positive, negative, and ambiguous. Our sample notebook uses a unanimous rule: every emotion must map to positive or every emotion must map to negative; all other combinations become neutral.
     **Analysis**
       This dataset tests for 27 different labels and a sentence can have more than one label.  They provide a sentiment mapping file that maps emotions to sentiment analysis.  As a result we can use this dataset.  A sample of how to use this dataset and how to map it can be found in the [GOEmotions Notebook](samples/go_emotions.ipynb)
  
- BESSTIE - dataset includes both sentiment analysis AND sarcasm labels.  Only potential issue is that it's based on UK, Indian and Australian dialects of English.  There is also no neutral sentiment.  It's either positive or negative. [BESSTIE](https://huggingface.co/datasets/unswnlporg/BESSTIE).

     **Analysis**
       This dataset is unique in that unlike the other datasets it provides labels for both sentiment analysis and sarcasm allowing us to easily test sentiment analysis scenarios with sarcasm.

  A notebook showing how to use BESSTIE can be found at [BESTIE Notebook](samples/BESSTIE_test.ipynb)

## Azure sentiment evaluation

[Azure sentiment evaluation](experiments/azure_sentiment_eval.ipynb) currently
evaluates all **872 SST-2 validation samples**, with `SAMPLE_SIZE = 872` and
`RANDOM_SEED = 42`. BESSTIE, GoEmotions, and TweetEval entries are commented out
in `SOURCES`; their loaders remain available if re-enabled. The seed controls
the ordering of the complete validation split.

Run with the repository's `.venv` kernel and `datasets`, `pandas`, and `requests`.
Fresh runs require `NJIT_AZURE_LANGUAGE_KEY` and send sampled text to Azure,
which may incur charges. `NJIT_AZURE_LANGUAGE_ENDPOINT` can override the sample
endpoint. No credentials are written to disk.

Per-dataset JSON files under `experiments/azure_sentiment_results/` retain original
samples, full Azure responses, model versions, and scored records. Unchanged
successful runs reuse them without network access; changing the count or seed
regenerates them. The notebook displays accuracy for the configured datasets, counting
Azure neutral/mixed predictions as incorrect. The seed reproduces samples,
not future cloud model predictions.

## Azure sentiment agent evaluation

[Azure sentiment agent evaluation](experiments/azure_sentiment_agent_eval.ipynb)
uses the same pinned datasets, sampling, accuracy policy,
and incorrect-example display through the existing `njit-sentiment-agent` from
[the agent sample](samples/azure_sentiment_analysis_agent_test.ipynb).
Run with the `.venv` kernel and the evaluation dependencies above plus
`azure-ai-projects>=2.1.0` and `azure-identity`. Fresh runs authenticate using
`DefaultAzureCredential`; no Language API key is needed.
`NJIT_AZURE_PROJECT_ENDPOINT` and `NJIT_AZURE_AGENT_NAME` override the sample defaults.

Statements are batched in groups of up to 20, with a separate conversation and
agent call per batch. Returned string IDs match each prediction to its input,
regardless of response order or paraphrased text. The current 10-sample quick
test uses one call; set `SAMPLE_SIZE = 872` to evaluate the full split in 44 calls
(43 batches of 20 and a final batch of 12). Calls may incur charges; conversations remain in the
service as in the sample. Full responses, original samples, scored records,
conversation IDs, and fresh-run elapsed seconds are saved separately under
`experiments/azure_sentiment_agent_results/`. Successful unchanged runs reuse
that cache without data downloads or Azure calls. Batch size is part of cache
identity, so prior single-statement caches are regenerated. Invalid or incomplete output
stops evaluation and is not reused. The agent reports scalar confidence, not
Language API per-class scores. Delete the cache to refresh after changing the
agent's server-side configuration.

HTTP 429 rate limits on conversation or response requests print a notice, wait
20 seconds, and retry the failed request until it succeeds or execution is
interrupted. Completed batches are not replayed. SDK automatic retries are
disabled so this delay applies to every 429; other errors stop evaluation.
Fresh-run elapsed time includes retry waits.
