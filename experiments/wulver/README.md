# DS677 approved Wulver robustness probe: SST-2 → BESSTIE

**Study design:** For each trained model, hold its weights, tokenizer/feature
extraction, and prediction settings fixed. Change only the held-out evaluation
dataset: SST-2 validation (872) versus BESSTIE validation (1,211 across
Australian, Indian and British English). Neither validation split is used for
training or tuning. Measure accuracy, macro F1, confusion matrices, per-class
scores, 95% Wilson accuracy intervals, and BESSTIE subgroups by sarcasm,
variety and source. Natural distribution shift changes several properties at
once; sarcasm subgroups are descriptive and not a randomized intervention.

## Files

- `prepare_assets.py`: run **before** any SLURM job on a machine allowed to
  download public Hugging Face assets. Prepares pinned validation JSONL files,
  an offline published DistilBERT checkpoint, and an asset manifest.
- `evaluate_robustness.py`: reusable, network-free, single-model evaluation.
- `distilbert_robustness.sbatch`: one-GPU, four-task sequential SLURM array:
  `published/sst2`, `published/besstie`, `independent/sst2`, `independent/besstie`.
- `tfidf_robustness.sbatch`: optional CPU batch job evaluating the fitted and
  **unchanged** TF-IDF model on both datasets.
- `summarize_robustness.py`: no-GPU Markdown report and figures from real saved
  JSON metrics only; never fabricates missing results.

## Before starting — safety and requirements

1. Your course account and course workspace are personal to you. Find them using
   `quota_info` and your Wulver welcome email. Work in your assigned
   `/course/...` directory; do not treat the placeholder account in these
   scripts as real. Replace `REPLACE_WITH_YOUR_COURSE_ACCOUNT` **in both
   `.sbatch` files** before submission. Verify assigned partitions/QoS against
   the course's Canvas Wulver instructions if they differ from NJIT's public docs.
2. The repository `.gitignore` excludes model checkpoints,
   downloaded Wulver assets, and generated job logs.
   Verify these exclusions before copying large files.
   Review `git status` before staging to avoid committing
   model weights, sensitive tokens, or unintended outputs.
3. Wulver needs a CUDA-compatible PyTorch environment. Use your existing `ds677`
   course environment or adapt the `module load Miniforge3`/`conda activate`
   lines. Verify torch and transformers work **inside a GPU allocation**;
   `torch.cuda.is_available()` on a login node is not a valid GPU check.
4. The local fine-tuning notebook outputs a complete checkpoint at
   `experiments/models/distilbert-sst2-finetuned/` (including config, tokenizer,
   and model weights). **This checkpoint is not in Git.** Get the saved folder
   from the group member who trained it, then copy it into that same relative
   path in your Wulver repository. Do not copy only the notebook.
5. To include the TF-IDF baseline, transfer your group's trusted
   `experiments/results/tfidf_lr_sst2_pipeline.joblib` as well. If missing,
   use your existing `src/tfidf_baseline.py` on an appropriately configured
   machine to regenerate it on SST-2 training data and transfer the output.
   Do not load `.joblib` files from unknown authors (pickle security).

## Verified Wulver Course Configuration

The DS677 Fall 2026 course uses the following Wulver configuration:

| Setting | Value |
|---|---|
| CPU partition | `course` |
| GPU partition | `course_gpu` |
| QoS | `course` |
| Miniforge3 module | `Miniforge3/24.11.3-0` |
| Course workspace | `/course/2026/fall/ds/677/<instructor_ucid>/<student_ucid>` |

Each student must use their assigned course account and workspace.

### Verify Your Configuration

After connecting to Wulver:

```bash
pwd
quota_info
sacctmgr show assoc user="$USER" format=Account%50,Partition%20,QOS%20
sinfo -o "%P %a %l %D"
module avail Miniforge3
```

Use the course account reported by `quota_info` or `sacctmgr` when submitting SLURM jobs. Replace the account placeholder in the batch scripts or supply the account using the `sbatch --account` option.

All project files, model checkpoints, datasets, and experiment outputs should be stored in the assigned course workspace.

An existing DS677 Conda environment may already be available from earlier course exercises. Verify it before installing additional dependencies.

Do not run GPU inference, model training, or resource-intensive installations directly on Wulver login nodes. Use an allocated compute node or SLURM batch job.

## Recommended workflow

### A. Prepare input assets (on a connected machine)

In the repository root (the same level as `README.md`):

```bash
# Activate a Python environment with datasets, transformers and PyTorch.
python experiments/wulver/prepare_assets.py
```

This pins `stanfordnlp/sst2` to the revision used by your repo's TF-IDF
baseline, and pins BESSTIE to the revision used by
`samples/BESSTIE_test.ipynb`. It writes:

```text
experiments/wulver/assets/sst2_validation.jsonl
experiments/wulver/assets/besstie_validation.jsonl
experiments/wulver/assets/manifest.json
experiments/models/distilbert-sst2-published/   # full model + tokenizer
```

The 872 and 1,211 expected sample counts are checked. The checkpoint load
and label ordering (`0 = negative`, `1 = positive`) are validated at inference.
If the Hugging Face downloads are blocked on Wulver, run preparation locally
and copy the resulting two directories to Wulver with `rsync` or `scp -r`.

### B. Place files in your Wulver course directory

From a local terminal (replace placeholders):

```bash
# SSH requires NJIT VPN when off campus; use the assigned course workspace.
ssh YOUR_UCID@wulver.njit.edu
# On Wulver: cd YOUR_ASSIGNED_COURSE_DIRECTORY/distilbert-sentiment-analysis
# Verify you see README.md, experiments/, src/.

# FROM YOUR LOCAL COMPUTER, after the remote repo exists:
rsync -avzP experiments/wulver/assets/ \
  YOUR_UCID@wulver.njit.edu:YOUR_ASSIGNED_COURSE_DIRECTORY/distilbert-sentiment-analysis/experiments/wulver/assets/
rsync -avzP experiments/models/distilbert-sst2-published/ \
  YOUR_UCID@wulver.njit.edu:YOUR_ASSIGNED_COURSE_DIRECTORY/distilbert-sentiment-analysis/experiments/models/distilbert-sst2-published/
rsync -avzP --exclude 'training_checkpoints/' experiments/models/distilbert-sst2-finetuned/ \
  YOUR_UCID@wulver.njit.edu:YOUR_ASSIGNED_COURSE_DIRECTORY/distilbert-sentiment-analysis/experiments/models/distilbert-sst2-finetuned/
```

If your teammate has the independent checkpoint, their machine (not necessarily
 yours) may need to perform that last `rsync`. Copy the TF-IDF `.joblib` as well
if you want the CPU job.

### C. Verify environment on Wulver (login node: lightweight imports only)

```bash
# Run from the repository root inside your course workspace.
module load Miniforge3/24.11.3-0
source "$(conda info --base)/etc/profile.d/conda.sh"

# Use the existing path-based DS677 environment.
conda activate "$(dirname "$PWD")/envs/ds677"

# Verify Python and essential imports.
which python
python --version

python -c 'import torch, transformers, datasets, sklearn, joblib; print(torch.__version__, transformers.__version__)'

python -m pip check
```

### Existing DS677 Environment

The Fall 2026 Wulver environment was previously configured using Python 3.11 and CUDA-enabled PyTorch. GPU availability and GPU matrix multiplication were successfully verified in an earlier SLURM allocation.

The robustness evaluation scripts reuse this environment rather than creating a new one.

The existing environment contains Hugging Face Datasets 1.1.1, which is below the version specified in `requirements.txt`. This does not affect the batch inference scripts because evaluation datasets are prepared beforehand and loaded from local JSONL files. The asset-preparation environment must be checked separately before running `prepare_assets.py`.

GPU availability will be verified again during the first DistilBERT SLURM evaluation.

The SLURM scripts expect the repository to be located directly beneath the assigned course directory, alongside `envs/ds677`. Set `DS677_CONDA_ENV` to an absolute environment path if using a different layout.

If a package is missing, use the existing course environment and install only
missing dependencies from `experiments/wulver/requirements.txt`. Do **not**
overwrite a functioning CUDA PyTorch installation. For GPU verification, submit
the GPU batch job and inspect its logs (the script prints `nvidia-smi` and
asserts that CUDA is available).

### D. Submit batch jobs from the repository root

```bash
mkdir -p experiments/wulver/logs experiments/results/wulver
# Make sure the #SBATCH --account line contains YOUR account, not the placeholder.
sbatch experiments/wulver/distilbert_robustness.sbatch
# Optional, after confirming the TF-IDF joblib checkpoint is present:
sbatch experiments/wulver/tfidf_robustness.sbatch

squeue -u "$USER"
# After job completion:
sacct -u "$USER" --format=JobID,JobName,State,Elapsed,ExitCode -S now-1days
ls -l experiments/results/wulver
```

Review the `experiments/wulver/logs/*.out` and `*.err` files, including the job
IDs, GPU detection, and printed accuracy. If a job fails, fix the environment
or missing assets and resubmit only the failed array element using e.g.
`sbatch --array=2 experiments/wulver/distilbert_robustness.sbatch`.

**Note:** Four inference runs do not require multiple random training seeds.
The models are fixed, and inference does not involve stochastic retraining.
We report observed error rates and Wilson 95% intervals for finite validation
samples, not invented run-to-run variation. If the professor explicitly wants
multiple independently trained checkpoints, that is a separate experiment.

### E. Build figures and copy results back locally

```bash
python experiments/wulver/summarize_robustness.py
# On YOUR LOCAL COMPUTER, copy back the remote result directory:
rsync -avzP YOUR_UCID@wulver.njit.edu:YOUR_ASSIGNED_COURSE_DIRECTORY/distilbert-sentiment-analysis/experiments/results/wulver/ \
  experiments/results/wulver/
```

`wulver_robustness_summary.md` reports only completed runs; charts depict
measured accuracies and subgroup accuracy. Include at least the shift chart,
BESSTIE sarcasm breakdown, and an honest discussion of English variety/source
confounding in your report. Keep a record of the course account-independent
SLURM scripts, job ID, `sacct` information, and actual logs as evidence.

**Do not automatically stage every CSV:** the exported predictions include
BESSTIE's original user-generated text. Verify license, attribution, privacy,
and repository visibility before distributing the text publicly. Committing
aggregate JSON files and figures can be sufficient; preserve detailed CSVs
locally for error analysis.

## Interpreting comparisons

- The fixed published checkpoint should reproduce approximately **91.06%**
  SST-2 validation accuracy from your previous run; the independently
  fine-tuned checkpoint previously reached **89.79%**. Re-evaluate to confirm
  after transferring the full correct checkpoint. Any discrepancy is a finding
  to investigate rather than a number to silently overwrite.
- BESSTIE source, variety, length, topics and label proportions all differ from
  SST-2. Report this as an out-of-domain distribution-shift probe, not a proof
  that sarcasm alone caused the change.
- For BESSTIE subgroups (especially sarcasm), report group `n`, accuracy,
  macro F1, and Wilson confidence intervals. Smaller groups can be noisy.
- The TF-IDF baseline is fit **once on SST-2 training data**, then evaluated
  unchanged on both validation splits. No retraining is done for BESSTIE.

Sources: [NJIT course job submission](https://hpc.njit.edu/Courses/course-job-submission/),
[NJIT course partitions and workspace](https://hpc.njit.edu/Courses/course-resource-config/),
[BESSTIE dataset card](https://huggingface.co/datasets/unswnlporg/BESSTIE).
