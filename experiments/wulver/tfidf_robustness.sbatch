#!/bin/bash -l
#SBATCH --job-name=ds677_tfidf_robustness
#SBATCH --output=experiments/wulver/logs/%x.%j.out
#SBATCH --error=experiments/wulver/logs/%x.%j.err
#SBATCH --partition=course
#SBATCH --account=REPLACE_WITH_YOUR_COURSE_ACCOUNT
#SBATCH --qos=course
#SBATCH --time=00:20:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
test -f README.md || { echo 'Submit from repository root' >&2; exit 1; }

module load Miniforge3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${DS677_CONDA_ENV:-ds677}"
export PYTHONUNBUFFERED=1

for DATASET in sst2 besstie; do
  srun python experiments/wulver/evaluate_robustness.py \
    --model tfidf --dataset "$DATASET" --device cpu
done
