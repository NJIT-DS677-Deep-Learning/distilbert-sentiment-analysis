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

# Load the verified Wulver Miniforge3 module.
module load Miniforge3/24.11.3-0
source "$(conda info --base)/etc/profile.d/conda.sh"

# The repository is cloned directly inside the assigned
# course workspace, alongside the envs/ directory.
COURSE_DIR="$(dirname "$SLURM_SUBMIT_DIR")"
CONDA_ENV_PATH="${DS677_CONDA_ENV:-${COURSE_DIR}/envs/ds677}"

if [[ ! -x "${CONDA_ENV_PATH}/bin/python" ]]; then
    echo "Conda environment not found: ${CONDA_ENV_PATH}" >&2
    exit 1
fi

conda activate "$CONDA_ENV_PATH"

echo "Python executable: $(command -v python)"
python --version

export PYTHONUNBUFFERED=1

# Run both CPU evaluations sequentially within the allocation.
for DATASET in sst2 besstie; do
  python experiments/wulver/evaluate_robustness.py \
    --model tfidf --dataset "$DATASET" --device cpu
done
