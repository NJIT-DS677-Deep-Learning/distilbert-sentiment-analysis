#!/bin/bash -l
#SBATCH --job-name=ds677_robustness
#SBATCH --output=experiments/wulver/logs/%x.%A_%a.out
#SBATCH --error=experiments/wulver/logs/%x.%A_%a.err
#SBATCH --partition=course_gpu
#SBATCH --account=REPLACE_WITH_YOUR_COURSE_ACCOUNT
#SBATCH --qos=course
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --gres=gpu:a100_10g:1
#SBATCH --array=0-3%1

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
test -f README.md || { echo "Submit this batch script from the repository root" >&2; exit 1; }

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

export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

# Four matched evaluations; array concurrency capped at one GPU job at a time.
MODELS=(published published independent independent)
DATASETS=(sst2 besstie sst2 besstie)
INDEX="${SLURM_ARRAY_TASK_ID:?Array task ID missing}"
MODEL="${MODELS[$INDEX]}"
DATASET="${DATASETS[$INDEX]}"

echo "Job ID: ${SLURM_JOB_ID}; array task: ${INDEX}; model: ${MODEL}; dataset: ${DATASET}"
date -Is
nvidia-smi
python - <<'PY'
import torch, transformers, sklearn
print('torch=',torch.__version__,'CUDA runtime=',torch.version.cuda,'CUDA ready=',torch.cuda.is_available())
print('transformers=',transformers.__version__,'sklearn=',sklearn.__version__)
assert torch.cuda.is_available(), 'GPU not visible: check modules and the PyTorch CUDA build'
PY

# Run a single Python process within this SLURM GPU allocation.
python experiments/wulver/evaluate_robustness.py \
  --model "$MODEL" --dataset "$DATASET" \
  --device cuda --batch-size 32 --max-length 128

date -Is
