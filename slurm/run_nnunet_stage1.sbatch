#!/bin/bash
#SBATCH --job-name=nnunet_s1_2d
#SBATCH --partition=gpu
#SBATCH --account=pr_caries_d
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/nnunet_s1_%j.out
#SBATCH --error=logs/nnunet_s1_%j.err
set -euo pipefail

cd /home/pr_caaa/DentalCarriesAgent
mkdir -p logs \
    /project/home/pr_caaa/pr_caries_d_scratch/nnunet/preprocessed \
    /project/home/pr_caaa/pr_caries_d_scratch/nnunet/results \
    /project/home/pr_caaa/pr_caries_d_scratch/pip_cache \
    /project/home/pr_caaa/pr_caries_d_scratch/tmp

export PYTHONNOUSERSITE=1
export PIP_CACHE_DIR="/project/home/pr_caaa/pr_caries_d_scratch/pip_cache"
export TMPDIR="/project/home/pr_caaa/pr_caries_d_scratch/tmp"

deactivate 2>/dev/null || true
module purge
module load pytorch/2.4.1

PY_BIN="${CONDA_PYTHON_EXE:-/opt/software/packages/pytorch/2.4.1/mountpoint/miniconda3/envs/pytorch241/bin/python}"
VENV_DIR="/project/home/pr_caaa/pr_caries_d_scratch/nnunet_venv"

if [ ! -x "$VENV_DIR/bin/python" ]; then
  "$PY_BIN" -m venv --system-site-packages "$VENV_DIR"
  source "$VENV_DIR/bin/activate"
  python -m pip install --upgrade-strategy only-if-needed \
    batchgenerators batchgeneratorsv2 dynamic-network-architectures acvl-utils \
    SimpleITK scikit-learn scipy blosc2 einops imagecodecs tifffile tqdm \
    graphviz seaborn matplotlib nibabel
  python -m pip install --no-deps nnunetv2
else
  source "$VENV_DIR/bin/activate"
fi

python -m pip install --upgrade-strategy only-if-needed nibabel

export nnUNet_raw="/home/pr_caaa/DentalCarriesAgent/nnUNet_raw"
export nnUNet_preprocessed="/project/home/pr_caaa/pr_caries_d_scratch/nnunet/preprocessed"
export nnUNet_results="/project/home/pr_caaa/pr_caries_d_scratch/nnunet/results"

DATASET_ID=1
FOLD=${FOLD:-0}
NP=${SLURM_CPUS_PER_TASK:-8}

nnUNetv2_plan_and_preprocess -d "${DATASET_ID}" -c 2d --verify_dataset_integrity -np "${NP}"
nnUNetv2_train "${DATASET_ID}" 2d "${FOLD}" --npz
