#!/bin/bash
#SBATCH --job-name=nnunet_f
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

export PYTHONNOUSERSITE=1
export PIP_CACHE_DIR="/project/home/pr_caaa/pr_caries_d_scratch/pip_cache"
export TMPDIR="/project/home/pr_caaa/pr_caries_d_scratch/tmp"

deactivate 2>/dev/null || true
module purge
module load pytorch/2.4.1
source /project/home/pr_caaa/pr_caries_d_scratch/nnunet_venv/bin/activate

export nnUNet_raw="/home/pr_caaa/DentalCarriesAgent/nnUNet_raw"
export nnUNet_preprocessed="/project/home/pr_caaa/pr_caries_d_scratch/nnunet/preprocessed"
export nnUNet_results="/project/home/pr_caaa/pr_caries_d_scratch/nnunet/results"

DATASET_ID=1
FOLD=${FOLD:?Must set FOLD=1..4}

nnUNetv2_train "${DATASET_ID}" 2d "${FOLD}" --npz
