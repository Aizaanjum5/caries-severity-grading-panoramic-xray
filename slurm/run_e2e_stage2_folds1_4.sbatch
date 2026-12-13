#!/bin/bash
#SBATCH --job-name=stage2_e2e_f1_4
#SBATCH --partition=gpu
#SBATCH --account=pr_caries_d
#SBATCH --array=1-4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/home/pr_caaa/DentalCarriesAgent/logs/%x_%A_%a.out
#SBATCH --error=/home/pr_caaa/DentalCarriesAgent/logs/%x_%A_%a.err

set -euo pipefail

cd /home/pr_caaa/DentalCarriesAgent

export PYTHONNOUSERSITE=1
export PIP_CACHE_DIR="/project/home/pr_caaa/pr_caries_d_scratch/pip_cache"
export TMPDIR="/project/home/pr_caaa/pr_caries_d_scratch/tmp"

deactivate 2>/dev/null || true
module purge
module load pytorch/2.4.1
source /project/home/pr_caaa/pr_caries_d_scratch/nnunet_venv/bin/activate

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}

FOLD="${SLURM_ARRAY_TASK_ID}"
SCRATCH_BASE="/project/home/pr_caaa/pr_caries_d_scratch"
SCRATCH_NNUNET="${SCRATCH_BASE}/nnunet"
PRED_VAL_DIR="${SCRATCH_NNUNET}/results/Dataset001_DentalCaries/nnUNetTrainer__nnUNetPlans__2d/fold_${FOLD}/validation"
SPLITS_JSON="${SCRATCH_NNUNET}/preprocessed/Dataset001_DentalCaries/splits_final.json"

mkdir -p "${SCRATCH_BASE}/stage2_crops" "${SCRATCH_BASE}/stage2_models" outputs

python3 scripts/run_fold0_e2e_stage2.py \
  --pred_val_dir "${PRED_VAL_DIR}" \
  --splits_json "${SPLITS_JSON}" \
  --fold "${FOLD}" \
  --data_dir multi_size_crops \
  --dc1000_images_dir DC1000_dataset/train/images \
  --pred_crops_dir "${SCRATCH_BASE}/stage2_crops/pred_crops_224_fold${FOLD}" \
  --save_ckpt "${SCRATCH_BASE}/stage2_models/resnet50_caries_rgb_mask_f${FOLD}_224px.pth" \
  --out_json "outputs/e2e_stage1_stage2_fold${FOLD}.json" \
  --img_size 224 \
  --batch_size 32 \
  --epochs 10 \
  --lr 1e-4 \
  --seed 42
