#!/bin/bash
#SBATCH --job-name=stage2_f0_e2e
#SBATCH --partition=gpu
#SBATCH --account=pr_caries_d
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/home/pr_caaa/DentalCarriesAgent/logs/%x_%j.out
#SBATCH --error=/home/pr_caaa/DentalCarriesAgent/logs/%x_%j.err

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

SCRATCH_NNUNET="/project/home/pr_caaa/pr_caries_d_scratch/nnunet"
PRED_VAL_DIR="${SCRATCH_NNUNET}/results/Dataset001_DentalCaries/nnUNetTrainer__nnUNetPlans__2d/fold_0/validation"
SPLITS_JSON="${SCRATCH_NNUNET}/preprocessed/Dataset001_DentalCaries/splits_final.json"

python3 scripts/run_fold0_e2e_stage2.py \
  --pred_val_dir "${PRED_VAL_DIR}" \
  --splits_json "${SPLITS_JSON}" \
  --fold 0 \
  --data_dir multi_size_crops \
  --dc1000_images_dir DC1000_dataset/train/images \
  --pred_crops_dir outputs/pred_crops_224_fold0 \
  --save_ckpt models/resnet50_caries_rgb_mask_f0_224px.pth \
  --out_json outputs/e2e_stage1_stage2_fold0.json \
  --img_size 224 \
  --batch_size 32 \
  --epochs 10 \
  --lr 1e-4 \
  --seed 42
