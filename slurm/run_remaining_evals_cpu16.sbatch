#!/bin/bash
#SBATCH --job-name=rem_eval_cpu16
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/home/pr_caaa/DentalCarriesAgent/logs/rem_eval_cpu16_%j.out
#SBATCH --error=/home/pr_caaa/DentalCarriesAgent/logs/rem_eval_cpu16_%j.err

set -euo pipefail
cd /home/pr_caaa/DentalCarriesAgent
mkdir -p logs outputs

source /project/home/pr_caaa/pr_caaa_workspace/caries_env/bin/activate
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}

python3 -u scripts/run_remaining_thesis_evals.py \
  --data_dir /home/pr_caaa/DentalCarriesAgent/multi_size_crops \
  --pred_crops_dir /home/pr_caaa/DentalCarriesAgent/outputs/pred_crops_224_fold4 \
  --splits_json /home/pr_caaa/DentalCarriesAgent/nnUNet_preprocessed/Dataset001_DentalCaries/splits_final.json \
  --dc1000_images_dir /home/pr_caaa/DentalCarriesAgent/DC1000_dataset/train/images \
  --num_threads ${SLURM_CPUS_PER_TASK} \
  --out_json /home/pr_caaa/DentalCarriesAgent/outputs/remaining_thesis_evals.json
