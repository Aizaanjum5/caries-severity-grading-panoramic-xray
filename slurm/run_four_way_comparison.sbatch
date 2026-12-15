#!/bin/bash
#SBATCH --job-name=four_way_4way
#SBATCH --partition=cpu
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=/home/pr_caaa/DentalCarriesAgent/logs/four_way_4way_%j.out
#SBATCH --error=/home/pr_caaa/DentalCarriesAgent/logs/four_way_4way_%j.err

mkdir -p /home/pr_caaa/DentalCarriesAgent/logs /home/pr_caaa/DentalCarriesAgent/outputs
cd /home/pr_caaa/DentalCarriesAgent

source /project/home/pr_caaa/pr_caaa_workspace/caries_env/bin/activate
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8

PRED_CROPS_DIR="/home/pr_caaa/DentalCarriesAgent/outputs/pred_crops_224_fold4"

python3 scripts/run_four_way_comparison.py \
  --data_dir /home/pr_caaa/DentalCarriesAgent/multi_size_crops \
  --pred_crops_dir "$PRED_CROPS_DIR" \
  --modes rgb_only mask_only rgb_plus_gt_mask rgb_plus_pred_mask \
  --img_size 224 \
  --batch_size 64 \
  --epochs 5 \
  --lr 1e-4 \
  --weight_power 0.5 \
  --num_threads 8 \
  --seed 42 \
  --out_json outputs/four_way_comparison_fold4.json
