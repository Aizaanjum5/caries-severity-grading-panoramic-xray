#!/bin/bash
#SBATCH --job-name=mask_abl_eval
#SBATCH --partition=cpu-short
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/home/pr_caaa/DentalCarriesAgent/logs/mask_abl_eval_%j.out
#SBATCH --error=/home/pr_caaa/DentalCarriesAgent/logs/mask_abl_eval_%j.err

cd /home/pr_caaa/DentalCarriesAgent
source /project/home/pr_caaa/pr_caaa_workspace/caries_env/bin/activate
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

python3 scripts/run_mask_ablations.py \
  --ckpt /home/pr_caaa/DentalCarriesAgent/models/four_way_weighted/resnet50_rgb_plus_gt_mask_224px.pth \
  --img_dir /home/pr_caaa/DentalCarriesAgent/multi_size_crops/crops_224/images \
  --mask_dir /home/pr_caaa/DentalCarriesAgent/multi_size_crops/crops_224/masks \
  --labels_csv /home/pr_caaa/DentalCarriesAgent/outputs/ablations_labels_224.csv \
  --filename_col filename \
  --label_col severity \
  --img_size 224 \
  --num_classes 4 \
  --out_json /home/pr_caaa/DentalCarriesAgent/outputs/mask_ablations_224_weighted.json
