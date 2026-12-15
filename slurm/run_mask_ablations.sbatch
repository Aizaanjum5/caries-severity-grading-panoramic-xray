#!/bin/bash
#SBATCH --job-name=mask_ablate
#SBATCH --partition=cpu
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=/home/pr_caaa/DentalCarriesAgent/logs/mask_ablate_%j.out
#SBATCH --error=/home/pr_caaa/DentalCarriesAgent/logs/mask_ablate_%j.err

mkdir -p /home/pr_caaa/DentalCarriesAgent/logs /home/pr_caaa/DentalCarriesAgent/outputs
cd /home/pr_caaa/DentalCarriesAgent

source /project/home/pr_caaa/pr_caaa_workspace/caries_env/bin/activate
export CUDA_VISIBLE_DEVICES=""

python3 scripts/run_mask_ablations.py \
  --ckpt /project/home/pr_caaa/pr_caries_d_scratch/stage2_models/resnet50_caries_224px.pth \
  --img_dir /home/pr_caaa/DentalCarriesAgent/multi_size_crops/crops_224/images \
  --mask_dir /home/pr_caaa/DentalCarriesAgent/multi_size_crops/crops_224/masks \
  --labels_csv /home/pr_caaa/DentalCarriesAgent/multi_size_crops/dataset_annotations.csv \
  --filename_col image_filename \
  --label_col severity_label \
  --img_size 224 \
  --num_classes 4 \
  --out_json outputs/mask_ablations_224.json
