#!/bin/bash
#SBATCH --job-name=mask_abl_w
#SBATCH --partition=cpu
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=/home/pr_caaa/DentalCarriesAgent/logs/mask_abl_w_%j.out
#SBATCH --error=/home/pr_caaa/DentalCarriesAgent/logs/mask_abl_w_%j.err

mkdir -p /home/pr_caaa/DentalCarriesAgent/logs /home/pr_caaa/DentalCarriesAgent/outputs /home/pr_caaa/DentalCarriesAgent/models/four_way_weighted
cd /home/pr_caaa/DentalCarriesAgent

source /project/home/pr_caaa/pr_caaa_workspace/caries_env/bin/activate
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8

python3 scripts/run_four_way_comparison.py \
  --data_dir /home/pr_caaa/DentalCarriesAgent/multi_size_crops \
  --modes rgb_plus_gt_mask \
  --img_size 224 \
  --batch_size 64 \
  --epochs 6 \
  --lr 1e-4 \
  --weight_power 0.5 \
  --num_threads 8 \
  --seed 42 \
  --save_dir /home/pr_caaa/DentalCarriesAgent/models/four_way_weighted \
  --out_json outputs/rgb_plus_gt_mask_weighted_ckpt.json

python3 - <<'EOF'
from pathlib import Path
import pandas as pd

df = pd.read_csv("/home/pr_caaa/DentalCarriesAgent/multi_size_crops/dataset_annotations.csv")
out_df = pd.DataFrame({
    "filename": df["image_filename"].apply(lambda s: Path(str(s)).name),
    "severity": df["severity_label"].astype(int),
})
out_df.to_csv("/home/pr_caaa/DentalCarriesAgent/outputs/ablations_labels_224.csv", index=False)
print("Wrote ablations_labels_224.csv rows:", len(out_df))
