#!/bin/bash
#SBATCH --job-name=caries_224_3seeds
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/home/pr_caaa/DentalCarriesAgent/logs/bench_224_%j.out
#SBATCH --error=/home/pr_caaa/DentalCarriesAgent/logs/bench_224_%j.err

set -euo pipefail

cd /home/pr_caaa/DentalCarriesAgent

module purge
module load pytorch/2.4.1

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}

python scripts/benchmark_224_3seeds.py \
  --csv_path multi_size_crops/dataset_annotations.csv \
  --data_dir multi_size_crops \
  --output_dir outputs/seed_benchmark_224 \
  --img_size 224 \
  --epochs 20 \
  --batch_size 32 \
  --lr 1e-4 \
  --seeds 0 1 2
