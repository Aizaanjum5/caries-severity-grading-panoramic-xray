# Dental Caries Detection: Two-Stage Pipeline

## Project Overview
A leak-free, two-stage deep learning pipeline for automated dental caries segmentation and severity classification, evaluated using 5-fold cross-validation (`fold_0`–`fold_4`) on HPC GPU nodes.

- **Dataset:** `Dataset001_DentalCaries` (DC1000 dental imagery; 2,389 total cropped samples across 5 folds, ~1,911 train / ~478 val per fold).
- **Stage 1 (Segmentation):** `nnUNet v2` (`nnUNetTrainer__nnUNetPlans__2d`), 5-fold cross-validation.
- **Stage 2 (Classification):** `ResNet-50` (`224×224` ROI crops, 10 epochs, batch size `32`, learning rate `1e-4`, seed `42`). Out-of-fold Stage 1 validation predictions are converted into ROI crops (`rgb + pred_mask`) with no data leakage and benchmarked against ground-truth masks (`rgb + gt_mask`).

---

## Stage 1: Segmentation (`nnUNet v2`, 2D)

### Configuration
- **Framework:** `nnUNet v2` (`nnUNetTrainer__nnUNetPlans__2d`)
- **Task / Dataset:** `Dataset001_DentalCaries`
- **Cross-Validation:** 5-fold split defined in `splits_final.json`
- **Evaluation Source:** Out-of-fold `validation/summary.json` per fold

### Per-Fold Results
| Fold | Foreground Dice | Foreground IoU | Status |
| :--- | :---: | :---: | :--- |
| **Fold 0** | `0.5957` | `0.4872` | Completed |
| **Fold 1** | `0.5980` | `0.4908` | Completed |
| **Fold 2** | `0.6163` | `0.5089` | Completed |
| **Fold 3** | `0.6084` | `0.4973` | Completed |
| **Fold 4** | `0.6058` | `0.4983` | Completed |
| **Mean ± Std** | **`0.6048 ± 0.0083`** | **`0.4965 ± 0.0083`** | **5/5 Complete** |

---

## Stage 2: End-to-End Classification (`ResNet-50`, 224 px)

### Methodology & Leak-Free Protocol
1. **Crop Extraction (`scripts/eval_stage1_to_stage2.py`):** Converts Stage 1 out-of-fold validation predictions into `224×224` RGB image and binary mask crops using `PIL` and `numpy` (headless HPC compatible, no `cv2` dependency).
2. **Per-Fold Training & Evaluation (`scripts/run_fold0_e2e_stage2.py`):**
   - **Backbone:** `ResNet-50` (ImageNet-pretrained weights)
   - **Hyperparameters:** `img_size=224`, `batch_size=32`, `epochs=10`, `lr=1e-4`, `seed=42`
   - **Evaluated Conditions:**
     - `rgb + pred_mask`: End-to-end evaluation using out-of-fold Stage 1 predicted masks.
     - `rgb + gt_mask`: Oracle upper bound using ground-truth masks.
3. **Parallel Execution:** Fold 0 was validated first as the reference run; Folds 1–4 were executed in parallel via Slurm GPU array (`slurm/run_e2e_stage2_folds1_4.sbatch`).

### Per-Fold Results
| Fold | Train / Val Samples | `rgb + pred_mask` Acc | `rgb + pred_mask` Macro-F1 | `rgb + gt_mask` Acc | `rgb + gt_mask` Macro-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Fold 0** | 1,911 / 478 | `0.7259` | `0.5482` | `0.8766` | `0.8568` |
| **Fold 1** | 1,911 / 478 | `0.7259` | `0.5390` | `0.9121` | `0.7834` |
| **Fold 2** | 1,911 / 478 | `0.7531` | `0.6454` | `0.8536` | `0.8051` |
| **Fold 3** | 1,911 / 478 | `0.7134` | `0.5372` | `0.8849` | `0.7903` |
| **Fold 4** | 1,912 / 477 | `0.7086` | `0.5270` | `0.8407` | `0.7120` |
| **Mean ± Std** | **1,911.2 / 477.8** | **`0.7254 ± 0.0173`** | **`0.5594 ± 0.0487`** | **`0.8736 ± 0.0279`** | **`0.7895 ± 0.0520`** |

### Reference Baseline (3-Seed Holdout Benchmark, 224 px)
Prior to the full 5-fold end-to-end run, a 3-seed (`0, 1, 2`) benchmark was run on a 20% stratified holdout (`outputs/seed_benchmark_224/benchmark_224_3seeds.json`):
- **`rgb_only` (no mask):** Mean Accuracy `0.5248`, Mean Macro-F1 `0.3948`
- **`rgb + gt_mask`:** Mean Accuracy `0.9050`, Mean Macro-F1 `0.7137`

### Key Findings
- **End-to-End Gain:** Supplying predicted Stage 1 masks (`rgb + pred_mask`) raises accuracy from `~0.5248` (`rgb_only`) to **`0.7254 ± 0.0173`** across 5 leak-free folds (**+20.1 percentage points**).
- **Stability:** Low variance across folds for both Stage 1 Dice (`±0.0083`) and Stage 2 end-to-end accuracy (`±0.0173`).
- **Error Propagation:** The gap between `rgb + pred_mask` (`0.7254` acc / `0.5594` Macro-F1) and the oracle `rgb + gt_mask` (`0.8736` acc / `0.7895` Macro-F1) quantifies the downstream cost of Stage 1 segmentation imperfections (~14.8% accuracy, ~23.0% Macro-F1).

---

## Repository Structure
- `scripts/eval_stage1_to_stage2.py` — ROI crop extraction from Stage 1 predictions (`PIL`/`numpy`).
- `scripts/run_fold0_e2e_stage2.py` — Leak-free Stage 2 training and evaluation script (parameterized by `--fold`).
- `scripts/summarize_e2e_stage2_5fold.py` — Aggregates `fold{0..4}` JSON outputs into mean ± std tables.
- `slurm/run_e2e_stage2_folds1_4.sbatch` — Slurm GPU array script for parallel execution of Folds 1–4.
- `outputs/e2e_stage1_stage2_fold{0..4}.json` — Per-fold evaluation metrics.
- `outputs/e2e_stage1_stage2_5fold_summary.json` — Aggregated 5-fold summary JSON.
- `outputs/tables/five_fold_stage1_stage2.tex` — Publication-ready LaTeX summary table.

## Reproducibility Notes
- Raw datasets (`DC1000_dataset/`), generated image crops (`multi_size_crops/`, `pred_crops_*`), and model checkpoints (`*.pth`) are stored on HPC scratch storage and excluded from version control via `.gitignore`.
