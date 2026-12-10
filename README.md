# Caries Severity Grading on Panoramic Dental X-Rays (DC1000)

This repository contains the code, experimental logs, and evaluation pipelines for automated dental caries depth classification (`shallow`, `middle`, `deep`) on panoramic radiographs. Thesis project under the supervision of **Dr. Balázs Harangi**.

## Overview & Research Question

Dental caries severity grading requires both localizing lesions on large panoramic X-rays and classifying their depth into clinical stages (`Shallow`, `Middle`, `Deep`). This project investigates a two-stage pipeline:
1. **Stage 1 (Segmentation):** Localizing caries lesions across full panoramic X-rays (`nnU-Net`).
2. **Stage 2 (Severity Classification):** Classifying individual lesion crops into depth categories (`ResNet50`).

**Core Thesis Question:** Does explicit lesion segmentation (Stage 1) improve downstream caries severity classification (Stage 2), and how much performance is retained when transitioning from doctor-drawn outlines to automated `nnU-Net` predictions?

## Dataset & Preprocessing (DC1000)

* **Primary Dataset:** DC1000 panoramic dental radiographs (~1435 × 2943 px).
* **Annotations:** Depth labels exist for ~500 panoramas (497 train, 100 test). The remaining training images contain binary caries/no-caries annotations and are reserved for Stage 1 segmentation training.
* **Data Cleaning:**
  * Removed 61 micro-annotations (< 20 px area) to eliminate label noise.
  * Removed 7 images with mismatched image-to-mask dimensions (30 lesions).
  * Extracted multi-scale lesion crops (`160px`, `224px`, `256px`) centered around each lesion.
  * **Leakage Prevention:** Train, validation, and test splits were constructed strictly at the patient/image level so crops from the same X-ray never cross splits.

| Split | Shallow | Middle | Deep | Total Lesions |
| :--- | :---: | :---: | :---: | :---: |
| **Train** | 1,597 | 911 | 679 | **3,187** |
| **Validation** | 305 | 187 | 128 | **620** |
| **Test** | 281 | 165 | 176 | **622** |

## Stage 2 Experiments & Results

### 1. Initial Seed Evaluation (Test Set Macro-F1 at `160px`)
All initial classification models were evaluated on the held-out test set of 622 lesions using **Macro-F1** averaged across 3 random seeds (`0, 1, 2`).

| Model / Experiment | Input Modality | Test Macro-F1 (Mean ± Std) | Notes |
| :--- | :--- | :---: | :--- |
| **Size-Only Baseline** | Lesion area | `0.673` | Captures strong correlation between lesion size and depth |
| **Size-Only (Gradient Boosting)** | Area, width, height | `0.689 ± 0.005` | Re-evaluated tabular size baseline |
| **Shape Ablation (`NEXT-A`)** | Size + geometric shape features | `0.691 ± 0.012` | Perimeter, solidity, eccentricity, extent, axis lengths (no image) |
| **Outline-Only CNN (`NEXT-B`)** | Binary lesion mask only | `0.694 ± 0.015` | ResNet50 trained purely on mask pixels (no X-ray image) |
| **Image Baseline (ResNet50)** | 160 px X-ray crop | `0.717 ± 0.014` | Standard 3-channel RGB-replicated grayscale baseline |
| **Regularized ResNet50** | 160 px X-ray crop | `0.719 ± 0.009` | Label smoothing (0.1) + Dropout (0.3); no significant gain |
| **Upper Bound (Image + Mask)** | 160 px crop + doctor mask (4-ch) | `0.793 ± 0.003` | +0.076 gain over image baseline; strongest improvement on Middle class |

### 2. Multi-Scale 4-Channel Ablation Study (Komondor HPC)
To evaluate the impact of input resolution on 4-channel ResNet50 performance across 2,389 processed samples:

| Resolution | Overall Accuracy | Macro F1-Score | Class 1 F1 (Mild) | Class 2 F1 (Mod) | Class 3 F1 (Severe) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **160px** | 81.59% | 0.6142 | 0.8190 | 0.7391 | 0.8987 |
| **224px** *(Best)* | **89.75%** | **0.6760** | **0.9264** | **0.8589** | **0.9186** |
| **256px** | 89.12% | 0.6697 | 0.8959 | 0.8469 | 0.9362 |

### 3. 3-Seed Modality Comparison at Optimal `224px` Resolution (Komondor HPC)
Controlled comparison across 3 random seeds (`0, 1, 2`) on the 20% stratified evaluation split (478 samples, 4 severity classes) at `224 × 224 px` using ResNet50 (`AdamW`, `lr=1e-4`, Cosine Annealing, 20 epochs):

| Model Configuration | Input Modality | Accuracy (Mean ± Std) | Macro-F1 (Mean ± Std) |
| :--- | :--- | :---: | :---: |
| **Image-Only Baseline (`rgb_only`)** | 224 px X-ray crop (3-ch) | `52.48% ± 1.03%` | `0.3948 ± 0.0061` |
| **Image + Mask (`rgb_mask`)** | 224 px crop + segmentation mask (4-ch) | **`90.50% ± 0.52%`** | **`0.7137 ± 0.0444`** |

## Key Takeaways

1. **Spatial Context Drives the Gain:** Neither extracted geometric shape descriptors (`0.691`) nor raw binary mask pixels (`0.694`) outperform the image-only baseline (`0.717`) at `160px`. Combining the X-ray tissue with the spatial boundary (`0.793`) confirms that the model uses the mask to attend to relevant anatomical boundaries rather than relying purely on a size/shape shortcut.
2. **Task Ambiguity vs. Overfitting:** Adding dropout and label smoothing (`0.719`) yielded negligible change over the baseline (`0.717`), indicating that performance is bounded by class boundary ambiguity (particularly in the `Middle` class) rather than severe overfitting.
3. **Multi-Scale Resolution & 3-Seed Validation (`224px`):** Increasing crop resolution to `224px` provides the optimal balance of surrounding anatomical context. Across 3 random seeds at `224px`, adding the segmentation mask boosts accuracy by **+38.02 percentage points** (`52.48%` to `90.50%`) and Macro-F1 by **+0.3189** (`0.3948` to `0.7137`), motivating automated Stage 1 mask prediction via `nnU-Net`.

## Repository Structure & Scripts

* **`stage2-mask-ablations-and-crops.py`** — Extracts multi-scale image and mask crops (`160px`, `224px`, `256px`) from raw panoramic radiographs.
* **`scripts/generate_labels.py`** — Scans binary segmentation masks to compute lesion pixel areas and assigns true multi-class severity labels (`multi_size_crops/dataset_annotations.csv`).
* **`scripts/train_multiscale.py`** — Trains modified 4-channel ResNet50 models at a specified crop resolution (`--img_size`).
* **`scripts/evaluate_multiscale.py`** — Evaluates trained checkpoints, generating overall accuracy, macro F1, class-wise metrics, and confusion matrices.
* **`scripts/benchmark_224_3seeds.py`** — Runs 3-seed (`0, 1, 2`) controlled comparisons between 3-channel RGB-only and 4-channel Image + Mask ResNet50 models at `224px`.
* **`slurm/run_224_3seeds.sbatch`** — Slurm GPU batch script for executing the 3-seed `224px` benchmark on Komondor HPC.
* **`RESULTS.md`** — Standalone benchmark table of multi-scale ablation metrics.

## Quickstart

    # 1. Generate multi-class severity annotations from segmentation masks
    python scripts/generate_labels.py

    # 2. Train 4-channel ResNet50 at optimal 224px resolution
    python scripts/train_multiscale.py --data_dir multi_size_crops --img_size 224

    # 3. Evaluate all trained resolutions (160px, 224px, 256px)
    python scripts/evaluate_multiscale.py

    # 4. Run 3-seed 224px RGB-only vs. 4-channel benchmark via Slurm
    sbatch slurm/run_224_3seeds.sbatch

## Next Steps

1. **Stage 1 Segmentation (`nnU-Net`):** Train `nnU-Net` on the large DC1000 training split via the Komondor HPC cluster to generate automated lesion outlines.
2. **End-to-End Pipeline Evaluation:** Compare Stage 2 classification performance across three conditions: *no outline* vs. *nnU-Net predicted outline* vs. *doctor-drawn outline*.
3. **External Validation:** Evaluate generalization on external panoramic dental datasets (**DENTEX** and **MD-OPG**).
