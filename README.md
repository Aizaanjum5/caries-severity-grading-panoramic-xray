# Caries Severity Grading on Panoramic Dental X-Rays (DC1000)

This repository contains the code, experimental logs, and evaluation pipelines for automated dental caries depth classification (`shallow`, `middle`, `deep`) on panoramic radiographs.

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
  * Extracted 160 × 160 px crops centered around each lesion.
  * **Leakage Prevention:** Train, validation, and test splits were constructed strictly at the patient/image level so crops from the same X-ray never cross splits.

| Split | Shallow | Middle | Deep | Total Lesions |
| :--- | :---: | :---: | :---: | :---: |
| **Train** | 1,597 | 911 | 679 | **3,187** |
| **Validation** | 305 | 187 | 128 | **620** |
| **Test** | 281 | 165 | 176 | **622** |

## Stage 2 Experiments & Results

All classification models are evaluated on the held-out test set of 622 lesions using **Macro-F1** averaged across 3 random seeds (`0, 1, 2`).

| Model / Experiment | Input Modality | Test Macro-F1 (Mean ± Std) | Notes |
| :--- | :--- | :---: | :--- |
| **Size-Only Baseline** | Lesion area | `0.673` | Captures strong correlation between lesion size and depth |
| **Size-Only (Gradient Boosting)** | Area, width, height | `0.689 ± 0.005` | Re-evaluated tabular size baseline |
| **Shape Ablation (`NEXT-A`)** | Size + geometric shape features | `0.691 ± 0.012` | Perimeter, solidity, eccentricity, extent, axis lengths (no image) |
| **Outline-Only CNN (`NEXT-B`)** | Binary lesion mask only | `0.694 ± 0.015` | ResNet50 trained purely on mask pixels (no X-ray image) |
| **Image Baseline (ResNet50)** | 160 px X-ray crop | `0.717 ± 0.014` | Standard 3-channel RGB-replicated grayscale baseline |
| **Regularized ResNet50** | 160 px X-ray crop | `0.719 ± 0.009` | Label smoothing (0.1) + Dropout (0.3); no significant gain |
| **Upper Bound (Image + Mask)** | 160 px crop + doctor mask (4-ch) | `0.793 ± 0.003` | +0.076 gain over image baseline; strongest improvement on Middle class |

## Key Takeaways

1. **Spatial Context Drives the Gain:** Neither extracted geometric shape descriptors (`0.691`) nor raw binary mask pixels (`0.694`) outperform the image-only baseline (`0.717`). Combining the X-ray tissue with the spatial boundary (`0.793`) confirms that the model uses the mask to attend to relevant anatomical boundaries rather than relying purely on a size/shape shortcut.
2. **Task Ambiguity vs. Overfitting:** Adding dropout and label smoothing (`0.719`) yielded negligible change over the baseline (`0.717`), indicating that performance is bounded by class boundary ambiguity (particularly in the `Middle` class) rather than severe overfitting.

## Next Steps

1. **Stage 1 Segmentation (`nnU-Net`):** Train `nnU-Net` on the large DC1000 training split via the Komondor HPC cluster to generate automated lesion outlines.
2. **End-to-End Pipeline Evaluation:** Compare Stage 2 classification performance across three conditions: *no outline* vs. *nnU-Net predicted outline* vs. *doctor-drawn outline*.
3. **External Validation:** Evaluate generalization on external panoramic dental datasets (**DENTEX** and **MD-OPG**).
