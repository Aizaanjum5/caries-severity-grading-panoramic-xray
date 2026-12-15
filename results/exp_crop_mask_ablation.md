# Experiment: Cropping Scale, Mask-Guided Localization & End-to-End Evaluation

- **SLURM Job ID:** `15919162`
- **Split Mode:** `pred_crops_fold_split:pred_crops_224_fold4` (`1,912` train / `477` val samples; `0` train-val stem overlap)
- **Raw Metrics:** `outputs/remaining_thesis_evals.json`
- **Date:** December 15, 2026

---

## 1. Overall Summary

| Category | Experiment Variant | Accuracy | Macro F1 |
| :--- | :--- | :---: | :---: |
| Cropping Scale | `crop_160px` | 0.8071 | 0.6607 |
| Cropping Scale | `crop_224px` | 0.8784 | **0.8234** |
| Cropping Scale | `crop_256px` | 0.8847 | 0.7643 |
| Cropping Scale | `crop_adaptive_224px` | 0.8365 | 0.8129 |
| Four-Way Localization & Mask | `rgb_gt_loc` | 0.3627 | 0.2627 |
| Four-Way Localization & Mask | `rgb_plus_gt_mask` | **0.8994** | 0.7563 |
| Four-Way Localization & Mask | `rgb_pred_loc` | 0.3417 | 0.2149 |
| Four-Way Localization & Mask | `rgb_plus_pred_mask` | 0.6373 | 0.5069 |

---

## 2. Per-Class Metrics (Classes `0`–`3`)

### Cropping Scale & Adaptive Comparison
| Variant | Class | Precision | Recall | F1 | Support |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `crop_160px` | 0 | 0.1667 | 0.2500 | 0.2000 | 4 |
| `crop_160px` | 1 | 0.8523 | 0.7888 | 0.8194 | 161 |
| `crop_160px` | 2 | 0.7118 | 0.7961 | 0.7516 | 152 |
| `crop_160px` | 3 | 0.8947 | 0.8500 | 0.8718 | 160 |
| `crop_224px` | 0 | 1.0000 | 0.5000 | 0.6667 | 4 |
| `crop_224px` | 1 | 0.9299 | 0.9068 | 0.9182 | 161 |
| `crop_224px` | 2 | 0.8750 | 0.7368 | 0.8000 | 152 |
| `crop_224px` | 3 | 0.8368 | **0.9938** | 0.9086 | 160 |
| `crop_256px` | 0 | 1.0000 | 0.2500 | 0.4000 | 4 |
| `crop_256px` | 1 | 0.9586 | 0.8634 | 0.9085 | 161 |
| `crop_256px` | 2 | 0.8333 | 0.8224 | 0.8278 | 152 |
| `crop_256px` | 3 | 0.8674 | 0.9812 | **0.9208** | 160 |
| `crop_adaptive_224px` | 0 | 0.5714 | **1.0000** | **0.7273** | 4 |
| `crop_adaptive_224px` | 1 | **0.9760** | 0.7578 | 0.8531 | 161 |
| `crop_adaptive_224px` | 2 | 0.6808 | **0.9539** | 0.7945 | 152 |
| `crop_adaptive_224px` | 3 | **0.9697** | 0.8000 | 0.8767 | 160 |

### Four-Way Localization & Mask Comparison
| Variant | Class | Precision | Recall | F1 | Support |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `rgb_gt_loc` | 0 | 0.0000 | 0.0000 | 0.0000 | 4 |
| `rgb_gt_loc` | 1 | 0.5455 | 0.1491 | 0.2341 | 161 |
| `rgb_gt_loc` | 2 | 0.2899 | 0.3947 | 0.3343 | 152 |
| `rgb_gt_loc` | 3 | 0.4258 | 0.5562 | 0.4824 | 160 |
| `rgb_plus_gt_mask` | 0 | 0.2222 | 0.5000 | 0.3077 | 4 |
| `rgb_plus_gt_mask` | 1 | 0.8869 | **0.9255** | **0.9058** | 161 |
| `rgb_plus_gt_mask` | 2 | **0.9051** | **0.8158** | **0.8581** | 152 |
| `rgb_plus_gt_mask` | 3 | 0.9448 | **0.9625** | **0.9536** | 160 |
| `rgb_pred_loc` | 0 | 0.0000 | 0.0000 | 0.0000 | 4 |
| `rgb_pred_loc` | 1 | 0.4108 | 0.4720 | 0.4393 | 161 |
| `rgb_pred_loc` | 2 | 0.3321 | 0.5724 | 0.4203 | 152 |
| `rgb_pred_loc` | 3 | 0.0000 | 0.0000 | 0.0000 | 160 |
| `rgb_plus_pred_mask` | 0 | 0.0385 | 0.2500 | 0.0667 | 4 |
| `rgb_plus_pred_mask` | 1 | 0.6143 | 0.8012 | 0.6954 | 161 |
| `rgb_plus_pred_mask` | 2 | 0.5267 | 0.4539 | 0.4876 | 152 |
| `rgb_plus_pred_mask` | 3 | **0.9545** | 0.6562 | 0.7778 | 160 |

---

## 3. Confusion Matrices (`Rows = True 0–3`, `Cols = Pred 0–3`)

- **`crop_160px`:** `[[1, 3, 0, 0], [5, 127, 29, 0], [0, 15, 121, 16], [0, 4, 20, 136]]`
- **`crop_224px`:** `[[2, 2, 0, 0], [0, 146, 15, 0], [0, 9, 112, 31], [0, 0, 1, 159]]`
- **`crop_256px`:** `[[1, 3, 0, 0], [0, 139, 22, 0], [0, 3, 125, 24], [0, 0, 3, 157]]`
- **`crop_adaptive_224px`:** `[[4, 0, 0, 0], [3, 122, 36, 0], [0, 3, 145, 4], [0, 0, 32, 128]]`
- **`rgb_gt_loc`:** `[[0, 0, 2, 2], [2, 24, 86, 49], [8, 15, 60, 69], [7, 5, 59, 89]]`
- **`rgb_plus_gt_mask`:** `[[2, 2, 0, 0], [5, 149, 7, 0], [2, 17, 124, 9], [0, 0, 6, 154]]`
- **`rgb_pred_loc`:** `[[0, 2, 2, 0], [8, 76, 77, 0], [13, 52, 87, 0], [9, 55, 96, 0]]`
- **`rgb_plus_pred_mask`:** `[[1, 2, 1, 0], [14, 129, 18, 0], [9, 69, 69, 5], [2, 10, 43, 105]]`

---

## 4. Paired Panoramic Bootstrap 95% CIs (`477` Panoramic Groups, `1,000` Resamples)

| Comparison (`Model A` vs. `Model B`) | Accuracy Diff (`A - B`) [95% CI] | Macro F1 Diff (`A - B`) [95% CI] |
| :--- | :---: | :---: |
| `rgb_plus_pred_mask` vs. `rgb_pred_loc` | `+0.2941` [`0.2369`, `0.3543`] | `+0.2903` [`0.2461`, `0.3403`] |
| `rgb_plus_gt_mask` vs. `rgb_gt_loc` | `+0.5368` [`0.4864`, `0.5849`] | `+0.4903` [`0.4005`, `0.5869`] |
| `rgb_plus_gt_mask` vs. `rgb_plus_pred_mask` | `+0.2629` [`0.2159`, `0.3103`] | `+0.2475` [`0.1710`, `0.3366`] |

---

## 5. Missed & False-Positive Lesion Accounting (`n_val = 477`)

- **Missing predicted crops:** `0`
- **Sample-level lesion recall:** `442 / 473` (`0.9345`) — `31` missed ground-truth lesion samples
- **Mask component-level false positives:** `618` false-positive components out of `1,117` total predicted mask components (`55.33%`)

---

## 6. External Validation Protocols

- **DENTEX (`Caries` vs. `Deep caries` bounding boxes):**
  - Evaluate lesion/tooth localization recall and false positives per radiograph on held-out DENTEX splits.
  - Evaluate binary caries-depth staging (`Caries` vs. `Deep caries`) on detected/GT boxes with class-wise precision, recall, F1, and image-level bootstrap CIs.
- **MD-OPG (`Proximal` vs. `Occlusal` pediatric panoramic masks + `Smile Zone`):**
  - Evaluate Stage 1 segmentation Dice/IoU and missed-lesion / false-positive component rates on panoramic and Smile Zone crops.
  - Evaluate surface-type classification (`Proximal` vs. `Occlusal`) with class-wise precision, recall, F1, confusion matrices, and panoramic-level bootstrap CIs.
