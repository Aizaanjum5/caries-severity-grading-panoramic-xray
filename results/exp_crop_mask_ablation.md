# Experiment: Cropping Scale & Mask-Guided Localization Ablation

- **SLURM Job ID:** `15919162`
- **Raw Metrics:** `outputs/remaining_thesis_evals.json`
- **Date:** December 15, 2026

## Results Summary

| Category | Experiment Variant | Accuracy | Macro F1 |
| :--- | :--- | :---: | :---: |
| Cropping Scale | `crop_160` (160×160) | 0.8071 | 0.6607 |
| Cropping Scale | `crop_224` (224×224) | 0.8784 | **0.8234** |
| Cropping Scale | `crop_256` (256×256) | 0.8847 | 0.7643 |
| Cropping Scale | `crop_adaptive_224` | 0.8365 | 0.8129 |
| Mask & Localization | `rgb_gt_loc` | 0.3627 | 0.2627 |
| Mask & Localization | `rgb_pred_loc` | 0.3417 | 0.2149 |
| Mask & Localization | `rgb_plus_gt_mask` | **0.8994** | 0.7563 |
| Mask & Localization | `rgb_plus_pred_mask` | 0.6373 | 0.5069 |

## Key Takeaways
- **`crop_224` is the strongest practical setup:** Highest Macro F1 (**0.8234**) and near-best accuracy (**0.8784**).
- **Predicted mask sensitivity:** `rgb_plus_gt_mask` sets the upper bound (**0.8994** acc), while `rgb_plus_pred_mask` drops by **26.21%** due to upstream mask noise.
- **Localization coordinates alone underperform:** `rgb_gt_loc` and `rgb_pred_loc` struggle without tight cropping or mask fusion.
