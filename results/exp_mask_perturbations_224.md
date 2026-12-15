# Experiment: Mask Shape Alternatives & Perturbations (224px Weighted)

- **Source File:** `outputs/mask_ablations_224_weighted.json` (`n = 2,389` samples)
- **Date:** December 15, 2026

## Results Summary

| Mask Variant | Samples | Accuracy | Macro F1 |
| :--- | :---: | :---: | :---: |
| `original` | 2,389 | **0.9385** | **0.8389** |
| `ellipse` | 2,389 | 0.9201 | 0.8222 |
| `shifted` | 2,389 | 0.8640 | 0.7588 |
| `bbox` | 2,389 | 0.7685 | 0.7275 |
| `dilated` | 2,389 | 0.5550 | 0.5857 |
| `eroded` | 2,389 | 0.4454 | 0.3878 |

## Key Takeaways
- **`ellipse` closely matches `original`:** Macro F1 only changes from `0.8389` to `0.8222` (`-0.0167`), showing coarse region/shape coverage accounts for much of the gain.
- **Erosion and dilation degrade sharply:** Shrinking (`eroded`, `0.3878` Macro F1) or expanding (`dilated`, `0.5857` Macro F1) the mask causes major performance drops.
