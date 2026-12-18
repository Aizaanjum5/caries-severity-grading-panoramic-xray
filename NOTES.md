# Part B Evaluation Notes: Lesion-Size-Bin Experiments (DC1000, Komondor HPC)

> **Read this first.** Everything in this file uses **lesion-size bins, NOT clinical caries depth.**
> Bins are computed from mask pixel counts by `scripts/generate_labels.py`
> (bin 0 = empty mask; bin 1 = 1-377 px; bin 2 = 378-1365 px; bin 3 = 1369+ px).
> The mask therefore contains the quantity that defines the label, so any model that sees the mask can recover the label.
> The CSV column is still called `severity_label` for compatibility with older scripts.
> The clinical (doctor-labelled shallow / middle / deep) results are in **Part A of `README.md`**.

**Environment:** Komondor HPC, nnU-Net v2 (Stage 1) + weighted ResNet-50 (Stage 2), fold 4 held-out split.
**Data:** 2,389 lesion crops, 1,912 train / 477 validation (random stratified split of crops).

---

## 1. Purpose

These runs were used for **pipeline development** (does the code run end to end, how large is the loss when a predicted mask replaces the ground-truth mask). They do **not** show anything about clinical severity.

## 2. Known limitations (apply to every table below)

1. **Label is a function of mask area.** Size-only, mask-only and image + mask models are not independent evidence of "spatial guidance".
2. **Cut-offs (q33, q66) were computed on all 2,389 samples**, including validation, so they were not fitted on training data only.
3. **Split is by crop, not by panorama.** Slices come from the same panoramas, so train/validation leakage is possible. The "0 overlapping stems" check (`train_val_stem_overlap_count = 0`) is **name-based only** and does not prove panorama-level separation.
4. **Bootstrap is not at panorama level.** Case IDs are per slice, so the 477 groups are 477 crops. The intervals are effectively ordinary bootstrap intervals over crops.
5. **Class 0 has only n = 4 validation samples** (17 in total). Macro-F1 and any "best crop size" statement are dominated by these 4 samples.
6. **Mask-perturbation results were computed on all 2,389 samples, including training samples.**
7. **Dilation and erosion change the mask area, which changes the label by construction.** The accuracy drop shows the model reads area from the mask, not that it uses "radial depth". The ellipse keeps a similar area, which is why it loses little.
8. The same configuration appears with different numbers in different files because they are different runs (see `results/exp_crop_mask_ablation.md`).

## 3. Results (size bins)

### 3.1 Crop size comparison (RGB + GT mask, class-weighted, fold 4)
Source: `outputs/remaining_thesis_evals.json`.

| Crop | Accuracy | Macro-F1 | Class 0 F1 (n=4) | Class 1 F1 (n=161) | Class 2 F1 (n=152) | Class 3 F1 (n=160) |
|---|---:|---:|---:|---:|---:|---:|
| 160 px | 80.71% | 0.6607 | 0.2000 | 0.8194 | 0.7516 | 0.8718 |
| 224 px | 87.84% | 0.8234 | 0.6667 | 0.9182 | 0.8000 | 0.9086 |
| 256 px | 88.47% | 0.7643 | 0.4000 | 0.9085 | 0.8278 | 0.9208 |
| Adaptive 224 px | 83.65% | 0.8129 | 0.7273 | 0.8531 | 0.7945 | 0.8767 |

**Interpretation:** the differences in macro-F1 are driven mostly by class 0 (4 samples). Accuracy and the F1 of classes 1-3 are similar across 224 and 256 px. No reliable "best crop size" can be named from this table.

### 3.2 Four-way comparison (fold 4, 224 px)
Sources: `outputs/remaining_thesis_evals.json`, `outputs/four_way_comparison_fold4.json`.

| Configuration | Accuracy | Macro-F1 |
|---|---:|---:|
| RGB, GT localisation | 36.27% | 0.2627 |
| RGB + GT mask | 89.94% | 0.7563 |
| RGB, predicted localisation | 34.17% | 0.2149 |
| RGB + predicted mask | 63.73% | 0.5069 |
| Mask only (reference) | 85.74% | 0.8211 |

**Interpretation:** the mask-only model is as good as or better than image + mask, which confirms that the mask carries the label. The drop from GT to predicted mask (89.94% to 63.73%) measures how well predicted masks reproduce **lesion area**; it is not a clinical-depth result. Bootstrap CIs in `outputs/` are over crops (see limitation 4) and should not be quoted as panorama-level or as evidence of a clinical benefit.

### 3.3 Mask perturbations (224 px, weighted; n = 2,389 including training samples)
Source: `outputs/mask_ablations_224_weighted.json`.

| Variant | Accuracy | Macro-F1 |
|---|---:|---:|
| Original | 93.85% | 0.8389 |
| Equivalent ellipse | 92.01% | 0.8222 |
| Shifted +10 px | 86.40% | 0.7588 |
| Bounding box | 76.85% | 0.7275 |
| Dilated | 55.50% | 0.5857 |
| Eroded | 44.54% | 0.3878 |

**Interpretation:** a variant that preserves the area (ellipse) keeps performance, and variants that change the area (dilation, erosion, box) lower it, as expected when the label is defined by area. **This experiment must be repeated on Part A (doctor depth labels) with a held-out test set** before drawing any conclusion about shape or boundary sensitivity.

### 3.4 Stage 1 detection accounting (fold 4)
* 477 validation crops audited (473 with a ground-truth lesion mask).
* Lesion recall: 442 / 473 = 93.45% (31 missed lesions).
* 1,117 predicted components, of which 618 are false-positive components.

## 4. External validation (DENTEX and MD-OPG): protocols only, not yet evaluated

The two datasets use different annotation systems, so the DC1000 labels cannot be mapped to them directly.

1. **DENTEX:** *caries* vs *deep caries* (plus other pathologies). Planned protocol: lesion recall and false positives per radiograph, then binary caries vs deep-caries classification with per-class precision / recall / F1 and image-level bootstrap CIs.
2. **MD-OPG:** proximal vs occlusal caries masks. Planned protocol: Dice / IoU and missed / false-positive components, then surface-type classification with confusion matrices and panorama-level bootstrap CIs.

## 5. Next steps

1. Run the full leakage check, then nnU-Net inference on the 100 doctor-labelled test panoramas.
2. Produce out-of-fold nnU-Net predictions for Stage 2 training data.
3. Run the four configurations (GT / predicted, with / without mask) on **Part A doctor labels**, with panorama-level bootstrap.
4. Repeat the mask perturbations and crop-size experiments on Part A.

## 6. Files

* `scripts/run_remaining_thesis_evals.py`, `scripts/run_four_way_comparison.py`, `scripts/run_mask_ablations.py`
* `slurm/run_remaining_evals_cpu16.sbatch`
* `outputs/remaining_thesis_evals.json`, `outputs/mask_ablations_224_weighted.json`, `outputs/four_way_comparison_fold4.json`
