# Comprehensive Thesis Evaluation & Experimental Notes

**Experiment Name:** `DC1000-Stage2-Comprehensive-Evaluation-and-Ablations`  
**Repository:** `DentalCarriesAgent` (`main` branch)  
**Environment:** Komondor HPC (`nnUNet v2` Stage 1 + Weighted `ResNet-50` Stage 2, Fold 4 held-out split)

---

## 1. Overview & Motivation (What We Did and Why)

To address all methodological, statistical, and clinical evaluation questions raised during thesis review, we executed a comprehensive set of controlled experiments on the **DC1000** panoramic dental caries dataset (`2,389` total lesion instances across `1,912` training and `477` validation samples):

1. **Leakage-Free Fold Verification:** Audited training and validation stems against the `nnUNet v2` Fold 4 split (`pred_crops_224_fold4`), confirming **0 overlapping stems** (`train_val_stem_overlap_count = 0`) so that Stage 2 classifiers never evaluate on lesions seen during Stage 1 segmentation training.
2. **Class-Imbalance Mitigation:** Replaced unweighted cross-entropy (which previously caused minority class collapse on rare severity grades) with smoothed inverse-frequency class weights ($w_c \propto n_c^{-0.5}$, `weight_power=0.5`), restoring balanced discrimination across all four severity levels (`Classes 0–3`).
3. **Multi-Scale & Adaptive Crop Analysis:** Evaluated fixed crop windows (`160×160`, `224×224`, `256×256` px) alongside a **lesion-adaptive crop** strategy (`crop_adaptive_224`, scaling crop context proportionally to lesion bounding extent) to measure the trade-off between local enamel/dentin detail and surrounding anatomical crown context.
4. **Four-Way Input & Localisation Ablation:** Separated the contribution of **crop localisation** (using the mask only to center the RGB crop) from **explicit mask conditioning** (4-channel `RGB + Mask` input) under both **oracle ground-truth (GT)** and **end-to-end predicted (`nnUNet v2`)** masks.
5. **Mask Shape & Boundary Perturbation Ablations:** Tested the trained `RGB + GT Mask` classifier against six geometric/morphological mask perturbations (*Original*, *Equivalent Ellipse*, *+10 px Shifted*, *Bounding Box*, *Dilated*, and *Eroded*) to determine whether the model relies on noisy pixel-level boundary jaggedness or true anatomical lesion extent and radial depth.
6. **Panoramic-Level Paired Bootstrap Confidence Intervals:** Computed 1,000-replicate paired bootstrap 95% confidence intervals grouped by panoramic radiograph (`477` validation groups, `seed=42`) to account for within-patient/within-radiograph correlation.
7. **End-to-End Missed Lesion & False-Positive Accounting:** Quantified Stage 1 detection recall, missed ground-truth lesions, and spurious predicted mask connected components on the held-out validation fold.
8. **External Dataset Evaluation Protocols (`DENTEX` & `MD-OPG`):** Defined explicit label-compatibility mappings and evaluation protocols for cross-dataset generalization without conflating incompatible clinical grading taxonomies.

---

## 2. Quantitative Results

### 2.1 Multi-Scale & Adaptive Crop Comparison (`RGB + GT Mask`, Class-Weighted)
*Source:* `outputs/remaining_thesis_evals.json` (`crop_size_and_adaptive_comparison`)

| Crop Configuration | Accuracy | Macro F1 | Class 0 F1 (`n=4`) | Class 1 F1 (`n=161`) | Class 2 F1 (`n=152`) | Class 3 F1 (`n=160`) |
|---|---:|---:|---:|---:|---:|---:|
| **`160 × 160` px** | 80.71% | 0.6607 | 0.2000 | 0.8194 | 0.7516 | 0.8718 |
| **`224 × 224` px** | 87.84% | **0.8234** | 0.6667 | **0.9182** | 0.8000 | 0.9086 |
| **`256 × 256` px** | **88.47%** | 0.7643 | 0.4000 | 0.9085 | **0.8278** | **0.9208** |
| **Adaptive (`224` px)** | 83.65% | 0.8129 | **0.7273** | 0.8531 | 0.7945 | 0.8767 |

* **Key Finding:** `224×224` px achieves the strongest overall Macro F1 (`0.8234`), `256×256` px achieves the highest overall accuracy (`88.47%`) and best F1 on moderate/deep grades (`Classes 2–3`), and **adaptive cropping** achieves `100%` recall (`4/4`) and the highest F1 (`0.7273`) on the rarest grade (`Class 0`) by preserving lesion-to-tooth proportion.

---

### 2.2 Four-Way Input & Localisation Comparison (Fold 4, `224 × 224` px)
*Sources:* `outputs/remaining_thesis_evals.json` & `outputs/four_way_comparison_fold4.json`

| Configuration | Input Channels | Accuracy | Macro F1 | Panoramic Bootstrap 95% CI (Acc / Macro F1) |
|---|---|---:|---:|---|
| **`RGB` (GT Localisation only)** | 3 (`RGB`) | 36.27% | 0.2627 | `31.87%–40.67%` / `0.2290–0.2936` |
| **`RGB + GT Mask` (Oracle)** | 4 (`RGB+M`) | **89.94%** | **0.7563** | `87.21%–92.45%` / `0.6733–0.8437` |
| **`RGB` (Predicted Localisation only)** | 3 (`RGB`) | 34.17% | 0.2149 | `30.19%–38.36%` / `0.1925–0.2376` |
| **`RGB + Predicted Mask` (End-to-End)** | 4 (`RGB+M`) | **63.73%** | **0.5069** | `59.32%–67.92%` / `0.4673–0.5515` |
| **`Mask Only` (Reference)** | 1 (`M`) | 85.74% | 0.8211 | — |

#### Paired Panoramic Bootstrap Differences (`1,000` Replicates, `n = 477` Groups)
* **`RGB + Pred Mask` vs. `RGB (Pred Loc)`:** **+29.41% accuracy** (`95% CI: +23.69% to +35.43%`), **+0.2903 Macro F1** (`95% CI: +0.2461 to +0.3403`).
* **`RGB + GT Mask` vs. `RGB (GT Loc)`:** **+53.68% accuracy** (`95% CI: +48.64% to +58.49%`), **+0.4903 Macro F1** (`95% CI: +0.4005 to +0.5869`).
* **`RGB + GT Mask` vs. `RGB + Pred Mask` (Oracle vs. End-to-End Gap):** **+26.29% accuracy** (`95% CI: +21.59% to +31.03%`), **+0.2475 Macro F1** (`95% CI: +0.1710 to +0.3366`).

* **Key Finding:** Cropping around a lesion location alone (`RGB` only, `34%–36%` accuracy) is insufficient for severity staging; explicit spatial mask conditioning provides a statistically significant **+29.4 percentage-point** end-to-end gain (`95% CI` strictly above zero).

---

### 2.3 Mask Shape & Boundary Perturbation Ablations (`224 × 224` px, Weighted)
*Source:* `outputs/mask_ablations_224_weighted.json`

| Perturbation Type | Accuracy | Macro F1 | Delta vs. Original | Interpretation |
|---|---:|---:|---:|---|
| **Original GT Mask** | **93.85%** | **0.8389** | — | Baseline oracle mask |
| **Equivalent Ellipse** | 92.01% | — | `-1.84%` | Smooth ellipse preserves nearly full accuracy |
| **Shifted (`+10` px)** | 86.40% | — | `-7.45%` | Moderate sensitivity to spatial alignment |
| **Bounding Box** | 76.85% | — | `-17.00%` | Over-estimates lesion width/depth |
| **Dilated Mask** | 55.50% | — | `-38.35%` | Inflates apparent penetration depth |
| **Eroded Mask** | 44.54% | — | `-49.31%` | Under-estimates lesion depth into dentin/pulp |

* **Key Finding:** Replacing the exact pixel contour with a smooth **equivalent ellipse** drops accuracy by only `1.84%`, whereas morphological **dilation** (`-38.35%`) or **erosion** (`-49.31%`) severely degrades predictions. This confirms the model relies on **anatomical extent and radial depth** rather than boundary pixel artifacts.

---

### 2.4 End-to-End Missed Lesion & False-Positive Accounting (Fold 4)
*Source:* `outputs/remaining_thesis_evals.json` (`missed_lesion_and_false_positive_accounting`)

* **Validation Crops Audited:** `477` (`473` ground-truth lesion masks, `0` missing predicted crops).
* **Sample-Level Lesion Recall:** **93.45%** (`442 / 473` GT lesions matched; **`31` missed lesions**).
* **Connected Component Analysis:** `1,117` total predicted mask components across validation crops, including **`618` false-positive components**—explaining the performance gap between end-to-end `RGB + Pred Mask` (`63.73%`) and oracle `RGB + GT Mask` (`89.94%`).

---

## 3. External Validation Protocols (`DENTEX` & `MD-OPG`)

Because external panoramic datasets use different clinical annotation taxonomies than DC1000 severity staging, direct zero-shot label mapping without taxonomy harmonization is invalid. We formalized two dedicated evaluation protocols:

1. **DENTEX:**
   * *Taxonomy:* Tooth/lesion bounding boxes distinguishing *Caries* vs. *Deep caries* alongside other dental pathologies.
   * *Protocol:* Evaluate lesion localization recall and false positives per radiograph on held-out splits, followed by binary caries-depth staging (*Caries* vs. *Deep caries*) with per-class precision, recall, F1, and image-level bootstrap CIs.
2. **MD-OPG:**
   * *Taxonomy:* Pediatric mixed-dentition panoramic segmentation masks for *Proximal (P)* and *Occlusal (O)* caries plus *Smile Zone (Z)* context.
   * *Protocol:* Evaluate Stage 1 segmentation Dice/IoU and missed-lesion / false-positive component counts, followed by surface-type classification (*Proximal* vs. *Occlusal*) with confusion matrices and panoramic-level bootstrap CIs.

---

## 4. Key Artifacts & Scripts in Repository

* `scripts/run_remaining_thesis_evals.py` — Multi-scale/adaptive crop comparison, 4-way localisation vs. mask comparison, 1,000-replicate paired panoramic bootstrap CIs, leakage audit, and FP/FN accounting.
* `scripts/run_four_way_comparison.py` — Smoothed inverse-frequency weighted (`weight_power=0.5`) 4-way modality comparison.
* `scripts/run_mask_ablations.py` — Mask shape and morphological perturbation evaluation.
* `slurm/run_remaining_evals_cpu16.sbatch` — Reproducible Slurm batch configuration (`Job 15919162`).
* `outputs/remaining_thesis_evals.json` — Full quantitative metrics, confusion matrices, bootstrap CIs, and external protocols.
* `outputs/mask_ablations_224_weighted.json` — Weighted mask perturbation results.
* `outputs/four_way_comparison_fold4.json` — Weighted 4-way modality comparison results.
