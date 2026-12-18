# Stage 2 Results — Doctor-Labeled Depth (`dc1000-stage2-depth-clean`)

- **Ground truth:** Doctor-coded PNG pixel masks (`102` -> `0` superficial, `153` -> `1` medium, `255` -> `2` deep; background ignored at `-100`).
- **5-Fold Grouped CV (`resnet34` U-Net, 493 train panoramas):** `0.617 ± 0.021` macro Dice (`stage2_doctor_depth/cv_5fold_summary.csv`).
- **Held-Out Test Ensemble (5 folds, 100 test panoramas):**
  - Per-image macro Dice: `0.6610` (`0.6593` / `0.4668` / `0.8570`)
  - Corpus-pooled macro Dice: `0.7158` (`0.6638` / `0.5585` / `0.9251`, `stage2_doctor_depth/test_100_ensemble_metrics.csv`)
- **Fold assignments:** `stage2_doctor_depth/stage2_train_folds_seed_gkf.csv`
- **Ablation boundary:** Earlier `q33`/`q66` area-tier and crop ablations are quarantined in `ablation_area_tiers_NOT_doctor/` and are not clinical depth ground truth.
