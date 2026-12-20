# Stage 2 Results: Doctor-Labelled Depth (`dc1000-stage2-depth-clean`)

Full details, tables, confusion matrix and limitations: `stage2_doctor_depth/RESULTS.md`.

- **Ground truth:** doctor-coded PNG masks (`102` -> `0` superficial, `153` -> `1` medium, `255` -> `2` deep; background ignored at `-100`).
- **Model:** U-Net with ResNet34 encoder, whole panorama at 512x1024, 5-fold panorama-grouped CV on 493 training panoramas, 5-model ensemble on the 100 test panoramas.
- **Scope:** background is ignored, so this measures depth classification **given doctor lesion locations**. It does not measure detection, missed lesions or false positives.
- **Out-of-fold CV (3,836 lesions):** lesion-level macro-F1 `0.671` (95% CI `0.654-0.687`, bootstrap over panoramas).
- **Held-out test ensemble (100 panoramas, 623 lesions):** lesion-level macro-F1 `0.720` (95% CI `0.684-0.756`), accuracy `72.6%`. Per-class F1: superficial `0.783`, medium `0.565`, deep `0.813`. Pooled macro Dice `0.696`.
- **Results files:** `stage2_doctor_depth/results/` (CSV files). **Fold assignments:** `stage2_doctor_depth/stage2_train_folds_gkf.csv`.
- **Superseded first run:** archived in `stage2_doctor_depth/archive_run1_superseded/` (see `NOTE.md` there). Do not cite its numbers.
- **Not comparable** to the Part A crop-level macro-F1 (`0.717` / `0.793`): different lesion definition, model and metric.
- **Ablation boundary:** earlier `q33`/`q66` area-tier and crop ablations are quarantined in `ablation_area_tiers_NOT_doctor/` and are not clinical depth ground truth.
