# Stage 2: whole-panorama depth model (doctor labels)

Model: U-Net with ResNet34 encoder (ImageNet weights), input 512x1024, three classes
(superficial / medium / deep), background ignored. 493 training panoramas, 5-fold
panorama-grouped cross-validation (CV), 5-model ensemble on the 100 test panoramas.

IMPORTANT: background pixels are ignored in training and scoring, so this measures
depth classification GIVEN doctor-drawn lesion locations. It does not measure
detection, missed lesions or false positives.

Lesion = connected region (>= 20 px) of one doctor class. The model's class for a
lesion is the most common predicted class inside it.

## Out-of-fold CV (493 training panoramas, 3,836 lesions)
- Macro-F1 0.671 (95% CI 0.654-0.687, bootstrap over panoramas), accuracy 68.1%.
- F1: superficial 0.762, medium 0.560, deep 0.692.
- Adjacent-class errors 29.0%, non-adjacent 2.9%.
- Batch-averaged validation Dice used for model selection (5 folds): 0.609 +- 0.032.
  This is a development metric and is not comparable to the pooled test Dice.

## Test (100 panoramas, 623 lesions, 5-model ensemble)
- Macro-F1 0.720 (95% CI 0.684-0.756), accuracy 72.6%.

| Class | Precision | Recall | F1 | Lesions |
|---|---:|---:|---:|---:|
| Superficial | 0.835 | 0.737 | 0.783 | 281 |
| Medium | 0.505 | 0.642 | 0.565 | 165 |
| Deep | 0.842 | 0.785 | 0.813 | 177 |

Confusion matrix (rows = doctor, columns = model):

| | Superficial | Medium | Deep |
|---|---:|---:|---:|
| Superficial | 207 | 66 | 8 |
| Medium | 41 | 106 | 18 |
| Deep | 0 | 38 | 139 |

- Pooled Dice 0.641 / 0.523 / 0.924 (macro 0.696).
- Per-image Dice (classes present in the image only) 0.624 / 0.518 / 0.894.
- Adjacent-class errors 26.2%, non-adjacent 1.3%. Medium is over-predicted.

## Limitations
- Epochs were chosen on each validation fold, so CV results are mildly optimistic;
  the test set was not used for selection.
- Training loss was NaN for some batches in fold 3 (epochs 4-5); likely a batch with
  no labelled pixels or mixed-precision overflow; not investigated further.
- The training log has no line for fold 3 epoch 14 (cause not investigated); the
  selected best epoch for that fold was 18.
- Early stopping used a noisy batch-averaged Dice with patience 4; fold 0 stopped
  after epoch 8 (best epoch 4).
- Images were downsized to 512x1024; small lesions lose pixels.
- The CI reflects test-panorama sampling only, not training randomness.
- The test set was evaluated twice (see archive_run1_superseded); settings were
  unchanged between the two runs.
- Not comparable to the Part A crop-level macro-F1 (0.717 / 0.793): different
  lesion definition, model and metric.
- Data note: stage2_manifest.csv lists image/mask paths and pixel counts; the DC1000 images and masks themselves are not in this repository.
