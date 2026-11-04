# Project Notes: Caries Severity Classification (DC1000)

*Personal progress log. Last updated: November 2026.*

## In simple words

Dental X-rays can show cavities (caries) at different depths: shallow, middle, or deep. This project teaches a computer to look at a cavity and say how deep it is. A full system has two parts: first find the cavity on the X-ray, then judge its depth. So far I have worked only on the second part, judging the depth.

## Goal

The planned thesis pipeline has two stages:

- **Stage 1:** segmentation of caries on panoramic X-rays (nnU-Net).
- **Stage 2:** classifying each lesion as shallow, middle, or deep (ResNet50).

The thesis question: **does using explicit segmentation improve severity classification?**

So far I have worked only on **Stage 2**, using the doctors' masks to locate the lesions. This gives an upper bound for the full pipeline.

## Setup

- Google Colab with a free T4 GPU.
- Files stored in Google Drive (`caries_project` folder).

## Data: what I found

- DC1000 is about 1.1 GB and comes with a train/test split. There is **no overlap** between the train and test images.
- **Severity labels exist only for about 500 panoramas** (497 train, 100 test). In the `colors` masks, pixel value 102 = shallow, 153 = middle, 255 = deep.
- The large `train` folder (2,389 slices) only has caries / no caries labels, so it cannot train the classifier. It is meant for Stage 1.
- Lesions are tiny compared to the whole X-ray (about 1435 x 2943 px), so I cut a crop around each lesion.
- Lesion size differs strongly by class (median area: shallow 107 px, middle 323 px, deep 1,484 px).

## Cleaning

- Removed 61 lesions smaller than 20 px (probably annotation noise).
- Removed 7 images whose size did not match their masks (30 lesions), because the crops would have been misaligned.
- Made a validation set by splitting **by image, not by crop**, so crops from one X-ray never appear in both train and test.
- Final lesion counts:

| Split | Deep | Middle | Shallow |
|---|---|---|---|
| Train | 679 | 911 | 1,597 |
| Validation | 128 | 187 | 305 |
| Test | 176 | 165 | 281 |

- Made 160 x 160 px crops centered on each lesion. Checked by drawing the doctor's outline on top: the lesions sit on the teeth near the center.

## Results (experiment 1: 160 px crops)

| Model | Test macro-F1 |
|---|---|
| Lesion-size-only baseline | 0.673 |
| ResNet50 (ImageNet pretrained, class weights) | 0.712 |

- ResNet50 test accuracy: 0.733 on 622 lesions.
- Per-class F1: shallow 0.81, deep 0.80, **middle 0.53**. Most mistakes are between neighboring classes (middle confused with shallow or deep).
- Difference over the baseline: +0.040, 95% confidence interval [-0.005, 0.086]. This is **not clearly significant**, so the honest statement is "comparable, with a likely small advantage for the ResNet".
- The model overfits: training loss keeps falling while validation F1 stays around 0.65 to 0.72.

**Wording I can use for now:** "Preliminary results (ongoing): a fine-tuned ResNet50 achieves macro-F1 0.71 on a held-out test set of 622 lesions from DC1000, compared to 0.67 for a lesion-size-only baseline."

## Limitations (to mention in the thesis)

- The doctors' masks tell the model where each lesion is, so these results are an **upper bound** for the full pipeline.
- Some crops contain more than one lesion.
- Very large deep lesions are cut off by the 160 px window.
- Only one training run (one seed) so far.
- Severity labels cover only about 500 panoramas.

## Files on Drive

- `lesions.csv`
- `lesions_crops_clean.csv`
- `crops160_clean.zip`
- `resnet50_best.pt`

## Next steps

1. 256 px crops (change only the crop size).
2. Several random seeds, reporting the mean.
3. Add the lesion mask as an extra input channel.
4. nnU-Net segmentation, then ResNet50 on its predicted regions, compared with the doctor-mask version.
5. External validation on DENTEX / MD-OPG.
