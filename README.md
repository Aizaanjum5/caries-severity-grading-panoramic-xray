# Multi-Scale Caries Severity Grading on Panoramic X-Rays (DC1000)

Deep learning pipeline for automated dental caries severity grading using **4-channel (RGB Image + Segmentation Mask) ResNet50** models trained across multiple crop resolutions (`160px`, `224px`, `256px`) on the DC1000 dataset.

## Multi-Scale Ablation Results (Komondor HPC)

| Resolution | Overall Accuracy | Macro F1-Score | Class 1 F1 (Mild) | Class 2 F1 (Mod) | Class 3 F1 (Severe) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **160px** | 81.59% | 0.6142 | 0.8190 | 0.7391 | 0.8987 |
| **224px** *(Best)* | **89.75%** | **0.6760** | **0.9264** | **0.8589** | **0.9186** |
| **256px** | 89.12% | 0.6697 | 0.8959 | 0.8469 | 0.9362 |
