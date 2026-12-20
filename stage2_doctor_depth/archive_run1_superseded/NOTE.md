# Superseded first run (do not cite)

These files come from a first Kaggle run of the same Stage 2 configuration
(U-Net, ResNet34 encoder, 512x1024, 5-fold panorama-grouped CV).
The model checkpoints of that run were not preserved, and its evaluation used
metrics that differ from the final run (batch-averaged / pooled Dice; per-image
Dice counted classes absent from the image as 1.0). The run could therefore
not be reproduced or audited and was repeated with saved checkpoints and
lesion-level metrics. Results are kept only for transparency.
The test set was evaluated once in this run and once in the final run.
No settings were tuned between the two runs.
