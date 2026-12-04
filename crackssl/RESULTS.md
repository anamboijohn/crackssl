# Results so far (Kaggle T4, 2026-12-03)

Split: 8,532 train / 1,704 val / 1,684 test object crops, grouped so copies of a photo never cross splits.
Every number is on **test**, macro-F1 unless stated. All choices (C, epoch) were made on val.
Probe = class-balanced logistic regression, C grid 1e-4 … 10 chosen on val.

## Frozen-feature evaluation

| Backbone | kNN F1 | Probe F1 | Probe acc | Probe C | k-means NMI | k-means ARI | Mapped F1 |
|---|---|---|---|---|---|---|---|
| Supervised ResNet-18 from scratch | 0.702 | 0.685 | 0.802 | 0.3 | 0.430 | 0.449 | 0.579 |
| DINOv2 ViT-S/14 + continued DINO (run D) | 0.570 | 0.596 | 0.720 | 1.0 | 0.084 | 0.035 | 0.241 |
| ResNet-50 ImageNet | 0.455 | 0.540 | 0.666 | 0.01 | 0.095 | 0.063 | 0.270 |
| DINOv2 ViT-S/14 | 0.513 | 0.518 | 0.651 | 0.03 | 0.078 | 0.039 | 0.237 |
| ResNet-18 DINO from scratch (E2) | 0.447 | 0.504 | 0.640 | 0.3 | 0.071 | 0.023 | 0.201 |
| ViT-S/14 DINO from scratch (E1) | 0.479 | 0.421 | 0.552 | 1.0 | 0.073 | 0.030 | 0.199 |
| ResNet-18 random | 0.216 | 0.302 | 0.413 | 0.1 | 0.031 | 0.006 | 0.158 |

## Run D: continued DINO from DINOv2 ViT-S/14

Kaggle committed run (crackssl-run-d v1), 30 epochs on the 22,276-image unlabelled train pool, about 3.4 h on a T4.
kNN val macro-F1 by epoch: 0.478 before training, then 0.513 (ep 4), 0.519 (9), 0.535 (14), 0.539 (19), 0.547 (24), 0.551 (29).
The best checkpoint is the last epoch, and val was still rising when the run ended.
On test, compared with off-the-shelf DINOv2: kNN 0.513 → 0.570, probe 0.518 → 0.596. Clustering (NMI) did not improve.

## E1: ViT-S/14 DINO from scratch

Kaggle committed run (crackssl-run-d version 2), 90 epochs (lr 5e-4 per 256, 10 warm-up epochs) on the same 22,276-image unlabelled pool, about 9.2 h on a T4.
kNN val macro-F1 by epoch: 0.138 at random init, then 0.242 (ep 4), 0.348 (9), 0.429 (14), 0.447 (19), 0.473 (29), 0.491 (39), 0.501 (49), 0.506 (59), 0.510 (69), 0.520 (79), 0.521 (84 and 89).
It plateaued near the end of the schedule, as the learning rate decayed.
On test: kNN 0.479, probe 0.421. That is far above random init (0.216 / 0.302) but below every ImageNet or DINOv2 starting point.
Unusually, the probe scores below kNN here, and its best C (1.0) is mid-grid.

## E2: ResNet-18 DINO from scratch

Kaggle committed run (crackssl-run-d version 3), planned 150 epochs (batch 64, so peak lr 1.25e-4), on the same pool.
It hit the 10.8 h time limit and stopped after epoch 120 (about 5.25 min/epoch), so the learning rate had not finished decaying (1.4e-5 at the end).
kNN val macro-F1 by epoch: 0.241 at random init, then 0.369 (ep 4), 0.402 (9), 0.405 (14), then flat around 0.40–0.42 until epoch 44, then rising slowly: 0.434 (49), 0.449 (54), 0.454 (69), 0.461 (79), 0.467 (89), 0.474 (99), 0.475 (114), 0.480 (119, best).
On test: kNN 0.447, probe 0.504. Compared with E1 (ViT-S from scratch), kNN is lower but the probe is 8 points higher.
Both from-scratch backbones stay below the ImageNet and DINOv2 starting points, and well below run D.

## Supervised ResNet-18 classifier (fine-tuned head)

60 epochs, lr_backbone 1e-3, best val macro-F1 0.686 at epoch 45.
Test macro-F1 **0.640**, accuracy 0.774.

| Class | Classifier F1 | Probe-on-its-features F1 |
|---|---|---|
| Alligator crack | 0.544 | 0.580 |
| Longitudinal crack | 0.888 | 0.882 |
| Oblique crack | 0.621 | 0.582 |
| Pothole (14 test objects) | 0.296 | 0.452 |
| Repair | 0.664 | 0.765 |
| Transverse crack | 0.825 | 0.852 |

## Label efficiency (probe macro-F1, mean ± std over 3 seeds)

| Labels used | Run D (DINOv2 + DINO) | ResNet-50 IN | DINOv2 | E2 ResNet-18 scratch DINO | E1 ViT-S scratch DINO | ResNet-18 random |
|---|---|---|---|---|---|---|
| 1% (85) | **0.447 ± 0.014** | 0.330 ± 0.018 | 0.345 ± 0.026 | 0.360 ± 0.027 | 0.313 ± 0.038 | 0.210 ± 0.031 |
| 5% (427) | **0.528 ± 0.010** | 0.429 ± 0.012 | 0.440 ± 0.031 | 0.429 ± 0.005 | 0.349 ± 0.005 | 0.251 ± 0.012 |
| 10% (852) | **0.586 ± 0.016** | 0.468 ± 0.018 | 0.494 ± 0.031 | 0.470 ± 0.013 | 0.394 ± 0.015 | 0.274 ± 0.014 |
| 25% (2,133) | **0.589 ± 0.029** | 0.496 ± 0.020 | 0.488 ± 0.000 | 0.485 ± 0.004 | 0.410 ± 0.012 | 0.290 ± 0.002 |
| 100% (8,532) | **0.596** | 0.540 | 0.518 | 0.504 | 0.421 | 0.302 |

Run D, E1 and E2 numbers were read from each Kaggle version's saved `results/<name>_224.json` (computed by the same evaluation, same seeds).
- Run D with 10% of the labels (0.586) beats every other self-supervised or ImageNet backbone using 100% of them. Its curve is almost flat above 10%.
- E2 (ResNet-18 DINO from scratch) matches ImageNet ResNet-50 at 1–10% labels and beats it at 1%, despite never seeing any image outside this dataset.
- E1 (ViT-S from scratch) is the weakest SSL arm at every fraction. Its kNN overtakes its probe from 25% labels upward (0.417 vs 0.410 at 25%, 0.479 vs 0.421 at 100%).

The supervised backbone is left out of this table on purpose. Its features were trained with 100% of the train labels, so a probe on 1% of them is not a low-label result (it scores about 0.70 at every fraction).

## Notes
- Reruns in a fresh session reproduced every number exactly (deterministic split and training).
- The fine-tuned classifier (0.640) scores below kNN (0.702) and the probe (0.685) on its own frozen features.
