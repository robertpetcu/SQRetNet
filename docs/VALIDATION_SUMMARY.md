# Final validation analysis — SQRetNet (2026-12-01)

Source: `sqretnet_complete_results.zip`, read directly; ZIP CRC passed. This document reports validation, not test. The complete historical README is archived separately. No additional training is proposed.

## Inventory and independent consistency checks

- 119 modern runs, 26 final runs, 7 Large runs = **152 modern completed runs**. Three older Stage-2 runs are separate (155 metric/prediction files in total).
- Independently recalculated QWK, five-class macro F1, accuracy, and AUC for grades 0 vs 1 on all 155 saved prediction sets. All matched the JSON values exactly in the analysis environment.
- CSV hash matches `labels_sha256` embedded in the split. Split SHA-256: `d41cc01a2a0017801d00a35587542611291b6e48d324ac08602b15e35158a8e1`. 10,000 rows, 9,000 development, 1,000 reserved test. Each of five CV folds is 7,200 training / 1,800 validation, no group overlap between train/validation or development/test. Validation folds partition development. All 155 saved prediction indices and labels match their assigned validation fold. Four modern final runs use fold 1; the remaining 148 use fold 0.
- Audits 311299 (26/26 final runs plus six references), 311627 (3/3 Large), 311920 (4/4 follow-ups) report zero missing runs and zero GPU errors. Audit 311696 was incomplete (missing Linear Trig) and is superseded by 311920. The initial storage guard failure is not a training failure. Large audits 311627 and 311920 contain 78 and 102 contrast rows. Independently recalculated QWK, F1 and accuracy for every saved decoder/ablation/TTA mode (48/48 and 61/61 rows matched). Intervals below are the original saved paired group-bootstrap intervals (10,000 resamples, seed 2026), not newly run inference.
- 81 source and cluster files common to the supplied source and result ZIPs are byte-identical; three backup files are excluded from the result archive.

## Final-EMA Large results

All Large runs: fold 0, seed 42, 40 epochs, 448x448, batch 16, BF16, full fine-tuning, backbone LR 1e-5, head/adapter LR 1e-3. Baseline/Linear/FullDim matched VQC and Trig pairs have the same head parameter count within each pair. The focal/RPS variant has no matched Large Trig run.

| Run | QWK | Macro F1 | Accuracy | AUC 0–1 |
|---|---|---|---|---|
| C_large40_vqc | 0.82794927 | 0.57126052 | 0.78166667 | 0.71298776 |
| C_large40_trig | 0.81829209 | 0.55651332 | 0.76555556 | 0.73232474 |
| C_large40_linear_vqc | 0.81706568 | 0.58890498 | 0.77833333 | 0.69280754 |
| C_large40_full_vqc | 0.80762650 | 0.51410908 | 0.75388889 | 0.66797288 |
| C_large40_linear_trig | 0.79873747 | 0.55260927 | 0.76555556 | 0.68825507 |
| C_large40_focalrps_vqc | 0.77766637 | 0.60197518 | 0.77111111 | 0.72069555 |
| C_large40_full_trig | 0.76248477 | 0.49028407 | 0.72944444 | 0.57872575 |

The highest final native QWK across 155 runs is Large VQC (0.82794927). Highest final native F1 is Large Focal/RPS (0.60197518). Highest final native accuracy is a tie: Large VQC and HRNet CORN VQC (0.78166667). Best reported final-audit TTA QWK: Large VQC TTA8, 0.831030; best final-audit TTA F1: Large Focal/RPS TTA8, 0.602260. Previous matched ensemble achieves 0.803333 accuracy, QWK 0.799877, macro F1 0.582982. These are exploratory validation results and not independent estimates of generalization. Interim checkpoints may score higher, and cannot be treated as final models unless restored and verified.

## Paired VQC–Trig comparisons

| Pair | Metric | VQC − Trig | 95% CI |
|---|---|---|---|
| Baseline | qwk | +0.009657 | [-0.006031, +0.026326] |
| Baseline | macro_f1 | +0.014747 | [-0.019537, +0.047346] |
| Baseline | accuracy | +0.016111 | [+0.000551, +0.031915] |
| Linear | qwk | +0.018328 | [+0.000459, +0.035864] |
| Linear | macro_f1 | +0.036296 | [+0.001610, +0.070730] |
| Linear | accuracy | +0.012778 | [-0.003332, +0.028365] |
| FullDim | qwk | +0.045142 | [+0.025059, +0.066851] |
| FullDim | macro_f1 | +0.023825 | [-0.010126, +0.058386] |
| FullDim | accuracy | +0.024444 | [+0.008347, +0.041414] |

VQC exceeds Trig descriptively on all three hard metrics in all three configurations. The baseline QWK CI includes zero; Linear and FullDim QWK CIs exclude zero individually. Accuracy CI excludes zero for Baseline and FullDim, F1 CI for Linear. These are dependent exploratory comparisons, uncorrected for multiplicity, conditional on one seed and validation cohort. No general quantum superiority, hardware quantum execution, or quantum speedup is established. Trig is a matched parametric control, not an exhaustive classical comparator.

## Dimension, encoding and backbone scaling

| Comparison | Δ QWK | 95% CI |
|---|---|---|
| C_large40_full_vqc vs C_large40_full_trig | +0.045142 | [+0.025059, +0.066851] |
| C_large40_linear_vqc vs C_large40_linear_trig | +0.018328 | [+0.000459, +0.035864] |
| C_large40_full_vqc vs C_large40_vqc | -0.020323 | [-0.036586, -0.005049] |
| C_large40_full_trig vs C_large40_trig | -0.055807 | [-0.082714, -0.030336] |
| C_large40_linear_vqc vs C_large40_vqc | -0.010884 | [-0.028239, +0.006002] |
| C_large40_linear_trig vs C_large40_trig | -0.019555 | [-0.042780, +0.001476] |

FullDim degrades both transformations relative to their 270-channel baselines (all three hard metrics; individual intervals exclude zero). Increasing capacity is not necessarily beneficial for this dataset. FullDim also changes adapter/head parameter count, so this is not an isolated dimension-only intervention. Linear encoding is not uniformly better: its baseline contrasts for QWK include zero. Large vs Small VQC improves QWK by +0.024434 (95% CI [0.006957, 0.042439]) and accuracy by +0.027778 ([0.012658, 0.043166]); F1 CI crosses zero. Large vs Small Trig QWK difference +0.008665 ([−0.007976, 0.025437]). Batch size and duration also change; cannot attribute the differences solely to the backbone.

## Ablation and TTA

### C_large40_vqc

| Mode | QWK | Macro F1 | Accuracy |
|---|---|---|---|
| native | 0.827949 | 0.571261 | 0.781667 |
| calibrated_crossfit | 0.819636 | 0.570527 | 0.785556 |
| no_global | 0.682655 | 0.317659 | 0.627222 |
| no_regional | 0.798121 | 0.567174 | 0.724444 |
| constant_regional | 0.745734 | 0.441890 | 0.757778 |
| tta4 | 0.828845 | 0.564078 | 0.785000 |
| tta8 | 0.831030 | 0.559839 | 0.785000 |

### C_large40_trig

| Mode | QWK | Macro F1 | Accuracy |
|---|---|---|---|
| native | 0.818292 | 0.556513 | 0.765556 |
| calibrated_crossfit | 0.800548 | 0.541131 | 0.794444 |
| no_global | 0.734938 | 0.354645 | 0.647222 |
| no_regional | 0.749431 | 0.483038 | 0.638889 |
| constant_regional | 0.760948 | 0.452129 | 0.738333 |
| tta4 | 0.829174 | 0.570466 | 0.780000 |
| tta8 | 0.828734 | 0.566233 | 0.777778 |

### C_large40_focalrps_vqc

| Mode | QWK | Macro F1 | Accuracy |
|---|---|---|---|
| native | 0.777666 | 0.601975 | 0.771111 |
| calibrated_crossfit | 0.785678 | 0.577089 | 0.779444 |
| no_global | 0.782091 | 0.560394 | 0.806111 |
| no_regional | 0.772068 | 0.600353 | 0.762222 |
| constant_regional | 0.777644 | 0.591833 | 0.783889 |
| tta4 | 0.782032 | 0.600627 | 0.776667 |
| tta8 | 0.788088 | 0.602260 | 0.777778 |


Large VQC CORAL: removing global reduces QWK by 0.145295 [0.123073, 0.166359]; removing regional reduces it by 0.029828 [0.015359, 0.044222]; constant regional reduces by 0.082215 [0.062997, 0.102515]. Trig: respective global/regional drops 0.083354 and 0.068861, individual CIs exclude zero. Both branches matter in the fitted CORAL models, not evidence that either is causally necessary under retraining. Focal/RPS removal contrasts for QWK all include zero. FullDim VQC with global removed has QWK 0.052422, with regional removed 0.789203: strong imbalance. Large VQC TTA8 gain +0.003080 [−0.004139, 0.010100] is uncertain. Large audit code did not evaluate new Large ensembles; do not imply that it did. Earlier crossfit calibration and ensemble results remain validation-only.

## Optimization history and interim results

| Epoch | Train QWK (EMA eval) | Validation QWK | Validation F1 | Validation accuracy | Train loss (EMA eval) | Validation loss |
|---|---|---|---|---|---|---|
| 4 | 0.794593 | 0.817719 | 0.582187 | 0.810000 | 0.663835 | 0.610347 |
| 8 | 0.790813 | 0.794558 | 0.518041 | 0.785556 | 0.689318 | 0.630385 |
| 12 | 0.782967 | 0.775986 | 0.545678 | 0.796667 | 0.679223 | 0.639213 |
| 16 | 0.828931 | 0.819075 | 0.574170 | 0.812222 | 0.607415 | 0.606562 |
| 20 | 0.847224 | 0.828778 | 0.602600 | 0.817222 | 0.569392 | 0.604395 |
| 24 | 0.856247 | 0.816224 | 0.603905 | 0.808889 | 0.511794 | 0.628044 |
| 28 | 0.897343 | 0.796163 | 0.600635 | 0.798333 | 0.410413 | 0.712414 |
| 32 | 0.924469 | 0.796199 | 0.604901 | 0.795000 | 0.291506 | 0.848410 |
| 36 | 0.940474 | 0.785294 | 0.606733 | 0.781111 | 0.214506 | 0.990915 |
| 40 | 0.948770 | 0.777666 | 0.601975 | 0.771111 | 0.184843 | 1.107915 |

Focal/RPS clearly overfits after epoch 20: the QWK gap grows from 0.01845 to 0.17110 and validation loss increases from 0.604395 to 1.107915 while training evaluation loss falls from 0.569392 to 0.184843. Epoch 20 meets the three previously stated performance objectives together (0.828778 QWK, 0.602600 F1, 0.817222 accuracy). Epoch 36 has F1 0.606733; Linear Trig epoch 12 has QWK 0.839412. These are historical validation observations; retention of corresponding weights is not proven by a history file. The Focal/RPS epoch-20 snapshot subsequently passed preflight, reproducing the four historical validation metrics exactly.

## Limitations and frozen conclusion

The main architecture is Large VQC CORAL, 270-channel adapter; Large Trig CORAL is the matched primary control. No more exploration. The 152 modern runs are mostly one reused validation fold, not independent samples. Seed/fold replication is limited, especially for DINO. Bootstrap captures cohort variability, not optimization-seed variability. Stage-2 reserved split is group-disjoint and absent from the saved Stage-2 prediction files, but prior Stage-1 test usage cannot be ruled out from this archive (the split is inherited from Stage 1 and its evaluator supports `--split test`). Do not claim a pristine held-out test or clinical validation. No real-data checkpoint inference was performed in this review. A frozen reserved-split evaluation is prepared separately; see `TEST_PROTOCOL.md`. The reserved evaluation subsequently completed on FEP; see `RESERVED_TEST_RESULTS.md`. No new Large ensemble, external dataset test, or quantum-hardware experiment has been performed here.
