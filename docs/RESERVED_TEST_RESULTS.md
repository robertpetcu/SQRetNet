# Final reserved-split evaluation — 2026-12-01

## Scope and integrity

FEP job 312726 produced `preflight: passed`, `test: completed`. The original frozen evaluation included 13 checkpoints (including the predeclared historical Focal/RPS epoch-20 snapshot) and two fixed TTA8 passes: 15 prediction sets, 45 marginal intervals and 30 paired contrasts. The snapshot's four validation metrics exactly match the original epoch-20 history. No additional training or post-test selection was performed in this review.

Offline verification: the evaluation ZIP passes CRC; SHA-256 of the original labels and grouped split matches the frozen protocol. All 15 prediction sets use exactly the same 1,000 reserved indices and labels; all four summary metrics, class recalls and confusion matrices were independently recalculated and match the archived metrics. The reserved cohort comprises 857 distinct groups, with class counts [700, 80, 150, 35, 35]; none of these groups occurs in the development split. The FEP preflight documents real checkpoint execution; this offline review did not rerun GPU inference or regenerate the bootstrap intervals. The raw protocol, prediction arrays, and individual records are retained in the private research archive, not in this repository.

Split SHA-256: `d41cc01a2a0017801d00a35587542611291b6e48d324ac08602b15e35158a8e1`.
Labels SHA-256: `b049eef386013814554a1b1f04581458a23e31e38b4469bd95bb0a8f1f80eb79`.

## Aggregate results

| Model | Mode | Epoch | QWK | Macro F1 | Accuracy | AUC 0–1 |
|---|---|---:|---:|---:|---:|---:|
| DINO Large Trig | tta8 | 40 | 0.832018 | 0.529951 | 0.780000 | 0.771625 |
| DINO Large Trig | native | 40 | 0.816804 | 0.536207 | 0.774000 | 0.763446 |
| DINO Large Linear VQC | native | 40 | 0.807532 | 0.556938 | 0.768000 | 0.781714 |
| DINO Small Trig | native | 30 | 0.795515 | 0.500272 | 0.759000 | 0.696036 |
| DINO Large VQC | tta8 | 40 | 0.793962 | 0.516109 | 0.771000 | 0.720911 |
| DINO Large VQC | native | 40 | 0.792768 | 0.524781 | 0.763000 | 0.726268 |
| DINO Small VQC | native | 30 | 0.787630 | 0.496929 | 0.742000 | 0.690411 |
| DINO Large Focal/RPS VQC (ep20) | native | 20 | 0.787305 | 0.565093 | 0.801000 | 0.721143 |
| DINO Large Linear Trig | native | 40 | 0.786017 | 0.562940 | 0.767000 | 0.748536 |
| DINO Large FullDim VQC | native | 40 | 0.753873 | 0.479249 | 0.745000 | 0.672732 |
| HRNet MultiAtt VQC | native | 30 | 0.749487 | 0.461314 | 0.737000 | 0.691821 |
| DINO Large Focal/RPS VQC (ep40) | native | 40 | 0.747893 | 0.528409 | 0.749000 | 0.730554 |
| HRNet MultiAtt Trig | native | 30 | 0.742631 | 0.471593 | 0.733000 | 0.695375 |
| HRNet Global | native | 20 | 0.742179 | 0.470960 | 0.737000 | 0.704143 |
| DINO Large FullDim Trig | native | 40 | 0.706626 | 0.436581 | 0.705000 | 0.592286 |

Accuracy is a fraction. AUC is restricted to grades 0 and 1, not a screening AUC over all DR classes; native and TTA use their original distinct score conventions. The best observed test QWK is Large Trig TTA8 (0.832018; marginal 95% CI [0.795288, 0.863274]). The predeclared historical Focal/RPS ep20 has the best observed accuracy (0.801; CI [0.774619, 0.827061]) and macro F1 (0.565093; CI [0.507419, 0.614484]). These are descriptive maxima among the fixed candidates, not a new selection rule or new primary model.

## Primary endpoint and secondary contrasts

The frozen primary comparison is native Large VQC minus native Large Trig in QWK: −0.024035, 95% paired group-bootstrap CI [−0.052055, +0.001228]. The interval contains zero; it does not establish a difference or equivalence. FullDim VQC outperforms its matched Trig control on all three paired endpoints (individual unadjusted intervals exclude zero), but both have lower observed QWK than their own standard 270-channel variants. Linear VQC has a positive QWK difference on both validation and test; the test interval includes zero. The TTA8 pair favors Trig in QWK with an unadjusted interval excluding zero. No general quantum advantage is supported.

The Focal/RPS ep20 versus ep40 comparison gives ΔQWK +0.039411 [0.002325, 0.078299], Δaccuracy +0.052000 [0.030090, 0.074701], and Δmacro F1 +0.036684 [−0.009038, 0.083733]. The first two intervals exclude zero individually; F1 does not. This supports the validation-based overfitting diagnosis for these checkpoints, not a universally optimal stopping epoch.

| Model − control | Metric | Difference | 95% CI |
|---|---|---:|---|
| C_large40_vqc − C_large40_trig | qwk | -0.024035 | [-0.052055, +0.001228] |
| C_large40_vqc − C_large40_trig | macro_f1 | -0.011426 | [-0.057789, +0.035397] |
| C_large40_vqc − C_large40_trig | accuracy | -0.011000 | [-0.030785, +0.008947] |
| C_large40_linear_vqc − C_large40_linear_trig | qwk | +0.021515 | [-0.002156, +0.046905] |
| C_large40_linear_vqc − C_large40_linear_trig | macro_f1 | -0.006001 | [-0.057037, +0.044215] |
| C_large40_linear_vqc − C_large40_linear_trig | accuracy | +0.001000 | [-0.021257, +0.022955] |
| C_large40_full_vqc − C_large40_full_trig | qwk | +0.047247 | [+0.023523, +0.073151] |
| C_large40_full_vqc − C_large40_full_trig | macro_f1 | +0.042668 | [+0.005334, +0.079760] |
| C_large40_full_vqc − C_large40_full_trig | accuracy | +0.040000 | [+0.019019, +0.061000] |
| C_final_dino_vqc − C_final_dino_trig | qwk | -0.007885 | [-0.031496, +0.014861] |
| C_final_dino_vqc − C_final_dino_trig | macro_f1 | -0.003343 | [-0.041709, +0.034892] |
| C_final_dino_vqc − C_final_dino_trig | accuracy | -0.017000 | [-0.035533, +0.001988] |
| C_n30_multiattreg05_vqc − C_n30_multiattreg05_trig | qwk | +0.006856 | [-0.014412, +0.028316] |
| C_n30_multiattreg05_vqc − C_n30_multiattreg05_trig | macro_f1 | -0.010279 | [-0.048775, +0.030383] |
| C_n30_multiattreg05_vqc − C_n30_multiattreg05_trig | accuracy | +0.004000 | [-0.013699, +0.021739] |
| C_large40_vqc:tta8 − C_large40_trig:tta8 | qwk | -0.038056 | [-0.066161, -0.014416] |
| C_large40_vqc:tta8 − C_large40_trig:tta8 | macro_f1 | -0.013842 | [-0.061712, +0.032462] |
| C_large40_vqc:tta8 − C_large40_trig:tta8 | accuracy | -0.009000 | [-0.028001, +0.009911] |
| C_large40_vqc − C_final_dino_vqc | qwk | +0.005139 | [-0.019426, +0.027893] |
| C_large40_vqc − C_final_dino_vqc | macro_f1 | +0.027852 | [-0.014943, +0.072072] |
| C_large40_vqc − C_final_dino_vqc | accuracy | +0.021000 | [+0.000000, +0.041457] |
| C_large40_trig − C_final_dino_trig | qwk | +0.021289 | [-0.001833, +0.046082] |
| C_large40_trig − C_final_dino_trig | macro_f1 | +0.035935 | [-0.006744, +0.078381] |
| C_large40_trig − C_final_dino_trig | accuracy | +0.015000 | [-0.005941, +0.035319] |
| C_large40_focalrps_vqc − C_large40_vqc | qwk | -0.044875 | [-0.079176, -0.011517] |
| C_large40_focalrps_vqc − C_large40_vqc | macro_f1 | +0.003628 | [-0.057329, +0.061032] |
| C_large40_focalrps_vqc − C_large40_vqc | accuracy | -0.014000 | [-0.038654, +0.011067] |
| C_large40_focalrps_vqc_ep20 − C_large40_focalrps_vqc | qwk | +0.039411 | [+0.002325, +0.078299] |
| C_large40_focalrps_vqc_ep20 − C_large40_focalrps_vqc | macro_f1 | +0.036684 | [-0.009038, +0.083733] |
| C_large40_focalrps_vqc_ep20 − C_large40_focalrps_vqc | accuracy | +0.052000 | [+0.030090, +0.074701] |

## Limitations

All confidence intervals are percentile intervals from 10,000 paired group resamplings (seed 2026) reported by the FEP evaluator. They are unadjusted for multiplicity, conditional on fitted models, and do not capture optimization-seed variance. DINO runs mostly use the same validation fold and seed. Backbone comparisons also differ in pretraining, batch size and training duration. The reserved Stage-2 split is group-disjoint, but earlier Stage-1 use of the same split cannot be ruled out. No pristine external test, clinical validation, real quantum hardware execution, quantum speedup, or general quantum superiority is claimed. The main validation-selected model and frozen primary endpoint remain unchanged; no test-based calibration, ensemble selection, refitting or retraining is proposed. Mild (grade 1) recall remains poor: at most 25% among the 15 evaluations. The epoch-20 Focal/RPS accuracy leader has grade-1 recall 10%, showing why accuracy alone is insufficient in this imbalanced cohort.

Aggregate CSVs: `reserved_test_summary.csv`, `reserved_test_intervals.csv`, `reserved_test_contrasts.csv`, `reserved_test_class_metrics.csv`, `reserved_test_confusion.csv`. Raw evaluator results: `sqretnet_test_final.zip` (private archive).
