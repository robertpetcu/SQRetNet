# Frozen reserved-split evaluation (prepared before inference on 2026-12-01)

**Execution status:** completed on FEP, job 312726. The original protocol below is retained as a historical specification; see `RESERVED_TEST_RESULTS.md` for the results.

Primary endpoint: native QWK difference between final-EMA `C_large40_vqc` and `C_large40_trig`. Both selected using validation only, with identical original split/fold/seed. Secondary: macro F1, accuracy, AUC grades 0 vs 1, class recall, confusion matrix, paired group-bootstrap confidence intervals. Fixed reference set: HRNet global20, matched HRNet MultiAttReg05, matched DINO Small, all seven Large final checkpoints. Fixed TTA8 for both Large CORAL baseline models only, with the original audit decoder. Optional **predeclared** Focal/RPS epoch-20 snapshot as a secondary historical candidate, only if supplied and its original validation metrics reproduce exactly. This is not a matched comparison to a Trig model with the same loss. No calibration or ensemble weights are learned on the reserved split; no selection after viewing test results. No refit on 9,000 development samples: existing fold-0 models were trained on 7,200 samples, so this evaluates the archived trained models, not a fully refit model.

The evaluator verifies the split and label hashes, run fold/seed/config, checkpoint hashes and strict EMA state loading, and reproduces all selected validation decisions (snapshot: epoch-20 aggregate metrics) before any test inference. Any discrepancy aborts. Each selected model is evaluated on the fixed 1,000 reserved indices. Individual and paired percentile 95% CIs use 10,000 paired group resamplings (seed 2026). Intervals are unadjusted and conditional on fitted models. Native and TTA AUC use their original distinct ranking-score conventions. The script writes the frozen protocol, preflight log, individual predictions and metrics, summary and bootstrap tables, and status. Treat an incomplete run as incomplete, and retain errors; do not choose a different model after seeing the reserved results.

The original Stage-2 split is inherited from Stage 1. Its historical use by Stage 1 is unresolved. The result must be labeled reserved-split evaluation, with that limitation, unless prior-use provenance is independently confirmed. Do not describe this as an external or pristine test.

Run from the root of the restored project in the original CUDA/BF16 environment. The output directory must not exist. The script makes no changes to checkpoints or source data.

```bash
python -m src.stage2.evaluate_reserved \
  --output outputs/stage2/reserved_test_frozen \
  --snapshot /path/to/verified/sqret_focal_snapshot.pt \
  --confirm-fixed-protocol
```

Omit `--snapshot` only if the optional historical checkpoint is not available or fails its validation-only check, before any reserved-split inference. Do not override the guard if a required checkpoint fails. For exact validation reproduction use the original FEP environment and configured batch sizes. The code was syntax-checked, the bootstrap tested on synthetic groups, and native/TTA inference paths exercised with a synthetic CPU model and dataset. Real CUDA inference with archived weights was subsequently completed on FEP, including all preflight checks. The local synthetic test environment did not rerun real inference.
