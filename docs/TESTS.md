# Packaging checks

- Python compilation: PASS.
- Bash syntax checks: PASS.
- `python -m src.stage2.check_final --device cpu --stub-backbone`: 22 PASS.
- `python -m src.stage2.check_night --device cpu --stub-backbone`: 48 PASS.
- `python -m cluster.synthetic_integration_test`: 8 PASS with mocked dataset/backbone/EMA.

Environment: PyTorch 2.10.0+cpu, torchvision 0.25.0+cpu; timm unavailable in this test environment. These are synthetic checks only, not real DINO checkpoint restore, actual GPU execution, validation audit reproduction, or held-out test evaluation.

## Reserved evaluator (2026-12-01)

- Python syntax: PASS.
- Synthetic grouped bootstrap (256 resamples, known perfect vs incorrect decisions): PASS.
- Synthetic CPU native/TTA integration with stub dataset and CORAL model: PASS.
- Real CUDA checkpoint restore and reserved evaluation: subsequently completed on FEP (job 312726), preflight passed. Offline release verification: 15/15 sets reproduce QWK, F1, accuracy, AUC, recall and confusion matrices; original split indices/labels and SHA-256 verified. No fresh GPU inference or bootstrap rerun in the packaging environment.
