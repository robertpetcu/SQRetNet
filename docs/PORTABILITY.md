# Portability and provenance

Source: `sqretnet_source_final.zip` (December 1, 2026). All original Python sources except the two infrastructure benchmarks are retained. The source layout and the four experiment TSV registries are retained, including the `cluster/` path required by audits. Slurm submissions, historical patch files, duplicate backups and FEP benchmarks belong in the research archive, not this repository.

Changes: `model_dino.py` accepts `SQRET_WEIGHTS_DIR` (original default retained); three experiment runners accept `SQRET_DATA`, `SQRET_SPLITS`, `SQRET_WORKERS`; the follow-up runner no longer enforces the FEP home quota. It still compacts the completed checkpoint automatically, discarding raw weights and optimizer state. Do not execute it if full resume state is required. No model math or state-dict keys were changed.

Recorded FEP environment: Python 3.12.16, PyTorch 2.15.0+cu132, torchvision 0.29.2+cu132, timm 1.0.31, cuDNN 9.26, A100. These are historical recorded versions, not a fresh environment lock. Recover the exact pip freeze from FEP before retirement. The requirements file lists imported dependencies, not an exact tested environment. Different PyTorch/CUDA versions can change predictions and cause the strict audit agreement checks to fail.

Original research history (README V9/V10 and logs), dataset, split files, checkpoints and predictions should be kept separately, subject to licensing. Do not publish patient-level data or course material without permission.

Known limitations: audit entry points use the original relative dataset/output paths; training launchers assume Linux/Bash, awk and flock. Stage-1 evaluate.py is not a DINO/SQRetNet stage-2 test evaluator. Stage-2 audits evaluate validation only. The separate frozen reserved-split evaluator subsequently completed on FEP, job 312726; see `RESERVED_TEST_RESULTS.md`. Earlier Stage-1 use of this split remains unresolved.
