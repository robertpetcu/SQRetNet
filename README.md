# SQRetNet

Experimental hybrid classical/variational-quantum architecture for ordinal diabetic retinopathy grading (five classes). This repository preserves the research implementation, including HRNet and DINOv2 backbones, global/regional pooling, a simulated variational quantum circuit (VQC), and matched trigonometric controls. No quantum speedup or clinical validation is claimed.

## Layout

- `src/`: initial image analysis, preprocessing and CNN experiments.
- `src/stage2/`: grouped CV, model families, losses, training, validation audits, bootstrap and synthetic checks.
- `cluster/*.tsv`: original experiment registries, retained at their original paths.
- `cluster/run_*.sh`: standalone Linux launchers using an activated Python environment, no Slurm required.
- `docs/PORTABILITY.md`: provenance, environment and limitations.

## Setup

Use Python 3.12. Install a compatible PyTorch/torchvision build for your CPU/GPU, then install the remaining dependencies.

```bash
python -m venv .venv
source .venv/bin/activate
# Install the hardware-appropriate torch/torchvision pair first.
python -m pip install -r requirements.txt
python -m src.stage2.check_final --device cpu --stub-backbone
```

The synthetic check is not a real-data training run. See the portability notes for the original environment. DINO requires 448×448 input and verified pretrained safetensors. Put the original files `dinov2_vits14.safetensors` and `dinov2_vitl14.safetensors` in a directory of your choice and set `SQRET_WEIGHTS_DIR` to that directory. The loader verifies their SHA-256 against the original code. HRNet pretraining uses timm.

Restore the authorized dataset at `sl2026-retina-set-c/` and the original grouped split at `outputs/stage2/cv_splits.npz` from the research archive. Preserve `labels.csv` byte-for-byte; do not generate a different split when reproducing reported results. Restore stage-1 `outputs/splits.npz` separately if needed. No dataset or weights are distributed here.

## Training and validation

From the repository root with the Python environment activated:

```bash
bash cluster/run_large.sh C_large40_vqc
bash cluster/run_large.sh C_large40_trig
# Optional follow-up; automatically discards resume state at successful completion:
bash cluster/run_large_followup.sh C_large40_linear_vqc
```

These are full historical experiment configurations, not commands required for archival. They require a suitable GPU and substantial storage. The original Large runs used batch 16 and roughly 22 GiB GPU memory. Full checkpoints require about 4.6 GiB per run plus temporary save space. For HRNet and other presets consult the TSV registry and `python -m src.stage2.train --help`. The launchers refuse to overwrite existing runs. Use `resume` only with a compatible full checkpoint, not an EMA-only checkpoint.

Restore matching output directories and original split before validation audits; the output path must not already exist:

```bash
python -m src.stage2.audit_large --output outputs/stage2/recheck_large
python -m src.stage2.audit_large_followup --output outputs/stage2/recheck_large_followup
```

Audits are validation-only and require original predictions and applicable checkpoints. They compare grouped paired bootstrap resamples, not independent training seeds. Do not tune on the held-out test set.

## Reported final validation results (fold 0, seed 42)

| DINOv2 Large variant | QWK | Macro F1 | Accuracy | AUC 0–1 |
|---|---:|---:|---:|---:|
| VQC CORAL | 0.827949 | 0.571261 | 0.781667 | 0.712988 |
| Trig CORAL | 0.818292 | 0.556513 | 0.765556 | 0.732325 |
| Linear VQC | 0.817066 | 0.588905 | 0.778333 | 0.692808 |
| FullDim VQC | 0.807626 | 0.514109 | 0.753889 | 0.667973 |
| Linear Trig | 0.798737 | 0.552609 | 0.765556 | 0.688255 |
| Focal/RPS VQC | 0.777666 | 0.601975 | 0.771111 | 0.720696 |
| FullDim Trig | 0.762485 | 0.490284 | 0.729444 | 0.578726 |

All 155 Stage-2 saved prediction sets (152 modern plus three earlier runs) were independently checked against the original validation indices and metrics. The latest Large audits report all seven runs, with no GPU errors. Baseline VQC–Trig QWK difference +0.009657 (95% group-bootstrap CI [−0.006031, 0.026326]); Linear +0.018328 [0.000459, 0.035864]; FullDim +0.045142 [0.025059, 0.066851]. These intervals are exploratory, unadjusted, and conditional on a single seed and validation fold. FullDim degrades both models relative to their respective 270-channel baselines. No quantum advantage is claimed. Focal/RPS shows clear overfitting from epoch 20 to 40; the historical snapshot was subsequently verified and evaluated (see below). See `docs/VALIDATION_SUMMARY.md`, `docs/validation_runs.csv`, and the Large audit/contrast CSVs for the complete aggregate validation record.

## Final reserved-split evaluation (completed 2026-12-01)

The frozen evaluation completed on FEP (13 checkpoints, 15 inference evaluations including two TTA8 passes). All 15 sets of predictions reproduce their archived summary metrics and original reserved indices in an independent offline check. The frozen primary comparison, native Large VQC minus native Large Trig, gives ΔQWK −0.024035 (95% paired group-bootstrap CI [−0.052055, +0.001228]); no difference is established. The best observed test QWK is 0.832018 (Large Trig TTA8); the predeclared Focal/RPS ep20 snapshot has the highest observed macro F1 (0.565093) and accuracy (0.801). These descriptive maxima do not change the frozen primary model or endpoint. FullDim favors VQC relative to its matched control but degrades absolute QWK relative to the standard configurations; Linear has a positive QWK difference with a test CI containing zero. No general quantum advantage is supported.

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

See [the full aggregate report](docs/RESERVED_TEST_RESULTS.md) and [the frozen protocol](docs/TEST_PROTOCOL.md). Prior Stage-1 use of the group-disjoint reserved split remains unresolved. The confidence intervals are unadjusted and conditional on fitted models; there is no external validation. No training or test-driven tuning is needed. The inference-only evaluator is preserved for reproducibility (`python -m src.stage2.evaluate_reserved --help`). No license is assigned pending course, code and dataset permissions. Never upload datasets or individual medical predictions with the repository.
