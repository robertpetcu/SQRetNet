# Reproduction guide

## Layout

- `src/`: initial image analysis, preprocessing and CNN experiments.
- `src/stage2/`: grouped CV, model families, losses, training, validation audits, bootstrap and synthetic checks.
- `cluster/*.tsv`: original experiment registries, retained at their original paths.
- `cluster/run_*.sh`: standalone Linux launchers using an activated Python environment, no Slurm required.
- [Portability](PORTABILITY.md): provenance, environment and limitations.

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


For the reserved-split evaluation, see [the frozen protocol](TEST_PROTOCOL.md).
