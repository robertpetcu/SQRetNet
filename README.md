# SQRetNet

**Spatial quantum–classical deep learning for ordinal diabetic retinopathy grading**

A research implementation of a hybrid retinal image classifier using HRNet and DINOv2 vision transformers, a differentiable four-qubit statevector simulator and parameter-matched trigonometric controls. The project investigates when regional quantum-inspired feature transformations help or hurt generalization, rather than assuming a quantum advantage.

![Python](https://img.shields.io/badge/Python-3.12-3776AB) ![PyTorch](https://img.shields.io/badge/PyTorch-BF16-EE4C2C) ![Research](https://img.shields.io/badge/Experiments-152-555555) ![HPC](https://img.shields.io/badge/HPC-NVIDIA%20A100-555555)

## Results at a glance

| Reserved-split result | QWK ↑ | Macro F1 ↑ | Accuracy ↑ |
|---|---:|---:|---:|
| HRNet global baseline | 0.7422 | 0.4710 | 73.7% |
| DINOv2 Large + VQC (primary model) | 0.7928 | 0.5248 | 76.3% |
| DINOv2 Large + Trig (matched primary control) | 0.8168 | 0.5362 | 77.4% |
| DINOv2 Large + Trig + TTA8 | **0.8320** | 0.5300 | 78.0% |
| DINOv2 Large + linear-encoding VQC | 0.8075 | 0.5569 | 76.8% |
| DINOv2 Large + Focal/RPS VQC, epoch 20 | 0.7873 | **0.5651** | **80.1%** |

Results are from a fixed, group-disjoint reserved split of 1,000 images. Bold values are descriptive maxima across the evaluated candidates, **not** a single model's combined performance or a new selection rule. QWK = quadratic weighted kappa; TTA8 = eight rotations/reflections with probability averaging.

The predeclared primary comparison (native Large VQC minus native Large Trig) produced ΔQWK = −0.0240, paired group-bootstrap 95% CI [−0.0521, +0.0012]. The comparison does not establish a general VQC advantage. The original Stage-1 history of reserved-split use is unresolved; this is not external validation or evidence of clinical readiness.

[Full test results and confidence intervals](docs/RESERVED_TEST_RESULTS.md) · [Validation study](docs/VALIDATION_SUMMARY.md) · [Frozen evaluation protocol](docs/TEST_PROTOCOL.md)

## Architecture

The diagram shows the standard DINOv2 Large CORAL configuration (not the FullDim or linear-encoding variants).

```mermaid
flowchart TD
    A[RGB retinal image and FOV mask] --> B[DINOv2 ViT-L/14 at 448 x 448]
    B --> C[Patch grid 32 x 32 x 1024]
    C --> D[Learned 1x1 projection to 270 channels]
    D --> E[Masked global average pooling]
    D --> F[Masked multiscale regional pooling: 2, 4, 8]
    E --> G[270 global features]
    F --> H[84 regions: project each to 4 angles]
    H --> I[Shared 4-qubit VQC or matched Trig control]
    I --> J[16 probability features per region]
    J --> K[Attention and max pooling across regions and scale aggregation]
    K --> L[32 regional features]
    G --> M[Global and regional feature fusion]
    L --> M
    M --> N[CORAL ordinal head]
    N --> O[Five severity grades]
```

The VQC is simulated in PyTorch using complex-valued statevectors, RX/RY rotations and CNOT permutations. The matched classical control uses a learned 4×4 mixing matrix and products of trigonometric probabilities. Both transformations have 16 trainable parameters in their standard two-layer matched configuration. No quantum hardware or quantum speedup is claimed.

## Engineering and research scope

- **152 completed modern training runs** (155 Stage-2 runs including three earlier models), with experiment registries, reproducible configurations and aggregate results.
- Full fine-tuning of HRNet and DINOv2 Small/Large, mixed precision, AdamW, EMA, and group-aware data splitting.
- Mask-aware preprocessing, multiscale regional pooling, attention, auxiliary supervision, dropout and controlled architectural ablations.
- Cross-entropy and ordinal objectives including CORAL, CORN, MSE and Focal/RPS; gradient and encoding-saturation diagnostics.
- Paired group-bootstrap analysis with 10,000 resamples; frozen inference-only evaluation with checkpoint validation and TTA.
- Experiments executed with NVIDIA A100 GPUs and Slurm-managed HPC resources; standalone Linux launchers are provided here without cluster account configuration.

## Main findings

1. DINOv2 backbones improved QWK over the initial HRNet baseline in the studied configurations. Backbone size, pretraining and training settings were not fully isolated.
2. The relative performance of VQC and matched classical transforms depended on architecture; the primary comparison did not establish superiority.
3. Expanding the adapter from 270 to 1024 channels degraded performance in the tested configurations.
4. Focal/RPS exhibited overfitting in the Large model. The predeclared epoch-20 snapshot outperformed its epoch-40 counterpart on the reserved split, including a 5.2 percentage-point accuracy gain.

## Quick start (synthetic, no medical data required)

Use Python 3.12 and a compatible PyTorch/torchvision installation. From the repository root in Bash:

```bash
python -m venv .venv
source .venv/bin/activate
# Install a hardware-appropriate torch/torchvision pair first.
python -m pip install -r requirements.txt
python -m src.stage2.check_final --device cpu --stub-backbone
```

The synthetic check exercises model structure, not real-data inference. Full training and evaluation require separately authorized data, original split files and appropriate pretrained weights/checkpoints. The archived full Large runs used batch size 16 and roughly 22 GiB of GPU memory. See [reproduction guide](docs/REPRODUCTION.md) and [portability notes](docs/PORTABILITY.md).

## Repository structure

```text
src/                  Image analysis, preprocessing and initial CNN models
src/stage2/           Model families, losses, training, inference and audits
cluster/              Experiment registries and standalone Linux launchers
docs/                 Aggregate results, methods, provenance and tests
requirements.txt      Python dependencies (not a fully locked environment)
```

## Data, limitations and attribution

No retinal images, patient records, individual predictions, dataset split arrays, pretrained weights or trained checkpoints are distributed here. Access to the original dataset and artifacts is governed separately by their applicable permissions. This project is research software, not a medical device or clinical decision-support system.

Most modern runs use one fold and seed; bootstrap intervals are conditional on fitted models and unadjusted for multiple comparisons. No external cohort or real quantum hardware was evaluated. See the [statistical report](docs/RESERVED_TEST_RESULTS.md) for additional limitations.

The code uses third-party libraries and published model/loss concepts. See [third-party acknowledgements](docs/THIRD_PARTY.md). No open-source license is assigned to this repository pending verification of course and source-code redistribution rights. Third-party components retain their original terms.
