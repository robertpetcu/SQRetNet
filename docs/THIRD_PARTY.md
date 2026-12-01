# Third-party acknowledgements and rights

This research code imports external packages rather than bundling their installations. This list identifies important upstream software and scientific methods; it is not a legal clearance or a complete dependency-license inventory.

- [PyTorch](https://github.com/pytorch/pytorch) and [torchvision](https://github.com/pytorch/vision): tensor computation, neural networks and image transforms.
- [timm / PyTorch Image Models](https://github.com/huggingface/pytorch-image-models): pretrained HRNet and DINOv2 model interfaces (upstream code: Apache-2.0).
- [DINOv2](https://github.com/facebookresearch/dinov2): self-supervised vision-transformer backbone (upstream code and weights: Apache-2.0; this repository distributes neither upstream weights nor fine-tuned checkpoints).
- NumPy, pandas, scikit-learn, OpenCV, Pillow, Matplotlib, and safetensors: supporting data, image, statistics and serialization libraries. Their licenses apply to their respective packages.

## Scientific background

- Oquab et al., *DINOv2: Learning Robust Visual Features without Supervision* ([paper](https://arxiv.org/abs/2304.07193)).
- Wang et al., *Deep High-Resolution Representation Learning for Visual Recognition* ([paper](https://arxiv.org/abs/1908.07919)).
- Cao, Mirjalili and Raschka, *Rank Consistent Ordinal Regression for Neural Networks with Application to Age Estimation* ([paper](https://arxiv.org/abs/1901.07884)).
- Shi, Cao and Raschka, *Deep Neural Networks for Rank-Consistent Ordinal Regression Based on Conditional Probabilities* ([paper](https://arxiv.org/abs/2111.08851)).
- Lin et al., *Focal Loss for Dense Object Detection* ([paper](https://arxiv.org/abs/1708.02002)).

These references acknowledge scientific concepts used in the experiments; they do not imply that the authors endorse this project or that its source is a verbatim copy of their implementations. Any copied or adapted code from additional sources must be identified, with its applicable license notices retained, before distribution. Verify any course-provided starter code and restrictions independently.

No medical dataset, patient-level output, or model weights are licensed or redistributed by this repository. A license for this project's own source code may only be added by the rights holders after clearance.
