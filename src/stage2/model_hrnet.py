"""Native HRNet branches, not the expanded classification-head features."""
import torch
from torch import nn
from torch.nn import functional as F

MODEL_NAME = 'hrnet_w18_small_v2.gluon_in1k'
CHANNELS = (18, 36, 72, 144)


class HRNetBackbone(nn.Module):
    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        import timm
        self.encoder = timm.create_model(MODEL_NAME, pretrained=pretrained,
                                         features_only=True, feature_location='',
                                         out_indices=(1, 2, 3, 4))
        actual = tuple(self.encoder.feature_info.channels())
        if actual != CHANNELS:
            raise RuntimeError(f'Expected native branches {CHANNELS}, got {actual}')

    def branches(self, x: torch.Tensor) -> list[torch.Tensor]:
        if x.ndim != 4 or x.shape[1] != 3 or any(s % 32 for s in x.shape[-2:]):
            raise ValueError('Expected NCHW RGB with H and W divisible by 32')
        outputs = list(self.encoder(x))
        expected = [(x.shape[0], c, x.shape[-2] // stride, x.shape[-1] // stride)
                    for c, stride in zip(CHANNELS, (4, 8, 16, 32))]
        if [tuple(t.shape) for t in outputs] != expected:
            raise RuntimeError(f'Unexpected shapes: {[tuple(t.shape) for t in outputs]}')
        return outputs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fuse_branches(self.branches(x))


def fuse_branches(branches: list[torch.Tensor]) -> torch.Tensor:
    size = branches[0].shape[-2:]
    return torch.cat([branches[0], *[F.interpolate(b, size=size, mode='bilinear',
                       align_corners=False) for b in branches[1:]]], dim=1)


def masked_global_pool(fused: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """FOV-weighted mean; empty masks yield a zero vector, not NaN."""
    if mask.ndim != 4 or mask.shape[:2] != (fused.shape[0], 1):
        raise ValueError('Expected FOV mask [B, 1, H, W]')
    # FP32 accumulation avoids overflow under mixed precision.
    w = F.interpolate(mask.to(device=fused.device, dtype=torch.float32),
                      size=fused.shape[-2:], mode='area')
    return (fused.float() * w).sum((-2, -1)) / w.sum((-2, -1)).clamp_min(1e-6)


class HRNetClassifier(nn.Module):
    """Initial classical baseline on the same fused representation as later heads."""
    def __init__(self, pretrained: bool = True, num_classes: int = 5,
                 head_norm: str = "none") -> None:
        super().__init__()
        self.backbone = HRNetBackbone(pretrained)
        if head_norm not in ('none', 'layer'):
            raise ValueError(f'Unknown head normalization: {head_norm}')
        self.head_norm = nn.LayerNorm(sum(CHANNELS)) if head_norm == 'layer' else nn.Identity()
        self.classifier = nn.Linear(sum(CHANNELS), num_classes)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.head_norm(masked_global_pool(self.backbone(x), mask)))
