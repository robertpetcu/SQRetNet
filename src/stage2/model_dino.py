"""DINOv2 patch-token backbone with the exact 270-channel SQRetNet interface."""
import hashlib
import os
from pathlib import Path
import torch
from torch import nn

MODEL_NAME = 'vit_small_patch14_dinov2.lvd142m'
WEIGHTS_SHA256 = '04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081'


DINO_CONFIGS = {
    'dinov2_vits14': (MODEL_NAME, WEIGHTS_SHA256, 'dinov2_vits14.safetensors', 384),
    'dinov2_vitl14': ('vit_large_patch14_dinov2.lvd142m',
        '0424a5d1b515278cba3c6640ccbeaacc41de59d3a93df0dd5e494285eea2b355',
        'dinov2_vitl14.safetensors', 1024),
}

DINO_CONFIGS['dinov2_vitl14_full'] = DINO_CONFIGS['dinov2_vitl14']

def backbone_info(variant: str) -> tuple[str, str, str, int]:
    return DINO_CONFIGS[variant]


def verify_checkpoint(path: Path, expected: str) -> None:
    # Stream the hash instead of allocating 1.22 GB of host RAM.
    with path.open('rb') as f:
        actual = hashlib.file_digest(f, 'sha256').hexdigest()
    if actual != expected:
        raise ValueError(f'DINO checkpoint SHA256 mismatch: {path}')


class DINOBackbone(nn.Module):
    def __init__(self, pretrained: bool = True, variant: str = 'dinov2_vits14') -> None:
        super().__init__()
        import timm
        model_name, sha, filename, channels = backbone_info(variant)
        self.channels = channels
        local = Path(os.environ.get('SQRET_WEIGHTS_DIR', str(Path.home() / 'sqret_env'))).expanduser() / filename
        kwargs = {}
        if pretrained:
            if not local.is_file():
                raise FileNotFoundError(f'Download the verified DINOv2 checkpoint to {local}')
            verify_checkpoint(local, sha)
            kwargs['pretrained_cfg_overlay'] = {'file': str(local)}
        self.encoder = timm.create_model(model_name, pretrained=pretrained,
                                         img_size=448, num_classes=0, **kwargs)
        if self.encoder.num_features != channels:
            raise RuntimeError(f'Expected {channels} features for {variant}')
        self.output_channels = channels if variant == 'dinov2_vitl14_full' else 270
        self.adapter = nn.Conv2d(channels, self.output_channels, 1, bias=False)
        nn.init.xavier_uniform_(self.adapter.weight)
        # Explicitly record the checkpoint and native token grid.
        self.model_name = model_name

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or tuple(x.shape[1:]) != (3, 448, 448):
            raise ValueError('DINO requires RGB input [B,3,448,448]')
        tokens = self.encoder.forward_features(x)
        tokens = tokens[:, self.encoder.num_prefix_tokens:, :]
        if tuple(tokens.shape[1:]) != (1024, self.channels):
            raise RuntimeError(f'Unexpected DINO patch tokens {tuple(tokens.shape)}')
        return self.adapter(tokens.transpose(1, 2).reshape(len(x), self.channels, 32, 32))
