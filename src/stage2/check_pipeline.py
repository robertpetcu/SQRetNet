"""Smoke test on real development images; no training and no test access."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .dataset import (IMAGENET_MEAN, IMAGENET_STD, PairedTransform, RetinaDataset,
                      augment_geometry)
from .model_hrnet import MODEL_NAME, HRNetClassifier, fuse_branches, masked_global_pool


def check_pretrained(model: HRNetClassifier) -> None:
    """Compare every encoder state tensor with the full pretrained model."""
    import timm
    full = timm.create_model(MODEL_NAME, pretrained=True).cpu().eval()
    reference = full.state_dict()
    encoder = model.backbone.encoder.state_dict()
    missing = [k for k in encoder if k not in reference]
    different = [k for k in encoder if k in reference and
                 not torch.equal(encoder[k].cpu(), reference[k].cpu())]
    if missing or different:
        raise RuntimeError(f'Pretrained encoder mismatch: missing={missing[:10]}, '
                           f'different={different[:10]}')
    print(f'Pretrained weights OK: {len(encoder)} encoder state tensors match full model')


def check_geometry(size: int) -> None:
    """Check paired geometry before masking can hide an alignment bug."""
    rgb = np.zeros((size, size, 3), dtype=np.uint8)
    rgb[size//6:size//3, size//4:size//2] = 180
    rgb[size//2:3*size//4, 2*size//3:5*size//6] = 220
    mask = Image.fromarray((rgb.max(axis=2) > 8).astype(np.uint8)*255)
    with torch.random.fork_rng(devices=[]):
        for seed in range(8):
            torch.manual_seed(seed)
            img, m = augment_geometry(Image.fromarray(rgb), mask, 15.0)
            fg = np.asarray(img).max(axis=2) > 8
            valid = np.asarray(m) > 0
            mismatch = np.mean(fg != valid)
            if mismatch >= 0.005:
                raise RuntimeError(f'Paired geometry mismatch: {mismatch:.4%}')
    print('Paired geometry OK (8 synthetic augmentations before masking)')


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path('sl2026-retina-set-c'))
    p.add_argument('--splits', type=Path, default=Path('outputs/stage2/cv_splits.npz'))
    p.add_argument('--size', type=int, choices=(384, 448), default=448)
    p.add_argument('--batch-size', type=int, default=2)
    p.add_argument('--fold', type=int, choices=range(5), default=0)
    p.add_argument('--clahe', action='store_true')
    p.add_argument('--train-aug', action='store_true')
    p.add_argument('--jitter', type=float, default=0.2)
    p.add_argument('--random-init', action='store_true', help='No pretrained download; shape test only')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = p.parse_args()
    torch.manual_seed(42)
    with np.load(a.splits, allow_pickle=False) as splits:
        if str(splits['labels_sha256'].item()) != hashlib.sha256((a.root / 'labels.csv').read_bytes()).hexdigest():
            raise ValueError('labels.csv changed since CV split creation')
        indices = splits[f'train_{a.fold}'].copy()
    if a.train_aug:
        check_geometry(a.size)
    ds = RetinaDataset(a.root, indices, PairedTransform(size=a.size, clahe=a.clahe,
                       train=a.train_aug, jitter=a.jitter if a.train_aug else 0.0))
    x, mask, y, idx = next(iter(DataLoader(ds, batch_size=a.batch_size, shuffle=False)))
    print('Input:', tuple(x.shape), 'Labels:', y.tolist(), 'Indices:', idx.tolist())
    print('FOV coverage:', mask.float().mean(dim=(1, 2, 3)).tolist())
    mean = x.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = x.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    rgb = x * std + mean
    outside = ((rgb.amax(dim=1, keepdim=True) > 8/255) & ~mask).float().mean()
    if outside.item() >= 0.005:
        raise RuntimeError(f'Background is not black: {outside.item():.4%}')
    print('Non-black outside mask:', outside.item())
    print('Empty FOV masks:', int((~mask.flatten(1).any(dim=1)).sum()))
    model = HRNetClassifier(pretrained=not a.random_init).cpu().eval()
    if not a.random_init:
        check_pretrained(model)
    model = model.to(a.device)
    with torch.inference_mode():
        branches = model.backbone.branches(x.to(a.device))
        for i, branch in enumerate(branches, 1):
            print(f'Branch {i}:', tuple(branch.shape))
        fused = fuse_branches(branches)
        # Fractional coverage per feature cell, to be used by future masked pooling.
        mask_small = F.interpolate(mask.float().to(a.device), size=fused.shape[-2:], mode='area')
        logits = model.classifier(masked_global_pool(fused, mask.to(a.device)))
        torch.testing.assert_close(logits, model(x.to(a.device), mask.to(a.device)))
        assert torch.isfinite(fused).all() and torch.isfinite(logits).all()
        print('Fusion:', tuple(fused.shape))
        print('FOV coverage map:', tuple(mask_small.shape))
        print('Logits:', tuple(logits.shape))
    print('Pipeline OK. No training performed.')


if __name__ == '__main__':
    main()
