"""Paired image/FOV transforms, reusing stage-1 crop and CLAHE."""
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import ColorJitter, InterpolationMode
from torchvision.transforms import functional as TF

from ..preprocessing import FOVDetection, RetinaCropResizePad, clahe_luminance

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def fov_mask(rgb: np.ndarray, threshold: int = 8) -> np.ndarray:
    """Approximate visible tissue, preserving significant disconnected regions."""
    binary = (rgb.max(axis=2) > threshold).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    ids = np.arange(1, n)[stats[1:, cv2.CC_STAT_AREA] >= np.ceil(binary.size * 0.01)]
    selected = np.isin(labels, ids).astype(np.uint8)
    contours, _ = cv2.findContours(selected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(selected, contours, -1, 1, cv2.FILLED)
    return selected.astype(bool)


AugmentationPolicy = Literal['baseline', 'strong']
FOV_ALERT_THRESHOLD = 0.97


@dataclass(frozen=True)
class Geometry:
    angle: float
    scale: float
    hflip: bool
    vflip: bool


def sample_geometry(rotation: float, scale_range: tuple[float, float]) -> Geometry:
    """Use the worker's Torch RNG; preserve baseline RNG draw order."""
    angle = float(torch.empty(1).uniform_(-rotation, rotation).item())
    lo, hi = scale_range
    scale = lo if lo == hi else float(torch.empty(1).uniform_(lo, hi).item())
    return Geometry(angle, scale, bool(torch.rand(()) < 0.5), bool(torch.rand(()) < 0.5))


def affine_kwargs(size: tuple[int, int], params: Geometry) -> dict:
    # TF.affine uses clockwise positive angles, unlike TF.rotate.
    return dict(angle=-params.angle, translate=[0, 0], scale=params.scale,
                shear=[0.0, 0.0], center=[size[0] / 2, size[1] / 2], fill=0)


def transform_geometry(image: Image.Image, params: Geometry, *,
                       policy: AugmentationPolicy, interpolation: InterpolationMode) -> Image.Image:
    if policy == 'baseline':
        if params.scale != 1.0:
            raise ValueError('Baseline does not support scaling')
        image = TF.rotate(image, params.angle, interpolation=interpolation, fill=0)
    elif policy == 'strong':
        image = TF.affine(image, interpolation=interpolation, **affine_kwargs(image.size, params))
    else:
        raise ValueError(f'Unknown augmentation policy: {policy}')
    if params.hflip:
        image = TF.hflip(image)
    if params.vflip:
        image = TF.vflip(image)
    return image


def apply_mask_geometry(mask: Image.Image, params: Geometry, *,
                        policy: AugmentationPolicy = 'strong') -> Image.Image:
    return transform_geometry(mask, params, policy=policy, interpolation=InterpolationMode.NEAREST)


def apply_geometry(image: Image.Image, mask: Image.Image, params: Geometry,
                   *, policy: AugmentationPolicy = 'baseline') -> tuple[Image.Image, Image.Image]:
    """Apply identical geometry, with one interpolation per image/mask."""
    if image.size != mask.size:
        raise ValueError('Image and FOV mask must have the same size')
    image = transform_geometry(image, params, policy=policy, interpolation=InterpolationMode.BILINEAR)
    return image, apply_mask_geometry(mask, params, policy=policy)


def augment_geometry(image: Image.Image, mask: Image.Image, rotation: float) -> tuple[Image.Image, Image.Image]:
    """Original public API, used by check_pipeline.py."""
    return apply_geometry(image, mask, sample_geometry(rotation, (1.0, 1.0)))


def retained_fov_ratio(original: Image.Image, augmented: Image.Image, scale: float) -> float:
    """Fraction of expected scaled mask area retained; NaN for empty input."""
    before = int(np.count_nonzero(np.asarray(original)))
    after = int(np.count_nonzero(np.asarray(augmented)))
    return after / (scale ** 2 * before) if before else float('nan')


def restore_background(image: Image.Image, mask: Image.Image) -> Image.Image:
    valid = np.asarray(mask) > 0
    return Image.fromarray(np.where(valid[..., None], np.asarray(image), 0).astype(np.uint8))


class PairedTransform:
    def __init__(self, size: int = 448, train: bool = False, clahe: bool = False,
                 rotation: float = 15.0, jitter: float | None = None,
                 policy: AugmentationPolicy = 'baseline') -> None:
        if policy not in ('baseline', 'strong'):
            raise ValueError(f'Unknown augmentation policy: {policy}')
        self.spatial = RetinaCropResizePad(size=size)
        self.train, self.clahe, self.policy = train, clahe, policy
        self.rotation = 180.0 if policy == 'strong' else rotation
        self.scale_range = (0.95, 1.10) if policy == 'strong' else (1.0, 1.0)
        jitter = (0.2 if policy == 'strong' else 0.0) if jitter is None else jitter
        hue = 0.05 if policy == 'strong' else 0.0
        self.jitter = ColorJitter(brightness=jitter, contrast=jitter, saturation=jitter,
                                  hue=hue) if jitter else None

    def prepare_with_detection(self, image: Image.Image
                               ) -> tuple[Image.Image, Image.Image, FOVDetection]:
        """Fallback keeps the whole source image and pools the complete canvas."""
        original = image.convert('RGB')
        detection = self.spatial.detect(np.asarray(original))
        image = self.spatial(original, detection=detection)
        rgb = np.asarray(image)
        valid = fov_mask(rgb, self.spatial.threshold) if detection.ok else np.ones(rgb.shape[:2], dtype=bool)
        if detection.ok and not valid.any():
            # Also protect against an empty mask after resizing a successful crop.
            detection = replace(detection, ok=False, reason='empty_resized_mask')
            image = self.spatial(original, detection=detection)
            rgb = np.asarray(image)
            valid = np.ones(rgb.shape[:2], dtype=bool)
        mask = Image.fromarray(valid.astype(np.uint8) * 255)
        if self.clahe:
            image = Image.fromarray(clahe_luminance(rgb, valid))
        return image, mask, detection

    def prepare(self, image: Image.Image) -> tuple[Image.Image, Image.Image]:
        """Shared preprocessing for training, evaluation and visual audit."""
        image, mask, _ = self.prepare_with_detection(image)
        return image, mask

    def geometry(self, image: Image.Image, mask: Image.Image
                 ) -> tuple[Image.Image, Image.Image, Geometry]:
        params = sample_geometry(self.rotation, self.scale_range)
        image, mask = apply_geometry(image, mask, params, policy=self.policy)
        return image, mask, params

    def photometry(self, image: Image.Image) -> Image.Image:
        return self.jitter(image) if self.jitter is not None else image

    def __call__(self, image: Image.Image) -> tuple[torch.Tensor, torch.Tensor]:
        image, mask, detection = self.prepare_with_detection(image)
        if self.train:
            image, mask, _ = self.geometry(image, mask)
            image = self.photometry(image)
        if detection.ok:
            image = restore_background(image, mask)
        else:
            # No unreliable tissue exclusion, even after augmentation. The
            # canvas may still contain resize/affine padding; pool it all.
            mask = Image.new('L', image.size, 255)
        x = TF.normalize(TF.to_tensor(image), IMAGENET_MEAN, IMAGENET_STD)
        m = TF.pil_to_tensor(mask) > 0
        return x, m


class RetinaDataset(Dataset):
    def __init__(self, root: Path, indices: np.ndarray, transform: PairedTransform) -> None:
        self.root = Path(root)
        self.df = pd.read_csv(self.root / 'labels.csv')
        self.indices = np.asarray(indices, dtype=np.int64)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        idx = int(self.indices[i])
        row = self.df.iloc[idx]
        with Image.open(self.root / row.image) as image:
            x, mask = self.transform(image.convert('RGB'))
        return x, mask, int(row.label), idx

# Compatibility with NumPy 2 and older torchvision
from src.stage2 import _torchvision_compat
