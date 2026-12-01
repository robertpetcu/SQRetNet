from torchvision import transforms

from .preprocessing import RetinaCropResizePad, RetinaEnhancement


def build_transform(
    norm: dict,
    train: bool = False,
    rotation: float = 15.0,
    hflip_prob: float = 0.5,
    vflip_prob: float = 0.5,
    normalize: bool = True,
    brightness: float = 0.0,
    contrast: float = 0.0,
    color_jitter_prob: float = 0.8,
):
    spatial = RetinaCropResizePad(**norm["transform_params"])
    steps = [spatial]
    enhancement = norm.get("enhancement", {"mode": "none"})
    if enhancement.get("mode", "none") != "none":
        steps.append(RetinaEnhancement(enhancement, threshold=spatial.threshold))
    if train:
        steps.extend([
            transforms.RandomRotation(rotation, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.RandomHorizontalFlip(p=hflip_prob),
            transforms.RandomVerticalFlip(p=vflip_prob),
        ])
        if brightness > 0 or contrast > 0:
            steps.append(transforms.RandomApply(
                [transforms.ColorJitter(brightness=brightness, contrast=contrast)],
                p=color_jitter_prob,
            ))
    if normalize:
        steps.extend([transforms.ToTensor(), transforms.Normalize(norm["mean"], norm["std"])])
    return transforms.Compose(steps)
