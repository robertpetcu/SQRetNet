import argparse
import json
from pathlib import Path

import numpy as np

from .dataset import RetinaDataset
from .preprocessing import ENHANCEMENT_PARAMS, RetinaCropResizePad, enhancement_config
from .transforms import build_transform

ROOT = Path(__file__).resolve().parent.parent


def compute_norm_stats(mode: str = "none") -> dict:
    with np.load(ROOT / "outputs/splits.npz", allow_pickle=False) as splits:
        train_indices = splits["train"].copy()
    if len(np.unique(train_indices)) != len(train_indices):
        raise ValueError("Indici duplicati in train")

    spatial = RetinaCropResizePad(size=384, threshold=8)
    norm = {"transform_params": vars(spatial).copy(), "enhancement": enhancement_config(mode)}
    dataset = RetinaDataset(ROOT / "sl2026-retina-set-c", indices=train_indices,
                            transform=build_transform(norm, normalize=False))

    sums = np.zeros(3, dtype=np.uint64)
    squares = np.zeros(3, dtype=np.uint64)
    n_pixels = 0
    for i in range(len(dataset)):
        image, _ = dataset[i]
        rgb = np.asarray(image, dtype=np.uint8)
        sums += rgb.sum(axis=(0, 1), dtype=np.uint64)
        squares += np.square(rgb, dtype=np.uint32).sum(axis=(0, 1), dtype=np.uint64)
        n_pixels += rgb.shape[0] * rgb.shape[1]
        if (i + 1) % 500 == 0 or i + 1 == len(dataset):
            print(f"Processed {i + 1}/{len(dataset)}", flush=True)

    mean = sums.astype(np.float64) / (n_pixels * 255.0)
    variance = squares.astype(np.float64) / (n_pixels * 255.0**2) - mean**2
    std = np.sqrt(np.maximum(variance, 0.0))
    if not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError("Deviatie standard invalida")
    stats = {
        "mean": mean.tolist(),
        "std": std.tolist(),
        "split": "train",
        "n_images": len(dataset),
        "n_pixels_per_channel": n_pixels,
        "preprocessing": "RetinaCropResizePad",
        "transform_params": norm["transform_params"],
        "pixel_region": "full_image_including_black_padding",
        "scale": [0, 1],
    }
    if mode != "none":
        stats["enhancement"] = norm["enhancement"]
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=ENHANCEMENT_PARAMS, default="none")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    filename = "norm_stats.json" if args.mode == "none" else f"norm_stats_{args.mode}.json"
    path = ROOT / "outputs" / filename
    if path.exists() and not args.overwrite:
        parser.error(f"{path} exista deja. Foloseste --overwrite pentru recalculare")
    stats = compute_norm_stats(args.mode)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(stats, file, indent=2)
    print(f"Salvat: {path}")
    print(f"Mean: {stats['mean']}")
    print(f"Std: {stats['std']}")


if __name__ == "__main__":
    main()
