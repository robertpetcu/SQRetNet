

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from .preprocessing import (
    RetinaCropResizePad,
    visible_fov_mask,
    green_channel,
    gaussian_denoise,
    clahe_luminance,
    sobel_green,
    gamma_luminance,
    gaussian_background_subtraction,
    percentile_luminance_stretch,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = ROOT / "sl2026-retina-set-c"
SPLITS = ROOT / "outputs" / "splits.npz"
NORM_STATS = ROOT / "outputs" / "norm_stats.json"
OUTPUT_DIR = ROOT / "outputs"

def make_variants(original: Image.Image, spatial: RetinaCropResizePad) -> list[tuple[str, np.ndarray]]:

    original_rgb = np.asarray(original.convert("RGB"))
    base = np.asarray(spatial(original.convert("RGB")))
    mask = visible_fov_mask(base, threshold=spatial.threshold)

    return [
        ("Original (RGB)", original_rgb),
        ("FOV crop + resize/pad", base),
        ("Green channel", green_channel(base)),
        ("Gaussian blur (sigma=1)", gaussian_denoise(base, mask, sigma=1.0)),
        ("CLAHE (LAB-L)", clahe_luminance(base, mask)),
        ("Sobel (green)", sobel_green(base, mask)),
        ("Gamma correction (0.7)", gamma_luminance(base, mask, gamma=0.7)),
        (
            "Gaussian background subtraction",
            gaussian_background_subtraction(base, mask, sigma=10.0),
        ),
        (
            "Intensity stretch (p2-p98)",
            percentile_luminance_stretch(base, mask),
        ),
    ]

def resolve_examples(
    labels: pd.DataFrame,
    train_indices: np.ndarray,
    requested: list[str] | None,
    seed: int,
) -> list[tuple[str, int]]:

    train_df = labels.iloc[train_indices].copy()
    if requested:
        lookup = {str(path): int(lbl) for path, lbl in zip(
            train_df["image"], train_df["label"]
        )}
        basename_lookup = {
            Path(path).name: path for path in train_df["image"]
        }
        selected: list[tuple[str, int]] = []
        for requested_name in requested:
            rel_path = requested_name
            if rel_path not in lookup:
                rel_path = basename_lookup.get(Path(requested_name).name, "")
            if not rel_path or rel_path not in lookup:
                raise ValueError(
                    f"{requested_name!r} is not present in the TRAIN split"
                )
            selected.append((rel_path, lookup[rel_path]))
        return selected

    rng = np.random.default_rng(seed)
    selected = []
    for cls in sorted(train_df["label"].unique()):
        subset = train_df[train_df["label"] == cls]
        pick = subset.iloc[int(rng.integers(len(subset)))]
        selected.append((str(pick["image"]), int(pick["label"])))
    return selected

def render_grid(
    rows: list[tuple[str, int, list[tuple[str, np.ndarray]]]],
    output: Path,
) -> None:
    ncols = len(rows[0][2])
    fig, axs = plt.subplots(
        len(rows), ncols, figsize=(ncols * 3.0, len(rows) * 3.1),
        squeeze=False,
    )
    for i, (name, cls, variants) in enumerate(rows):
        for j, (title, pixels) in enumerate(variants):
            ax = axs[i, j]
            if pixels.ndim == 2:
                ax.imshow(pixels, cmap="gray", vmin=0, vmax=255)
            else:
                ax.imshow(pixels)
            if i == 0:
                ax.set_title(title, fontsize=9)
            if j == 0:
                ax.set_ylabel(f"Class {cls}\n{Path(name).name}", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
    fig.suptitle("C6 — independent preprocessing comparisons (TRAIN only)", fontsize=14)
    fig.subplots_adjust(
        left=0.045, right=0.997, bottom=0.015, top=0.91,
        wspace=0.05, hspace=0.12,
    )
    fig.savefig(output, dpi=150, facecolor="white")
    plt.close(fig)

def render_individual(
    name: str,
    cls: int,
    variants: list[tuple[str, np.ndarray]],
    output: Path,
) -> None:
    fig, axs = plt.subplots(3, 3, figsize=(12, 12))
    for ax, (title, pixels) in zip(axs.flat, variants):
        if pixels.ndim == 2:
            ax.imshow(pixels, cmap="gray", vmin=0, vmax=255)
        else:
            ax.imshow(pixels)
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    fig.suptitle(f"C6 — {Path(name).name} | class {cls}", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(output, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", nargs="+", default=None, help="TRAIN image file names")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not NORM_STATS.is_file():
        raise FileNotFoundError(f"Missing normalization configuration: {NORM_STATS}")
    with NORM_STATS.open(encoding="utf-8") as handle:
        cfg = json.load(handle)

    if cfg.get("split") != "train":
        raise ValueError("Normalization statistics must originate from TRAIN")
    params = cfg["transform_params"]
    spatial = RetinaCropResizePad(**params)
    if len(cfg.get("mean", [])) != 3 or len(cfg.get("std", [])) != 3:
        raise ValueError("Expected 3-channel mean and std in norm_stats.json")

    with np.load(SPLITS, allow_pickle=False) as parts:
        train_indices = parts["train"].copy()
    labels = pd.read_csv(DATA_ROOT / "labels.csv")
    selected = resolve_examples(labels, train_indices, args.images, args.seed)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Spatial configuration (from norm_stats.json): {params}")
    print(f"Sampling {len(selected)} TRAIN images; seed={args.seed}")
    rendered: list[tuple[str, int, list[tuple[str, np.ndarray]]]] = []
    for name, cls in selected:
        with Image.open(DATA_ROOT / name) as img:
            variants = make_variants(img.convert("RGB"), spatial)
        rendered.append((name, cls, variants))
        out = OUTPUT_DIR / f"c6_{Path(name).stem}.png"
        render_individual(name, cls, variants, out)
        print(f"  class {cls} | {name} -> {out.relative_to(ROOT)}")

    overview = OUTPUT_DIR / "c6_preprocessing_grid.png"
    render_grid(rendered, overview)
    print(f"Overview: {overview.relative_to(ROOT)}")
    print("Note: All C6 candidates were applied independently; norm_stats.json was not modified.")

if __name__ == "__main__":
    main()
