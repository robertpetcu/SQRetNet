from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "sl2026-retina-set-c"
OUTPUT = ROOT / "outputs"


def analyze_images():
    labels = pd.read_csv(DATA / "labels.csv")
    with np.load(OUTPUT / "splits.npz", allow_pickle=False) as splits:
        train_indices = set(splits["train"].tolist())

    sizes, modes, formats = Counter(), Counter(), Counter()
    histogram = np.zeros((3, 256), dtype=np.int64)
    rows, errors = [], []

    for i, row in labels.iterrows():
        try:
            with Image.open(DATA / row["image"]) as image:
                sizes[image.size] += 1
                modes[image.mode] += 1
                formats[image.format] += 1
                pixels = np.asarray(image)
            if pixels.ndim != 3 or pixels.shape[2] != 3 or pixels.dtype != np.uint8:
                raise ValueError(f"Forma/dtype incompatibil: {pixels.shape}, {pixels.dtype}")
            if i in train_indices:
                for c in range(3):
                    histogram[c] += np.bincount(pixels[..., c].ravel(), minlength=256)
            mask = np.any(pixels > 10, axis=2)
            tissue = pixels[mask] if mask.any() else None
            mean = tissue.mean(axis=0) if tissue is not None else np.full(3, np.nan)
            std = tissue.std(axis=0) if tissue is not None else np.full(3, np.nan)
            rows.append({
                "image": row["image"], "label": int(row["label"]),
                "width": pixels.shape[1], "height": pixels.shape[0],
                "min": int(pixels.min()), "max": int(pixels.max()),
                "mean_r": mean[0], "mean_g": mean[1], "mean_b": mean[2],
                "std_r": std[0], "std_g": std[1], "std_b": std[2],
                "brightness_global": pixels.mean(),
                "brightness_fov": mean.mean(),
                "black_pct": (~mask).mean() * 100,
            })
        except Exception as exc:
            errors.append((row["image"], str(exc)))
        if (i + 1) % 1000 == 0:
            print(f"Procesate: {i + 1}/{len(labels)}")

    stats = pd.DataFrame(rows)
    stats.to_csv(OUTPUT / "image_stats.csv", index=False)
    print("Dimensiuni:", sizes)
    print("Moduri:", modes)
    print("Formate:", formats)
    print(stats[["min", "max", "brightness_global", "brightness_fov", "black_pct"]].describe().round(2))
    print("Erori:", errors[:10], "total:", len(errors))
    return stats, sizes, histogram


def plot_sizes(sizes: Counter) -> None:
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar([f"{w}x{h}" for w, h in sizes], list(sizes.values()))
    ax.set(xlabel="Rezolutie", ylabel="Numar imagini", title="Dimensiunile imaginilor")
    plt.xticks(rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(OUTPUT / "image_sizes.png", dpi=200)
    plt.close(fig)


def plot_histogram(histogram: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, color in enumerate(("red", "green", "blue")):
        ax.plot(np.arange(256), histogram[i], color=color, label=color.capitalize())
    ax.set(xlabel="Valoare pixel", ylabel="Numar pixeli", title="Histograma RGB - train", yscale="log")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT / "rgb_histogram.png", dpi=200)
    plt.close(fig)


def plot_by_class(stats: pd.DataFrame, column: str, filename: str, ylabel: str) -> None:
    values = [stats.loc[stats["label"] == c, column].dropna() for c in range(5)]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.boxplot(values, tick_labels=[str(c) for c in range(5)])
    ax.set(xlabel="Clasa", ylabel=ylabel)
    fig.tight_layout()
    fig.savefig(OUTPUT / filename, dpi=200)
    plt.close(fig)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    stats, sizes, histogram = analyze_images()
    plot_sizes(sizes)
    plot_histogram(histogram)
    plot_by_class(stats, "brightness_fov", "brightness_by_class.png", "Luminozitate FOV")
    plot_by_class(stats, "black_pct", "black_percentage.png", "Pixeli negri (%)")


if __name__ == "__main__":
    main()
