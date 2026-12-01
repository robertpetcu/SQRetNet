from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "sl2026-retina-set-c"
SPLITS_PATH = ROOT / "outputs" / "splits.npz"
OUTPUT_DIR = ROOT / "outputs"

CLASSES = np.arange(5)
SUBSETS = ["train", "val", "test"]


def load_distributions():
    df = pd.read_csv(DATA_DIR / "labels.csv")

    with np.load(SPLITS_PATH) as data:
        splits = {name: data[name] for name in SUBSETS}

    counts = {}
    percentages = {}

    for name, indices in splits.items():
        labels = df.iloc[indices]["label"].to_numpy()

        counts[name] = np.bincount(labels, minlength=5)
        percentages[name] = counts[name] / len(labels) * 100

    return counts, percentages


def plot_counts(counts):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    for ax, name in zip(axes, SUBSETS):
        values = counts[name]

        bars = ax.bar(CLASSES, values)

        ax.set_title(f"{name.capitalize()} (n={sum(values)})")
        ax.set_xlabel("Clasa")
        ax.set_ylabel("Numar imagini")
        ax.set_xticks(CLASSES)

        ax.bar_label(bars, padding=3)
        ax.set_ylim(0, max(values) * 1.15)

    fig.suptitle("Distributia claselor pe subseturi")
    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "class_distribution_counts.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def plot_percentages(percentages):
    fig, ax = plt.subplots(figsize=(11, 5))

    width = 0.25

    for i, name in enumerate(SUBSETS):
        positions = CLASSES + (i - 1) * width

        ax.bar(
            positions,
            percentages[name],
            width=width,
            label=name.capitalize()
        )

    ax.set_title("Compararea distributiei claselor (%)")
    ax.set_xlabel("Clasa")
    ax.set_ylabel("Procent (%)")
    ax.set_xticks(CLASSES)
    ax.set_ylim(0, 80)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "class_distribution_percentages.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    counts, percentages = load_distributions()

    print("=== NUMAR IMAGINI ===")
    print(pd.DataFrame(counts, index=CLASSES))

    print("\n=== PROCENTE ===")
    print(pd.DataFrame(percentages, index=CLASSES).round(2))

    plot_counts(counts)
    plot_percentages(percentages)

    print("\nGrafice salvate in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
