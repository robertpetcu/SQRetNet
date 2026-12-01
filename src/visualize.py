from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .dataset import RetinaDataset


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "sl2026-retina-set-c"
SPLITS_PATH = ROOT / "outputs" / "splits.npz"
OUTPUT_DIR = ROOT / "outputs"

SEED = 42
N_SAMPLES = 6

CLASS_NAMES = [
    "Fara retinopatie",
    "Retinopatie usoara",
    "Retinopatie moderata",
    "Retinopatie severa",
    "Retinopatie proliferativa",
]


def plot_class_samples():
    rng = np.random.default_rng(SEED)

    with np.load(SPLITS_PATH) as data:
        train_indices = data["train"]

    dataset = RetinaDataset(DATA_DIR, indices=train_indices)

    fig, axes = plt.subplots(
        5, N_SAMPLES,
        figsize=(3 * N_SAMPLES, 15),
    )

    for class_id in range(5):

        candidates = np.flatnonzero(
            dataset.df["label"].to_numpy() == class_id
        )


        selected = rng.choice(
            candidates,
            size=N_SAMPLES,
            replace=False,
        )

        for j, idx in enumerate(selected):
            image, label = dataset[int(idx)]
            ax = axes[class_id, j]

            ax.imshow(image)
            ax.axis("off")

            filename = dataset.df.iloc[idx]["image"]
            filename = Path(filename).name

            ax.set_title(
                f"{filename}\n{image.width} x {image.height}",
                fontsize=9,
            )

        axes[class_id, 0].text(
            -0.15, 0.5,
            f"Clasa {class_id}\n{CLASS_NAMES[class_id]}",
            transform=axes[class_id, 0].transAxes,
            rotation=90,
            va="center",
            ha="right",
            fontsize=11,
        )

    fig.suptitle(
        "Exemple de imagini pentru fiecare grad de retinopatie",
        fontsize=16,
    )

    fig.tight_layout(rect=(0.06, 0, 1, 0.97))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        OUTPUT_DIR / "class_samples.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)


if __name__ == "__main__":
    plot_class_samples()
    print("Imaginile au fost salvate in outputs/class_samples.png")
