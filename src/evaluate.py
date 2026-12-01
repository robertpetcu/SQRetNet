import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from torch.utils.data import DataLoader

from .dataset import RetinaDataset
from .model_multiscale import MultiScaleCNN
from .transforms import build_transform

ROOT = Path(__file__).resolve().parent.parent
NUM_CLASSES = 5
LABELS = list(range(NUM_CLASSES))


def save_results(
    actual: np.ndarray,
    predicted: np.ndarray,
    folder: Path,
    epoch: int,
    majority_accuracy: float,
    split: str,
    rule: str,
    mild_threshold: float | None = None,
) -> None:
    report = classification_report(actual, predicted, labels=LABELS, zero_division=0)
    metrics = classification_report(
        actual, predicted, labels=LABELS, zero_division=0, output_dict=True
    )
    matrix = confusion_matrix(actual, predicted, labels=LABELS)

    folder.mkdir(parents=True, exist_ok=True)
    (folder / "classification_report.txt").write_text(report, encoding="utf-8")

    summary = {
        "checkpoint_epoch": epoch,
        "split": split,
        "decision_rule": rule,
        "mild_threshold": mild_threshold,
        "accuracy": metrics["accuracy"],
        "macro_precision": metrics["macro avg"]["precision"],
        "macro_recall": metrics["macro avg"]["recall"],
        "macro_f1": metrics["macro avg"]["f1-score"],
        "majority_accuracy": majority_accuracy,
        "class_metrics": {str(i): metrics[str(i)] for i in LABELS},
    }
    (folder / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    display = ConfusionMatrixDisplay(matrix, display_labels=LABELS)
    display.plot(cmap="Blues", values_format="d")
    display.figure_.tight_layout()
    display.figure_.savefig(folder / "confusion_matrix.png", dpi=180)
    plt.close(display.figure_)

    print(f"\nDecision rule: {rule}")
    print(f"Checkpoint epoch: {epoch}")
    print(f"Distributie reala: {np.bincount(actual, minlength=NUM_CLASSES)}")
    print(f"Distributie prezisa: {np.bincount(predicted, minlength=NUM_CLASSES)}")
    print(report)
    print(matrix)
    print(f"Majority accuracy: {majority_accuracy:.4f}")
    print(f"Rezultate: {folder}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "outputs/training/multiscale_clahe_plateau/best.pt",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--mild-threshold", type=float, default=None)
    args = parser.parse_args()

    if args.batch_size <= 0 or args.workers < 0:
        parser.error("batch-size trebuie sa fie pozitiv, workers trebuie sa fie >= 0")
    if args.mild_threshold is not None and not 0 <= args.mild_threshold <= 1:
        parser.error("mild-threshold trebuie sa fie in [0, 1]")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint["model"] != "multiscale":
        raise ValueError("Checkpoint incompatibil cu MultiScaleCNN")

    with np.load(ROOT / "outputs/splits.npz", allow_pickle=False) as splits:
        indices = splits[args.split].copy()
        train_idx = splits["train"].copy()

    data_root = ROOT / "sl2026-retina-set-c"
    dataset = RetinaDataset(
        data_root,
        indices=indices,
        transform=build_transform(checkpoint["normalization"]),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )

    model = MultiScaleCNN(num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()

    actual: list[int] = []
    predicted: list[int] = []
    mild_scores: list[float] = []

    with torch.inference_mode():
        for images, labels in loader:
            logits = model(images.to(device, non_blocking=True))
            actual.extend(labels.tolist())
            predicted.extend(logits.argmax(dim=1).cpu().tolist())
            if args.mild_threshold is not None:
                mild_scores.extend(
                    torch.softmax(logits[:, :2].float(), dim=1)[:, 1].cpu().tolist()
                )

    y_true = np.asarray(actual, dtype=np.int64)
    y_pred = np.asarray(predicted, dtype=np.int64)
    all_labels = pd.read_csv(data_root / "labels.csv")["label"].to_numpy(dtype=np.int64)
    majority_class = int(np.bincount(all_labels[train_idx], minlength=NUM_CLASSES).argmax())
    majority_accuracy = float(accuracy_score(y_true, np.full_like(y_true, majority_class)))
    folder = ROOT / "outputs/evaluation" / args.checkpoint.parent.name / args.split

    save_results(
        y_true, y_pred, folder, int(checkpoint["epoch"]),
        majority_accuracy, args.split, "argmax"
    )

    if args.mild_threshold is not None:
        adjusted = y_pred.copy()
        scores = np.asarray(mild_scores, dtype=np.float64)
        adjusted[(y_pred == 0) & (scores >= args.mild_threshold)] = 1
        name = f"threshold_{args.mild_threshold:.2f}".replace(".", "p")
        save_results(
            y_true, adjusted, folder / name, int(checkpoint["epoch"]),
            majority_accuracy, args.split, "threshold_0_to_1", args.mild_threshold
        )


if __name__ == "__main__":
    main()
