import argparse
import json
import os
import random
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader

from .dataset import RetinaDataset
from .model_multiscale import MultiScaleCNN
from .preprocessing import RetinaCropResizePad
from .transforms import build_transform

ROOT = Path(__file__).resolve().parent.parent
NUM_CLASSES = 5
ROTATION = 15.0
FLIP_PROB = 0.5
SCHEDULER_FACTOR = 0.5
SCHEDULER_PATIENCE = 8
SCHEDULER_MIN_LR = 1e-6


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def seed_worker(_: int) -> None:
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def load_normalization(path: Path, n_train: int) -> dict:
    with path.open(encoding="utf-8") as file:
        config = json.load(file)

    if config["split"] != "train" or config["n_images"] != n_train:
        raise ValueError("Normalizarea trebuie calculata exclusiv pe train")
    if config["pixel_region"] != "full_image_including_black_padding":
        raise ValueError("Regiunea folosita pentru normalizare este incompatibila")
    if config.get("enhancement", {}).get("mode") != "clahe":
        raise ValueError("Checkpoint-ul final foloseste preprocesare CLAHE")
    if len(config["mean"]) != 3 or len(config["std"]) != 3 or min(config["std"]) <= 0:
        raise ValueError("Statisticile RGB sunt invalide")
    RetinaCropResizePad(**config["transform_params"])
    return config


def make_loaders(
    args: argparse.Namespace,
    norm: dict,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    device: torch.device,
) -> tuple[DataLoader, DataLoader, np.ndarray, torch.Generator]:
    train_transform = build_transform(
        norm,
        train=True,
        rotation=ROTATION,
        hflip_prob=FLIP_PROB,
        vflip_prob=FLIP_PROB,
    )
    train_dataset = RetinaDataset(args.data_root, indices=train_idx, transform=train_transform)
    val_dataset = RetinaDataset(args.data_root, indices=val_idx, transform=build_transform(norm))

    if set(train_dataset.df["group"]) & set(val_dataset.df["group"]):
        raise ValueError("Group leakage intre train si validation")

    counts = np.bincount(
        train_dataset.df["label"].to_numpy(dtype=np.int64),
        minlength=NUM_CLASSES,
    )
    if np.any(counts == 0):
        raise ValueError(f"Clase lipsa din train: {counts.tolist()}")

    generator = torch.Generator().manual_seed(args.seed)
    loader_kwargs = dict(
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        worker_init_fn=seed_worker,
        persistent_workers=args.workers > 0,
    )
    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        drop_last=True,
        generator=generator,
        **loader_kwargs,
    )
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)
    return train_loader, val_loader, counts, generator


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    actual: list[int] = []
    predicted: list[int] = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            if amp_dtype is None:
                logits = model(images)
                loss = criterion(logits, labels).mean()
            else:
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    logits = model(images)
                    loss = criterion(logits, labels).mean()

        if training:
            if scaler is None:
                raise ValueError("GradScaler lipseste")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        total_loss += float(loss.detach()) * labels.numel()
        actual.extend(labels.cpu().tolist())
        predicted.extend(logits.detach().argmax(dim=1).cpu().tolist())

    return {
        "loss": total_loss / len(actual),
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_f1": float(
            f1_score(
                actual,
                predicted,
                labels=list(range(NUM_CLASSES)),
                average="macro",
                zero_division=0,
            )
        ),
    }


def save_history(history: list[dict], folder: Path) -> None:
    data = pd.DataFrame(history)
    data.to_csv(folder / "history.csv", index=False)

    for metric in ("loss", "accuracy"):
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(data["epoch"], data[f"train_{metric}"], label="Train")
        ax.plot(data["epoch"], data[f"val_{metric}"], label="Validation")
        ax.set(xlabel="Epoch", ylabel=metric.capitalize())
        ax.legend()
        fig.tight_layout()
        fig.savefig(folder / f"{metric}.png", dpi=160)
        plt.close(fig)


def save_checkpoint(state: dict, path: Path) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-root", type=Path, default=ROOT / "sl2026-retina-set-c")
    parser.add_argument("--splits", type=Path, default=ROOT / "outputs/splits.npz")
    parser.add_argument("--norm-stats", type=Path, default=ROOT / "outputs/norm_stats_clahe.json")
    parser.add_argument("--run-name", type=str, default="multiscale_clahe_plateau")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--require-cuda", action="store_true")
    args = parser.parse_args()

    if args.epochs <= 0 or args.batch_size <= 0 or args.workers < 0:
        parser.error("epochs, batch-size si workers invalide")
    if args.lr <= 0 or args.weight_decay < 0 or args.patience < 0:
        parser.error("lr, weight-decay sau patience invalide")
    if not args.run_name or not args.run_name.replace("_", "").replace("-", "").isalnum():
        parser.error("run-name invalid")
    return args


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.require_cuda and device.type != "cuda":
        raise RuntimeError("CUDA indisponibil")

    amp_dtype = None
    if device.type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)

    with np.load(args.splits, allow_pickle=False) as splits:
        train_idx = splits["train"].copy()
        val_idx = splits["val"].copy()
    if np.intersect1d(train_idx, val_idx).size:
        raise ValueError("Train si validation se suprapun")

    norm = load_normalization(args.norm_stats, len(train_idx))
    train_loader, val_loader, counts, generator = make_loaders(
        args, norm, train_idx, val_idx, device
    )
    model = MultiScaleCNN(num_classes=NUM_CLASSES, dropout=0.3).to(device)
    weights = np.sqrt(len(train_idx) / (NUM_CLASSES * counts)).astype(np.float32)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, device=device), reduction="none"
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=SCHEDULER_FACTOR,
        patience=SCHEDULER_PATIENCE,
        min_lr=SCHEDULER_MIN_LR,
    )

    folder = ROOT / "outputs" / "training" / args.run_name
    if not args.resume and ((folder / "best.pt").exists() or (folder / "last.pt").exists()):
        raise FileExistsError(f"Checkpoint existent: {folder}")
    folder.mkdir(parents=True, exist_ok=True)

    train_config = {
        "model": "multiscale",
        "batch_size": args.batch_size,
        "seed": args.seed,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "rotation": ROTATION,
        "hflip_prob": FLIP_PROB,
        "vflip_prob": FLIP_PROB,
        "class_weights": "sqrt_inverse",
        "scheduler": "plateau",
        "scheduler_factor": SCHEDULER_FACTOR,
        "scheduler_patience": SCHEDULER_PATIENCE,
        "scheduler_min_lr": SCHEDULER_MIN_LR,
    }
    config = {
        "train_config": train_config,
        "normalization": norm,
        "class_counts": counts.tolist(),
        "class_weights": weights.tolist(),
        "max_epochs": args.epochs,
        "early_stopping_patience": args.patience,
    }

    history: list[dict] = []
    best_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    start_epoch = 1

    if args.resume:
        state = torch.load(folder / "last.pt", map_location=device, weights_only=True)
        if state["train_config"] != train_config or state["normalization"] != norm:
            raise ValueError("Configuratia nu coincide cu cea din checkpoint")
        model.load_state_dict(state["model_state"], strict=True)
        optimizer.load_state_dict(state["optimizer_state"])
        if state.get("scheduler_state") is None:
            raise ValueError("Checkpoint fara scheduler_state")
        scheduler.load_state_dict(state["scheduler_state"])
        scaler.load_state_dict(state["scaler_state"])
        history = state["history"]
        best_f1 = float(state["best_f1"])
        best_val_loss = float(state["best_val_loss"])
        best_epoch = int(state["best_epoch"])
        start_epoch = int(state["epoch"]) + 1
        torch.set_rng_state(state["torch_rng_state"].cpu())
        if device.type == "cuda" and state.get("cuda_rng_states") is not None:
            torch.cuda.set_rng_state_all([rng.cpu() for rng in state["cuda_rng_states"]])
        print(f"Resuming from epoch {start_epoch}")

    with (folder / "run_config.json").open("w", encoding="utf-8") as file:
        json.dump(config, file, indent=2)

    print(f"Model=multiscale | device={device} | train={len(train_idx)} val={len(val_idx)}")
    print(f"Class counts={counts.tolist()} | weights={weights.round(3).tolist()}")
    print(f"Output: {folder}")

    for epoch in range(start_epoch, args.epochs + 1):
        generator.manual_seed(args.seed + epoch)
        lr_used = float(optimizer.param_groups[0]["lr"])
        train = run_epoch(model, train_loader, criterion, device, amp_dtype, optimizer, scaler)
        val = run_epoch(model, val_loader, criterion, device, amp_dtype)

        scheduler.step(val["loss"])
        lr_next = float(optimizer.param_groups[0]["lr"])
        improved = val["macro_f1"] > best_f1 + 1e-9 or (
            abs(val["macro_f1"] - best_f1) <= 1e-9 and val["loss"] < best_val_loss
        )
        if improved:
            best_f1 = val["macro_f1"]
            best_val_loss = val["loss"]
            best_epoch = epoch
            save_checkpoint(
                {
                    "model": "multiscale",
                    "model_state": model.state_dict(),
                    "epoch": epoch,
                    "val_metrics": val,
                    "normalization": norm,
                    "train_config": train_config,
                    "learning_rate": lr_used,
                },
                folder / "best.pt",
            )

        history.append(
            {
                "epoch": float(epoch),
                "lr": lr_used,
                "lr_next": lr_next,
                **{f"train_{key}": value for key, value in train.items()},
                **{f"val_{key}": value for key, value in val.items()},
            }
        )
        save_history(history, folder)
        save_checkpoint(
            {
                "model": "multiscale",
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scaler_state": scaler.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "normalization": norm,
                "train_config": train_config,
                "epoch": epoch,
                "best_f1": best_f1,
                "best_val_loss": best_val_loss,
                "best_epoch": best_epoch,
                "history": history,
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_states": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            },
            folder / "last.pt",
        )
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"train loss={train['loss']:.4f} acc={train['accuracy']:.4f} f1={train['macro_f1']:.4f} | "
            f"val loss={val['loss']:.4f} acc={val['accuracy']:.4f} f1={val['macro_f1']:.4f} | "
            f"lr={lr_used:.2e}"
            + (f" -> {lr_next:.2e}" if lr_used != lr_next else "")
            + (" [BEST]" if improved else ""),
            flush=True,
        )
        if args.patience and epoch - best_epoch >= args.patience:
            break
    print(f"Best validation macro-F1={best_f1:.4f}, epoch={best_epoch}")

if __name__ == "__main__":
    main()
