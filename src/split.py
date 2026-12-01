from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def split_dataset(
    root_dir,
    n_splits=10,
    val_fold=0,
    test_fold=1,
    seed=42,
):
    if n_splits < 3:
        raise ValueError("Avem nevoie de minimum 3 fold-uri.")

    if not (0 <= val_fold < n_splits and 0 <= test_fold < n_splits):
        raise ValueError("Indexul unui fold este invalid.")

    if val_fold == test_fold:
        raise ValueError("Validation si test trebuie sa fie fold-uri diferite.")

    root_dir = Path(root_dir)
    df = pd.read_csv(root_dir / "labels.csv")

    skf = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seed,
    )

    folds = [
        test_idx
        for _, test_idx in skf.split(
            X=df["image"],
            y=df["label"],
            groups=df["group"],
        )
    ]

    val_indices = folds[val_fold]
    test_indices = folds[test_fold]

    train_indices = np.concatenate([
        fold
        for i, fold in enumerate(folds)
        if i not in (val_fold, test_fold)
    ])

    return train_indices, val_indices, test_indices, folds


if __name__ == "__main__":
    root = "sl2026-retina-set-c"

    train_idx, val_idx, test_idx, folds = split_dataset(root)

    print("Train:", len(train_idx))
    print("Validation:", len(val_idx))
    print("Test:", len(test_idx))

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    output_path = output_dir / "splits.npz"

    if output_path.exists():
        raise FileExistsError(f"Split deja salvat: {output_path}")

    np.savez_compressed(
        output_path,
        train=train_idx,
        val=val_idx,
        test=test_idx,
        **{f"fold_{i}": fold for i, fold in enumerate(folds)},
    )
