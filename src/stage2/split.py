"""Create grouped CV folds without changing the stage-1 test set."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def create_cv(root: Path, old_split: Path, output: Path, seed: int = 42) -> None:
    if output.exists():
        raise FileExistsError(output)
    csv = root / 'labels.csv'
    df = pd.read_csv(csv)
    if df[['image', 'label', 'group']].isna().any().any():
        raise ValueError('Missing image, label or group')
    if not df.image.is_unique or set(df.label.unique()) != set(range(5)):
        raise ValueError('Invalid image IDs or labels')
    with np.load(old_split, allow_pickle=False) as old:
        train, val, test = (old[k].copy() for k in ('train', 'val', 'test'))
    all_idx = np.concatenate([train, val, test])
    if not np.issubdtype(all_idx.dtype, np.integer) or not np.array_equal(np.sort(all_idx), np.arange(len(df))):
        raise ValueError('Original split must partition all CSV rows exactly once')
    dev = np.sort(np.concatenate([train, val]))
    groups = df.group.to_numpy()
    labels = df.label.to_numpy()
    if set(groups[dev]) & set(groups[test]):
        raise ValueError('Group leakage between development and test')
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    result = {'development': dev, 'test': test, 'seed': np.array(seed),
              'labels_sha256': np.array(hashlib.sha256(csv.read_bytes()).hexdigest())}
    held_out = []
    for i, (tr, va) in enumerate(cv.split(dev, labels[dev], groups[dev])):
        tr, va = dev[tr], dev[va]
        if set(groups[tr]) & set(groups[va]):
            raise ValueError(f'Group leakage in fold {i}')
        if set(labels[tr]) != set(range(5)) or set(labels[va]) != set(range(5)):
            raise ValueError(f'Class missing in fold {i}')
        result[f'train_{i}'], result[f'val_{i}'] = tr, va
        held_out.append(va)
        print(f'Fold {i}: train={len(tr)} {np.bincount(labels[tr], minlength=5)}; '
              f'val={len(va)} {np.bincount(labels[va], minlength=5)}')
    if not np.array_equal(np.sort(np.concatenate(held_out)), dev):
        raise ValueError('CV validation folds do not partition development')
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **result)
    print(f'Development={len(dev)}, reserved test={len(test)}. Saved {output}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path('sl2026-retina-set-c'))
    p.add_argument('--old-split', type=Path, default=Path('outputs/splits.npz'))
    p.add_argument('--output', type=Path, default=Path('outputs/stage2/cv_splits.npz'))
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    create_cv(a.root, a.old_split, a.output, a.seed)
