"""Scan train/val/test preprocessing and stress-test train masks at fixed scale.
No model, test labels, or predictive metrics are used. Never selects a split.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .dataset import (FOV_ALERT_THRESHOLD, Geometry, PairedTransform,
                      apply_mask_geometry, retained_fov_ratio)

ANGLES = (0, 45, 90, 135)
SCALE = 1.10


def load_partitions(root: Path, splits: Path, fold: int, df: pd.DataFrame) -> dict[str, np.ndarray]:
    with np.load(splits, allow_pickle=False) as data:
        digest = hashlib.sha256((root / 'labels.csv').read_bytes()).hexdigest()
        if str(data['labels_sha256'].item()) != digest:
            raise ValueError('labels.csv changed since CV split creation')
        partitions = {name: data[key].copy() for name, key in
                      [('train', f'train_{fold}'), ('val', f'val_{fold}'), ('test', 'test')]}
        all_ids = np.concatenate(list(partitions.values()))
        if not np.array_equal(np.sort(all_ids), np.arange(len(df))):
            raise ValueError('Train, validation and test do not partition dataset')
        groups = [set(df.iloc[ids].group) for ids in partitions.values()]
        if any(a & b for i, a in enumerate(groups) for b in groups[i + 1:]):
            raise ValueError('Group leakage')
    return partitions


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('sl2026-retina-set-c'))
    p.add_argument('--splits', type=Path, default=Path('outputs/stage2/cv_splits.npz'))
    p.add_argument('--output', type=Path, default=Path('outputs/stage2/fov_stress_audit'))
    p.add_argument('--fold', type=int, choices=range(5), default=0)
    p.add_argument('--size', type=int, default=448)
    a = p.parse_args()
    df = pd.read_csv(a.root / 'labels.csv')
    parts = load_partitions(a.root, a.splits, a.fold, df)
    transform = PairedTransform(a.size, train=False)
    a.output.mkdir(parents=True, exist_ok=False)
    scans, stress = [], []
    for partition, indices in parts.items():
        for j, idx in enumerate(indices, 1):
            row = df.iloc[int(idx)]
            with Image.open(a.root / row.image) as im:
                _, mask, detection = transform.prepare_with_detection(im)
            scans.append(dict(partition=partition, index=int(idx), image=row.image,
                              fov_ok=detection.ok, reason=detection.reason,
                              coverage=detection.coverage_ratio, fill=detection.fill_ratio,
                              mask_fraction=float(np.count_nonzero(np.asarray(mask)) / (a.size ** 2)),
                              full_canvas_fallback=not detection.ok))
            if partition == 'train':
                for angle in ANGLES:
                    moved = apply_mask_geometry(mask, Geometry(angle, SCALE, False, False))
                    ratio = retained_fov_ratio(mask, moved, SCALE)
                    stress.append(dict(index=int(idx), image=row.image, fov_ok=detection.ok,
                                       reason=detection.reason, angle=angle, scale=SCALE,
                                       r_retained=ratio, alert=not np.isfinite(ratio) or ratio < FOV_ALERT_THRESHOLD))
            if j % 500 == 0 or j == len(indices):
                print(f'{partition}: {j}/{len(indices)}', flush=True)
    scan = pd.DataFrame(scans)
    trials = pd.DataFrame(stress)
    scan.to_csv(a.output / 'fov_scan.csv', index=False)
    scan.loc[~scan.fov_ok].to_csv(a.output / 'fov_failures.csv', index=False)
    trials.to_csv(a.output / 'stress_trials.csv', index=False)
    trials.loc[trials.alert].to_csv(a.output / 'stress_alerts.csv', index=False)
    worst = trials.loc[trials.groupby('index').r_retained.idxmin()].sort_values('r_retained')
    worst.to_csv(a.output / 'worst_per_image.csv', index=False)
    summary = dict(fold=a.fold, size=a.size, angles=ANGLES, scale=SCALE,
                   alert_threshold=FOV_ALERT_THRESHOLD, partitions={}, stress={})
    for part, frame in scan.groupby('partition'):
        summary['partitions'][part] = dict(n=len(frame), failures=int((~frame.fov_ok).sum()),
                                            reasons=frame.loc[~frame.fov_ok, 'reason'].value_counts().to_dict())
    for label, frame in [('all', trials), ('valid_fov', trials[trials.fov_ok]), ('fallback', trials[~trials.fov_ok])]:
        if frame.empty:
            summary['stress'][label] = dict(trials=0)
            continue
        summary['stress'][label] = dict(trials=len(frame), images=int(frame['index'].nunique()),
            min=float(frame.r_retained.min()), median=float(frame.r_retained.median()),
            mean=float(frame.r_retained.mean()), alerts=int(frame.alert.sum()),
            images_with_alert=int(frame.loc[frame.alert, 'index'].nunique()))
    (a.output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(json.dumps(summary, indent=2), flush=True)
    print('Worst measured train masks:\n', worst.head(10).to_string(index=False))


if __name__ == '__main__':
    main()
