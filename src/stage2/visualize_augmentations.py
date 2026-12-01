"""Audit strong augmentation on train fold only; no model or training."""
import argparse
import hashlib
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

from .dataset import (FOV_ALERT_THRESHOLD, PairedTransform, restore_background,
                      retained_fov_ratio)


def overlay_mask(image: Image.Image, mask: Image.Image) -> np.ndarray:
    """Outline the mask before background restoration can hide misalignment."""
    rgb = np.array(image)
    contours, _ = cv2.findContours(np.uint8(np.asarray(mask) > 0),
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(rgb, contours, -1, (0, 255, 100), 1)
    return rgb


def load_train_indices(root: Path, splits: Path, fold: int) -> np.ndarray:
    with np.load(splits, allow_pickle=False) as data:
        digest = hashlib.sha256((root / 'labels.csv').read_bytes()).hexdigest()
        if str(data['labels_sha256'].item()) != digest:
            raise ValueError('labels.csv changed since CV split creation')
        indices = data[f'train_{fold}'].copy()
        if np.intersect1d(indices, data[f'val_{fold}']).size or np.intersect1d(indices, data['test']).size:
            raise ValueError('Train fold overlaps validation or test')
    return indices


def scan_fov(root: Path, df: pd.DataFrame, indices: np.ndarray,
             transform: PairedTransform) -> pd.DataFrame:
    rows = []
    for i, idx in enumerate(indices, 1):
        row = df.iloc[int(idx)]
        with Image.open(root / row.image) as im:
            _, _, detection = transform.prepare_with_detection(im.convert('RGB'))
        rows.append(dict(index=int(idx), image=row.image, label=int(row.label),
                         fov_ok=detection.ok, reason=detection.reason,
                         coverage=detection.coverage_ratio, fill=detection.fill_ratio))
        if i % 1000 == 0:
            print(f'FOV scan: {i}/{len(indices)}', flush=True)
    return pd.DataFrame(rows)


def select_examples(scan: pd.DataFrame, count: int, mild: int, problematic: int,
                    seed: int) -> list[int]:
    """Prioritize actual crop failures, then fill Mild and non-Mild quotas."""
    rng = np.random.default_rng(seed)
    failures = scan.loc[~scan.fov_ok, 'index'].to_numpy()
    selected: list[int] = []
    labels = scan.set_index('index').label.to_dict()
    for idx in rng.permutation(failures):
        idx = int(idx)
        if len(selected) >= problematic:
            break
        n_mild = sum(labels[i] == 1 for i in selected)
        if (labels[idx] == 1 and n_mild < mild) or (labels[idx] != 1 and len(selected)-n_mild < count-mild):
            selected.append(idx)
    for is_mild, quota in [(True, mild), (False, count-mild)]:
        pool = scan.loc[(scan.label == 1) == is_mild, 'index'].to_numpy()
        needed = quota - sum((labels[i] == 1) == is_mild for i in selected)
        available = np.setdiff1d(pool, selected)
        if len(available) < needed:
            raise ValueError('Not enough images for requested label quotas')
        selected.extend(int(i) for i in rng.choice(available, needed, replace=False))
    return selected


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('sl2026-retina-set-c'))
    p.add_argument('--splits', type=Path, default=Path('outputs/stage2/cv_splits.npz'))
    p.add_argument('--output', type=Path, default=Path('outputs/stage2/augmentation_audit'))
    p.add_argument('--fold', type=int, choices=range(5), default=0)
    p.add_argument('--size', type=int, default=448)
    p.add_argument('--count', type=int, default=30)
    p.add_argument('--mild', type=int, default=10)
    p.add_argument('--problematic', type=int, default=5)
    p.add_argument('--seed', type=int, default=2026)
    a = p.parse_args()
    if not (a.count > 0 and 0 <= a.mild <= a.count and 0 <= a.problematic <= a.count):
        p.error('Invalid sample quotas')
    df = pd.read_csv(a.root / 'labels.csv')
    indices = load_train_indices(a.root, a.splits, a.fold)
    baseline = PairedTransform(a.size, train=True, jitter=0.2)
    strong = PairedTransform(a.size, train=True, policy='strong')
    # Fail rather than overwrite an existing audit.
    a.output.mkdir(parents=True, exist_ok=False)
    scan = scan_fov(a.root, df, indices, strong)
    scan.to_csv(a.output / 'fov_scan.csv', index=False)
    scan.loc[~scan.fov_ok].to_csv(a.output / 'fov_failures.csv', index=False)
    selected = select_examples(scan, a.count, a.mild, a.problematic, a.seed)
    status = scan.set_index('index')
    report = []
    # Individual full-resolution panels plus pages of five examples.
    for offset in range(0, len(selected), 5):
        page = selected[offset:offset+5]
        fig, axes = plt.subplots(len(page), 4, figsize=(14, 3.8*len(page)), squeeze=False)
        for j, idx in enumerate(page):
            row = df.iloc[idx]
            with Image.open(a.root / row.image) as im:
                original, mask, detection = strong.prepare_with_detection(im.convert('RGB'))
            sample_seed = a.seed + idx
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(sample_seed)
                bi, bm, _ = baseline.geometry(original, mask)
                bi = baseline.photometry(bi)
                if detection.ok:
                    bi = restore_background(bi, bm)
                torch.manual_seed(sample_seed)
                si, sm, params = strong.geometry(original, mask)
                aligned = overlay_mask(si, sm)
                si = strong.photometry(si)
                if detection.ok:
                    si = restore_background(si, sm)
            ratio = retained_fov_ratio(mask, sm, params.scale)
            alert = not np.isfinite(ratio) or ratio < FOV_ALERT_THRESHOLD
            record = dict(index=idx, image=row.image, label=int(row.label), seed=sample_seed,
                          fov_ok=bool(status.loc[idx, 'fov_ok']), reason=status.loc[idx, 'reason'],
                          angle=params.angle, scale=params.scale, hflip=params.hflip, vflip=params.vflip,
                          pixels_before=int(np.count_nonzero(np.asarray(mask))),
                          pixels_after=int(np.count_nonzero(np.asarray(sm))), r_retained=ratio, alert=alert)
            report.append(record)
            images = [restore_background(original, mask), bi, si, aligned]
            titles = [f'{Path(row.image).name} | grade {row.label}\n{record["reason"]}', 'Baseline',
                      f'Strong | scale {params.scale:.3f}\nangle {params.angle:.1f} deg',
                      f'Geometric mask | retained {ratio:.3f}' + (' ALERT' if alert else '') + ('\nFull-canvas pooling' if not detection.ok else '')]
            for ax, image, title in zip(axes[j], images, titles):
                ax.imshow(image)
                ax.set_title(title, fontsize=10)
                ax.axis('off')
            single, single_axes = plt.subplots(1, 4, figsize=(16, 4.5))
            for ax, image, title in zip(single_axes, images, titles):
                ax.imshow(image)
                ax.set_title(title, fontsize=10)
                ax.axis('off')
            single.tight_layout()
            single.savefig(a.output / f'example_{idx:05d}_grade{row.label}.png', dpi=160)
            plt.close(single)
        fig.tight_layout()
        fig.savefig(a.output / f'page_{offset//5+1:02d}.png', dpi=140)
        plt.close(fig)
    results = pd.DataFrame(report)
    results.to_csv(a.output / 'audit.csv', index=False)
    alerts = results.loc[results.alert]
    alerts.to_csv(a.output / 'alerts.csv', index=False)
    print(f'Sampled {len(results)} images; Mild={sum(results.label == 1)}, '
          f'crop failures={sum(~results.fov_ok)}, alerts={len(alerts)}')
    print(alerts[['image', 'label', 'reason', 'scale', 'r_retained']].to_string(index=False))
    print(f'Outputs: {a.output}')


if __name__ == '__main__':
    main()
