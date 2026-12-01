"""Frozen SQRetNet inference protocol. No training, calibration, or model selection on test."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .audit_final import cm_metrics
from .dataset import PairedTransform, RetinaDataset
from .model_experimental import ExperimentalHRNet
from .model_hrnet import CHANNELS, HRNetClassifier
from .objectives import class_weights, make_head, probabilities
from .train import evaluate, load_fold, loader, scores, seed_everything

SPLIT_SHA = 'd41cc01a2a0017801d00a35587542611291b6e48d324ac08602b15e35158a8e1'
RUNS = (
    ('training_modern', 'C_global20'),
    ('training_modern', 'C_n30_multiattreg05_vqc'),
    ('training_modern', 'C_n30_multiattreg05_trig'),
    ('training_final', 'C_final_dino_vqc'),
    ('training_final', 'C_final_dino_trig'),
    ('training_large', 'C_large40_vqc'),
    ('training_large', 'C_large40_trig'),
    ('training_large', 'C_large40_linear_vqc'),
    ('training_large', 'C_large40_linear_trig'),
    ('training_large', 'C_large40_full_vqc'),
    ('training_large', 'C_large40_full_trig'),
    ('training_large', 'C_large40_focalrps_vqc'),
)
TTA = {'C_large40_vqc', 'C_large40_trig'}
PAIRS = (
    ('C_large40_vqc', 'C_large40_trig'),
    ('C_large40_linear_vqc', 'C_large40_linear_trig'),
    ('C_large40_full_vqc', 'C_large40_full_trig'),
    ('C_final_dino_vqc', 'C_final_dino_trig'),
    ('C_n30_multiattreg05_vqc', 'C_n30_multiattreg05_trig'),
    ('C_large40_vqc:tta8', 'C_large40_trig:tta8'),
    ('C_large40_vqc', 'C_final_dino_vqc'),
    ('C_large40_trig', 'C_final_dino_trig'),
    ('C_large40_focalrps_vqc', 'C_large40_vqc'),
)
METRICS = ('qwk', 'macro_f1', 'accuracy')


def digest(path: Path) -> str:
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def build_model(c: dict, checkpoint: Path, epoch: int, device: str) -> torch.nn.Module:
    seed_everything(c['seed'], c.get('deterministic', False))
    if c.get('experiment'):
        model = ExperimentalHRNet(c['experiment'], pretrained=False, head_norm=c['head_norm'])
    elif c.get('architecture', 'global') == 'global':
        model = HRNetClassifier(pretrained=False, head_norm=c['head_norm'])
        model.classifier = make_head(c['loss'], sum(CHANNELS))
    else:
        raise ValueError('Architecture outside frozen protocol')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    if state['epoch'] != epoch:
        raise ValueError(f'{checkpoint}: expected epoch {epoch}, found {state["epoch"]}')
    model.load_state_dict(state['ema'], strict=True)
    del state
    model = model.to(device).eval()
    if c.get('channels_last', False):
        model.backbone.to(memory_format=torch.channels_last)
    return model


def arguments(c: dict, workers: int, device: str) -> argparse.Namespace:
    return argparse.Namespace(batch_size=c['batch_size'], workers=workers, device=device,
                              pilot=False, pilot_batches=0, amp=c['amp'], loss=c['loss'],
                              channels_last=c.get('channels_last', False))


def native(model: torch.nn.Module, c: dict, indices: np.ndarray, train_labels: np.ndarray,
           a: argparse.Namespace) -> tuple[dict, dict]:
    ds = RetinaDataset(a.root, indices, PairedTransform(c['size'], train=False, clahe=c['clahe']))
    args = arguments(c, a.workers, a.device)
    weights = class_weights(torch.from_numpy(train_labels), c['class_weighting']).to(a.device)
    metric, data = evaluate(model, loader(ds, args, False, c['seed']), args, weights, torch.bfloat16)
    if not np.array_equal(data['indices'], indices):
        raise ValueError('Prediction indices differ from the frozen split')
    metric['loss'] = metric.pop('val_loss')
    return metric, data


@torch.inference_mode()
def tta8(model: torch.nn.Module, c: dict, indices: np.ndarray, a: argparse.Namespace) -> tuple[dict, dict]:
    # Same 8 rotations/reflections, probability averaging and decoder as audit_final.gpu_eval.
    ds = RetinaDataset(a.root, indices, PairedTransform(c['size'], train=False, clahe=c['clahe']))
    args = arguments(c, a.workers, a.device)
    parts, ys, ids = [], [], []
    for x, mask, y, idx in loader(ds, args, False, c['seed']):
        x, mask = x.to(a.device, non_blocking=True), mask.to(a.device, non_blocking=True)
        ps = []
        for flip in (False, True):
            xx = x.flip(-1) if flip else x
            mm = mask.flip(-1) if flip else mask
            for k in range(4):
                xt = torch.rot90(xx, k, (-2, -1)).contiguous(memory_format=torch.channels_last)
                mt = torch.rot90(mm, k, (-2, -1)).contiguous()
                with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=c['amp'] == 'bf16'):
                    o = model(xt, mt)
                ps.append(probabilities(o, c['loss']))
        parts.append(torch.stack(ps).mean(0).cpu().numpy())
        ys.append(y.numpy()); ids.append(idx.numpy())
    p, y, ii = np.concatenate(parts), np.concatenate(ys), np.concatenate(ids)
    if not np.array_equal(ii, indices) or not np.isfinite(p).all():
        raise ValueError('Invalid TTA predictions')
    h = (p[:, ::-1].cumsum(1)[:, ::-1][:, 1:] >= .5).sum(1)
    q = p @ np.arange(5)
    return scores(y, h, q), dict(indices=ii, labels=y, predictions=h, ordinal_scores=q, probabilities=p)


def bootstrap(y: np.ndarray, groups: np.ndarray, preds: dict[str, np.ndarray],
              n: int = 10000) -> tuple[pd.DataFrame, pd.DataFrame]:
    names = list(preds)
    _, g = np.unique(groups, return_inverse=True)
    ng = int(g.max()) + 1
    mat = np.concatenate([np.bincount(g * 25 + y * 5 + preds[name], minlength=ng * 25).reshape(ng, 25)
                          for name in names], axis=1).astype(np.float32)
    rng = np.random.default_rng(2026)
    samples = []
    for start in range(0, n, 128):
        b = min(128, n-start)
        ix = rng.integers(0, ng, (b, ng))
        cnt = np.bincount((ix + np.arange(b)[:, None] * ng).ravel(), minlength=b * ng).reshape(b, ng).astype(np.float32)
        samples.append(cm_metrics((cnt @ mat).reshape(b, len(names), 5, 5)))
    boot = np.concatenate(samples)
    actual = cm_metrics(mat.sum(0).reshape(len(names), 5, 5))
    lookup = {name: i for i, name in enumerate(names)}
    individual, contrasts = [], []
    for i, name in enumerate(names):
        for j, metric in enumerate(METRICS):
            lo, hi = np.quantile(boot[:, i, j], [.025, .975])
            individual.append(dict(run=name, metric=metric, value=actual[i,j], ci_low=lo, ci_high=hi))
    pairs = list(PAIRS)
    if 'C_large40_focalrps_vqc_ep20' in lookup:
        pairs.append(('C_large40_focalrps_vqc_ep20', 'C_large40_focalrps_vqc'))
    for x, z in pairs:
        if x not in lookup or z not in lookup:
            continue
        i, k = lookup[x], lookup[z]
        for j, metric in enumerate(METRICS):
            lo, hi = np.quantile(boot[:,i,j]-boot[:,k,j], [.025,.975])
            contrasts.append(dict(model=x, control=z, metric=metric, delta=actual[i,j]-actual[k,j], ci_low=lo, ci_high=hi))
    return pd.DataFrame(individual), pd.DataFrame(contrasts)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('sl2026-retina-set-c'))
    p.add_argument('--splits', type=Path, default=Path('outputs/stage2/cv_splits.npz'))
    p.add_argument('--runs-root', type=Path, default=Path('outputs/stage2'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--snapshot', type=Path, help='Optional, explicitly frozen epoch-20 Focal/RPS checkpoint')
    p.add_argument('--workers', type=int, default=10)
    p.add_argument('--device', default='cuda')
    p.add_argument('--confirm-fixed-protocol', action='store_true', required=True)
    a = p.parse_args()
    if not a.device.startswith('cuda') or not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('This protocol requires a BF16-capable CUDA GPU (original environment recommended)')
    if digest(a.splits) != SPLIT_SHA:
        raise ValueError('Wrong split file; do not regenerate it')
    tr, va, train_labels = load_fold(a.root, a.splits, 0)
    with np.load(a.splits, allow_pickle=False) as z:
        test = z['test'].copy()
    df = pd.read_csv(a.root/'labels.csv')
    if (len(tr), len(va), len(test)) != (7200,1800,1000):
        raise ValueError('Unexpected split sizes')
    entries = [(name, a.runs_root/batch/name, a.runs_root/batch/name/'last.pt', False) for batch,name in RUNS]
    if a.snapshot is not None:
        entries.append(('C_large40_focalrps_vqc_ep20', a.runs_root/'training_large/C_large40_focalrps_vqc', a.snapshot, True))
    plan = []
    for name, run, ckpt, snapshot in entries:
        c = json.loads((run/'config.json').read_text())
        m = json.loads((run/'metrics.json').read_text())
        if c['fold'] != 0 or c['seed'] != 42 or c['pilot'] or c['split_sha256'] != SPLIT_SHA or m['checkpoint'] != 'final_ema' or c['amp'] != 'bf16':
            raise ValueError(f'{name}: unexpected run protocol')
        epoch = 20 if snapshot else c['epochs']
        plan.append(dict(name=name, run=str(run), checkpoint=str(ckpt), checkpoint_sha256=digest(ckpt), config_sha256=digest(run/'config.json'), config=c, epoch=epoch, snapshot=snapshot, tta8=name in TTA))
    a.output.mkdir(parents=True, exist_ok=False)
    write_json(a.output/'protocol.json', dict(split_sha256=SPLIT_SHA, labels_sha256=digest(a.root/'labels.csv'),
        models=plan, primary_pair=PAIRS[0], metric='qwk', resamples=10000, seed=2026,
        test_history='Stage-2 held-out; Stage-1 prior use unresolved; no claim of untouched external test',
        tta='fixed 8 rotations/reflections, only baseline Large pair',
        selection='no test-based selection, threshold tuning or recalibration'))
    # Validate all checkpoints on the original validation fold BEFORE any test inference.
    checks = []
    for entry in plan:
        name, run, ckpt, c, epoch = entry['name'], Path(entry['run']), Path(entry['checkpoint']), entry['config'], entry['epoch']
        model = build_model(c, ckpt, epoch, a.device)
        metric, data = native(model, c, va, train_labels, a)
        if not np.array_equal(data['labels'], df.label.to_numpy()[va]):
            raise ValueError('Validation labels mismatch')
        if entry['snapshot']:
            hist = pd.read_csv(run/'history.csv')
            expected = hist.loc[hist.epoch == epoch].iloc[0]
            for k in METRICS:
                if abs(metric[k]-expected['ema_'+k]) > 1e-10:
                    raise ValueError(f'{name}: epoch-20 validation {k} not reproduced')
        else:
            with np.load(run/'predictions.npz', allow_pickle=False) as z:
                if not np.array_equal(data['indices'], z['indices']) or not np.array_equal(data['labels'], z['labels']) or not np.array_equal(data['predictions'], z['predictions']):
                    raise ValueError(f'{name}: saved validation decisions not reproduced')
        checks.append(dict(run=name, epoch=epoch, metrics=metric))
        write_json(a.output/'preflight.json', checks)
        print('PREFLIGHT PASS', name, metric['qwk'], flush=True)
        del model; gc.collect(); torch.cuda.empty_cache()
    write_json(a.output/'status.json', dict(preflight='passed', test='started', completed=[]))
    summary, preds = [], {}
    y = df.label.to_numpy()[test]
    for entry in plan:
        name, ckpt, c, epoch = entry['name'], Path(entry['checkpoint']), entry['config'], entry['epoch']
        if digest(ckpt) != entry['checkpoint_sha256']:
            raise ValueError(f'{name}: checkpoint changed after freeze')
        model = build_model(c, ckpt, epoch, a.device)
        for mode in ('native','tta8') if entry['tta8'] else ('native',):
            metric, data = native(model,c,test,train_labels,a) if mode=='native' else tta8(model,c,test,a)
            if not np.array_equal(data['labels'], y):
                raise ValueError('Test labels mismatch')
            key = name if mode == 'native' else name+':'+mode
            dest = a.output/(name+'__'+mode)
            dest.mkdir(); np.savez_compressed(dest/'predictions.npz', **data); write_json(dest/'metrics.json',metric)
            preds[key] = data['predictions'].astype(np.int64)
            summary.append(dict(run=name,mode=mode,epoch=epoch,**{k:metric[k] for k in (*METRICS,'auc_0_vs_1')}))
            pd.DataFrame(summary).to_csv(a.output/'summary.csv',index=False)
            write_json(a.output/'status.json',dict(preflight='passed',test='started',completed=list(preds)))
            print('TEST', key, metric['qwk'], flush=True)
        del model; gc.collect(); torch.cuda.empty_cache()
    ci, contrasts = bootstrap(y,df.group.to_numpy()[test],preds)
    ci.to_csv(a.output/'intervals.csv',index=False); contrasts.to_csv(a.output/'contrasts.csv',index=False)
    write_json(a.output/'status.json', dict(preflight='passed',test='completed',completed=list(preds),resamples=10000))


if __name__ == '__main__':
    main()
