"""Fixed-epoch HRNet fold training; the reserved test is never evaluated."""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import time
import warnings
from pathlib import Path
import logging

logging.getLogger("timm.models._builder").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader

from .dataset import PairedTransform, RetinaDataset
from .model_hrnet import HRNetClassifier, CHANNELS
from .objectives import CoralHead, class_weights, make_head, objective, predict, probabilities, sample_weights


def seed_everything(seed: int, deterministic: bool) -> None:
    if deterministic:
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = deterministic
    torch.use_deterministic_algorithms(deterministic, warn_only=True)


def seed_worker(worker_id: int) -> None:
    import cv2
    cv2.setNumThreads(0)
    random.seed(torch.initial_seed() % (2**32))
    np.random.seed(torch.initial_seed() % (2**32))


def load_fold(root: Path, splits: Path, fold: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    path = root / 'labels.csv'
    df = pd.read_csv(path)
    with np.load(splits, allow_pickle=False) as data:
        if str(data['labels_sha256'].item()) != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError('labels.csv changed since CV split creation')
        tr, va, dev, test = (data[k].copy() for k in (f'train_{fold}', f'val_{fold}', 'development', 'test'))
    if not np.array_equal(np.sort(np.concatenate((tr, va))), np.sort(dev)):
        raise ValueError('Fold does not partition development')
    if not np.array_equal(np.sort(np.concatenate((dev, test))), np.arange(len(df))):
        raise ValueError('Development and test do not partition the dataset')
    groups = df.group.to_numpy()
    if set(groups[tr]) & set(groups[va]) or set(groups[dev]) & set(groups[test]):
        raise ValueError('Group leakage')
    return tr, va, df.label.to_numpy()[tr].astype(np.int64)


def lr_factor(step: int, total: int, warmup: int, floor: float = .01) -> float:
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup - 1)
    return floor + (1 - floor) * .5 * (1 + math.cos(math.pi * min(1., progress)))


def ordinal_score(output: torch.Tensor, loss: str, classifier: nn.Module) -> torch.Tensor:
    """Continuous ranking score, independent of hard prediction thresholds."""
    output = output.float()
    if loss in ('ce', 'ce_rps', 'focal_rps', 'balanced', 'corn'):
        return (probabilities(output, loss) * torch.arange(5, device=output.device)).sum(dim=1)
    if loss == 'mse':
        return output.squeeze(-1)
    if loss in ('coral', 'coral_nll'):
        if not isinstance(classifier, CoralHead):
            raise TypeError('Expected CoralHead for CORAL score')
        # logit_0 = shared_score - first_cutpoint; invert the same forward pass.
        return output[:, 0] + classifier.first.float()
    raise ValueError(loss)


def auc_0_vs_1(y: np.ndarray, ordinal: np.ndarray) -> float | None:
    selected = (y == 0) | (y == 1)
    if np.unique(y[selected]).size != 2:
        return None  # e.g. a tiny pilot contains only one of the two grades
    return float(roc_auc_score(y[selected], ordinal[selected]))


def train_eval_indices(tr: np.ndarray, labels: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Fixed image-stratified sample of the fold train partition only."""
    if not 0 < n <= len(tr):
        raise ValueError('Invalid clean train subset size')
    if n == len(tr):
        return np.random.default_rng(seed).permutation(tr)
    subset, _ = train_test_split(tr, train_size=n, stratify=labels, random_state=seed)
    return np.asarray(subset, dtype=np.int64)


def scores(y: np.ndarray, pred: np.ndarray, ordinal: np.ndarray) -> dict:
    labels = list(range(5))
    qwk = float(cohen_kappa_score(y, pred, labels=labels, weights='quadratic'))
    rec = recall_score(y, pred, labels=labels, average=None, zero_division=0)
    return dict(accuracy=float(accuracy_score(y, pred)), macro_f1=float(f1_score(y, pred, labels=labels, average='macro', zero_division=0)),
                qwk=qwk if math.isfinite(qwk) else None, auc_0_vs_1=auc_0_vs_1(y, ordinal), recall=rec.tolist(),
                confusion=confusion_matrix(y, pred, labels=labels).tolist())


def loader(ds: RetinaDataset, args: argparse.Namespace, train: bool, seed: int) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=args.batch_size, shuffle=train, num_workers=args.workers,
                      pin_memory=args.device.startswith('cuda'), generator=generator, worker_init_fn=seed_worker,
                      drop_last=train)


def parameter_groups(module: nn.Module, lr: float, weight_decay: float, name: str) -> list[dict]:
    groups = []
    for decay, wd in ((True, weight_decay), (False, 0.0)):
        params = [p for p in module.parameters() if p.requires_grad and (p.ndim > 1) == decay]
        if params:
            groups.append(dict(params=params, lr=lr, base_lr=lr, weight_decay=wd,
                               group_name=f'{name}_{"decay" if decay else "no_decay"}'))
    return groups


def loss_weight_sum(y: torch.Tensor, loss: str, weights: torch.Tensor) -> float:
    w = sample_weights(y, loss, weights)
    if loss == 'corn':
        w = w * (y+1).clamp_max(4)
    return w.sum().item()


def train_epoch(model: nn.Module, ema, batches: DataLoader, optimizer: torch.optim.Optimizer,
                scaler, args: argparse.Namespace, weights: torch.Tensor, epoch: int,
                steps: int, amp_dtype: torch.dtype, ema_updates: int = 0) -> dict:
    model.train()
    if args.freeze_bn:
        for module in model.backbone.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
    losses = 0.
    main_losses = 0.
    aux_losses = 0.
    weight_sum = 0.
    start = time.perf_counter()
    grad_norms: list[float] = []
    initial_stats: dict = {}
    diag_rows: list[dict[str, float]] = []
    def capture_features(_module, inputs, output):
        for prefix, tensor in (('pooled', inputs[0]), ('head_input', output)):
            t = tensor.detach().float()
            initial_stats.update({f'{prefix}_mean': t.mean().item(),
                                  f'{prefix}_std': t.std(unbiased=False).item(),
                                  f'{prefix}_l2_mean': t.norm(dim=-1).mean().item(),
                                  f'{prefix}_abs_max': t.abs().max().item()})
    for batch_id, (x, mask, y, _) in enumerate(batches):
        if batch_id >= steps:
            break
        x = x.to(args.device, non_blocking=True, memory_format=torch.channels_last if args.channels_last else torch.contiguous_format)
        mask, y = (t.to(args.device, non_blocking=True) for t in (mask, y))
        factor = lr_factor(epoch * steps + batch_id, args.epochs * steps, args.warmup * steps)
        for group in optimizer.param_groups:
            group['lr'] = group['base_lr'] * factor
        optimizer.zero_grad(set_to_none=True)
        sample_diag = hasattr(model, 'collect_diagnostics') and (batch_id == 0 or (batch_id + 1) % 25 == 0)
        if hasattr(model, 'collect_diagnostics'):
            model.collect_diagnostics = sample_diag
            model.diagnostics.clear()
        handle = model.head_norm.register_forward_hook(capture_features) if epoch == 0 and batch_id == 0 else None
        try:
            with torch.autocast(device_type='cuda', dtype=amp_dtype, enabled=args.amp != 'off' and args.device.startswith('cuda')):
                output = model(x, mask)
                loss = objective(output, y, args.loss, weights)
                main_loss = loss
                auxiliary_loss = None
                global_aux_loss = None
                if getattr(model, 'aux_output', None) is not None:
                    auxiliary_loss = objective(model.aux_output, y, args.loss, weights)
                    aux_weight = model.spec.auxiliary
                    if getattr(model.spec, 'aux_decay', False):
                        progress = (epoch * steps + batch_id) / max(args.epochs * steps - 1, 1)
                        aux_weight *= .5 * (1 + math.cos(math.pi * progress))
                    if getattr(model, 'global_aux_output', None) is not None:
                        global_aux_loss = objective(model.global_aux_output, y, args.loss, weights)
                        model.global_aux_output = None
                        if getattr(model.spec, 'dynamic', False):
                            with torch.no_grad():
                                observed = torch.stack((global_aux_loss, auxiliary_loss)).detach().float()
                                if not bool(model.aux_initial.any()):
                                    model.aux_initial.copy_(observed.clamp_min(1e-6))
                                    model.aux_ema.copy_(observed)
                                else:
                                    model.aux_ema.lerp_(observed, .05)
                                relative = model.aux_ema / model.aux_initial
                                fraction = (relative[0] / relative.sum().clamp_min(1e-6)).clamp(.2, .8)
                            global_weight = .5 * fraction
                            aux_weight = .5 * (1-fraction)
                        else:
                            global_weight = .25
                        loss = loss + global_weight * global_aux_loss
                        # Gradient diagnostic on the shared fused representation, not a full-backbone PCGrad step.
                        if sample_diag and model.gradient_probe is not None:
                            gg = torch.autograd.grad(global_aux_loss, model.gradient_probe, retain_graph=True)[0].detach().float().flatten()
                            gr = torch.autograd.grad(auxiliary_loss, model.gradient_probe, retain_graph=True)[0].detach().float().flatten()
                            model.diagnostics.update(aux_global_grad_norm=gg.norm(), aux_regional_grad_norm=gr.norm(),
                                aux_grad_cosine=torch.dot(gg, gr)/(gg.norm()*gr.norm()).clamp_min(1e-12),
                                global_aux_weight=torch.as_tensor(global_weight, device=y.device),
                                regional_aux_weight=torch.as_tensor(aux_weight, device=y.device),
                                global_aux_loss=global_aux_loss.detach())
                            model.gradient_probe = None
                            del gg, gr
                    loss = loss + aux_weight * auxiliary_loss
                    model.aux_output = None
        finally:
            if handle is not None:
                handle.remove()
        if handle is not None:
            initial_stats['initial_output_abs_max'] = output.detach().float().abs().max().item()
            initial_stats['initial_loss'] = loss.detach().item()
            print('Initial features (train mode, before first update):', json.dumps(initial_stats), flush=True)
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite training loss')
        scaler.scale(loss).backward()
        if scaler.is_enabled():
            scaler.unscale_(optimizer)
        if sample_diag:
            def module_grad_norm(module: nn.Module) -> torch.Tensor:
                norms = [p.grad.detach().float().norm() for p in module.parameters() if p.grad is not None]
                return torch.stack(norms).norm() if norms else torch.zeros((), device=output.device)
            stats = dict(model.diagnostics)
            stats['projection_grad_norm'] = module_grad_norm(model.projection)
            stats['transform_grad_norm'] = module_grad_norm(model.regional_transform)
            if getattr(args, 'experiment', None) and hasattr(model.classifier.score, 'global_readout'):
                stats['global_readout_grad_norm'] = module_grad_norm(model.classifier.score.global_readout)
                stats['regional_readout_grad_norm'] = module_grad_norm(model.classifier.score.regional_readout)
            vals = torch.stack([t.float() for t in stats.values()]).cpu().tolist()
            if not all(math.isfinite(v) for v in vals):
                raise FloatingPointError('Non-finite regional diagnostic')
            diag_rows.append(dict(zip(stats, vals)))
            model.collect_diagnostics = False
            model.diagnostics.clear()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.clip_norm, error_if_nonfinite=not scaler.is_enabled())
        grad_norms.append(float(grad.item()))
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= old_scale:
            ema_updates += 1
            if args.ema_warmup:
                ema.update(model, step=ema_updates)
            else:
                ema.update(model)
        batch_weight = loss_weight_sum(y, args.loss, weights)
        losses += loss.detach().item() * batch_weight
        if getattr(args, 'experiment', None):
            main_losses += main_loss.detach().item()*batch_weight
            if auxiliary_loss is not None:
                aux_losses += auxiliary_loss.detach().item()*batch_weight
        weight_sum += batch_weight
        if batch_id == 0 or (batch_id + 1) % args.log_every == 0:
            print(f'Epoch {epoch+1} step {batch_id+1}/{steps} loss={loss.item():.4f} grad={grad.item():.3f} lr={optimizer.param_groups[0]["lr"]:.2e}', flush=True)
    finite_norms = np.asarray([g for g in grad_norms if math.isfinite(g)])
    return {'epoch': epoch + 1, 'train_loss': losses / weight_sum, 'seconds': time.perf_counter() - start,
            'backbone_lr': args.backbone_lr * factor, 'head_lr': args.head_lr * factor,
            'ema_updates': ema_updates,
            'clip_norm': args.clip_norm,
            'grad_norm_median': float(np.median(finite_norms)) if finite_norms.size else None,
            'grad_norm_p95': float(np.quantile(finite_norms, .95)) if finite_norms.size else None,
            'grad_clip_fraction': float(np.mean(finite_norms > args.clip_norm)) if finite_norms.size else None,
            'nonfinite_grad_steps': len(grad_norms) - int(finite_norms.size),
            **({'train_main_loss':main_losses/weight_sum,
                'train_aux_loss':aux_losses/weight_sum,
                **({'aux_weight_last':aux_weight} if getattr(model.spec,'aux_decay',False) else {}),
                **{'lr_'+g['group_name']:g['lr'] for g in optimizer.param_groups}} if getattr(args,'experiment',None) else {}),
            **initial_stats,
            **({'diag_batches': len(diag_rows), **{
                'diag_'+k: (max(r[k] for r in diag_rows) if k.endswith('_max') else
                            float(np.mean([r[k] for r in diag_rows])))
                for k in diag_rows[0]}} if diag_rows else {})}


@torch.inference_mode()
def evaluate(model: nn.Module, batches: DataLoader, args: argparse.Namespace,
             weights: torch.Tensor, amp_dtype: torch.dtype) -> tuple[dict, dict]:
    model.eval()
    yy, pp, ids, raw, ordinal = [], [], [], [], []
    loss_sum = 0.
    weight_sum = 0.
    for i, (x, mask, y, idx) in enumerate(batches):
        if args.pilot and i >= args.pilot_batches:
            break
        x = x.to(args.device, non_blocking=True, memory_format=torch.channels_last if args.channels_last else torch.contiguous_format)
        mask, y = (t.to(args.device, non_blocking=True) for t in (mask, y))
        with torch.autocast(device_type='cuda', dtype=amp_dtype, enabled=args.amp != 'off' and args.device.startswith('cuda')):
            output = model(x, mask)
            loss = objective(output, y, args.loss, weights)
        if not torch.isfinite(output).all() or not torch.isfinite(loss):
            raise FloatingPointError('Non-finite evaluation output')
        batch_weight = loss_weight_sum(y, args.loss, weights)
        loss_sum += loss.item() * batch_weight
        weight_sum += batch_weight
        yy.append(y.cpu().numpy()); pp.append(predict(output, args.loss).cpu().numpy())
        ids.append(idx.numpy()); raw.append(output.float().cpu().numpy())
        ordinal.append(ordinal_score(output, args.loss, model.classifier).cpu().numpy())
    y, pred, ranking = np.concatenate(yy), np.concatenate(pp), np.concatenate(ordinal)
    result = scores(y, pred, ranking)
    result['val_loss'] = loss_sum / weight_sum
    return result, dict(indices=np.concatenate(ids), labels=y, predictions=pred, outputs=np.concatenate(raw), ordinal_scores=ranking)


def run_directory(args: argparse.Namespace, config: dict) -> Path:
    """Stable config ID for resume; explicit names never overwrite existing runs."""
    if args.run_name is not None:
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,95}', args.run_name):
            raise ValueError('Invalid --run-name (use letters, digits, dots, underscores, hyphens)')
        name = args.run_name
    else:
        mutable = {'output', 'workers', 'device', 'log_every', 'eval_every', 'run_name'}
        identity = {k: v for k, v in config.items() if k not in mutable}
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
        name = (f'{"pilot_" if args.pilot else ""}hrnet_{args.size}_{args.loss}'
                f'_fold{args.fold}_seed{args.seed}_ep{args.epochs}_wd{args.weight_decay:g}_{digest}')
    return args.output / name


def atomic_save(data: dict, path: Path) -> None:
    tmp = path.with_suffix('.tmp')
    torch.save(data, tmp)
    tmp.replace(path)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('sl2026-retina-set-c'))
    p.add_argument('--splits', type=Path, default=Path('outputs/stage2/cv_splits.npz'))
    p.add_argument('--output', type=Path, default=Path('outputs/stage2/training'))
    p.add_argument('--run-name', help='Explicit unique experiment name; use the same name to resume')
    p.add_argument('--fold', type=int, choices=range(5), default=0)
    p.add_argument('--size', type=int, choices=(384, 448), default=448)
    p.add_argument('--loss', choices=('ce', 'mse', 'coral', 'ce_rps', 'focal_rps', 'corn', 'coral_nll', 'balanced'), default='ce')
    p.add_argument('--architecture', choices=('global', 'spatial_linear', 'spatial_mlp', 'spatial_trig', 'spatial_vqc', 'residual_linear', 'residual_mlp', 'residual_trig', 'residual_vqc'), default='global')
    p.add_argument('--head-norm', choices=('none', 'layer'), default='none')
    p.add_argument('--class-weighting', choices=('none', 'sqrt', 'balanced'), default='sqrt')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--warmup', type=int, default=5)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--backbone-lr', type=float, default=1e-4)
    p.add_argument('--head-lr', type=float, default=1e-3)
    p.add_argument('--weight-decay', type=float, default=1e-4)
    p.add_argument('--clip-norm', type=float, default=5.0, help='Maximum global L2 gradient norm (positive and finite)')
    p.add_argument('--ema-decay', type=float, default=.999)
    p.add_argument('--ema-warmup', action='store_true', help='Ramp up EMA decay using successful optimizer steps')
    p.add_argument('--augmentation', choices=('baseline', 'strong'), default='baseline')
    p.add_argument('--train-eval-seed', type=int, default=2026, help='Fixed subset RNG, independent of training seed')
    p.add_argument('--jitter', type=float, default=.2)
    p.add_argument('--clahe', action='store_true')
    p.add_argument('--freeze-bn', action=argparse.BooleanOptionalAction, default=None)
    p.add_argument('--amp', choices=('auto','bf16','fp16','off'), default='auto')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--deterministic', action='store_true')
    p.add_argument('--pilot', action='store_true', help='Limited batches; not a CV result')
    p.add_argument('--pilot-batches', type=int, default=10)
    p.add_argument('--log-every', type=int, default=25)
    p.add_argument('--eval-every', type=int, default=5, help='Diagnostic outer validation interval; 0 disables intermediate evaluation')
    p.add_argument('--resume', action='store_true', help='Resume at last completed epoch with compatible training config')
    p.add_argument('--allow-nonexact-resume', action='store_true', help='Allow worker/device changes with warning')
    p.add_argument('--experiment', help='Experimental CORAL head preset; legacy architecture unaffected')
    p.add_argument('--global-checkpoint', type=Path, help='Completed same-fold global CORAL last.pt, for boost only')
    p.add_argument('--channels-last', action='store_true', help='Use channels-last memory format for HRNet')
    p.add_argument('--save-every', type=int, default=1, help='Checkpoint interval in epochs; final is always saved')
    a = p.parse_args()
    if a.save_every < 1:
        p.error('--save-every must be positive')
    spec = None
    if a.experiment:
        from .model_experimental import spec_for
        try:
            spec = spec_for(a.experiment)
        except ValueError as exc:
            p.error(str(exc))
        if a.loss != getattr(spec, 'loss', 'coral') or a.architecture != 'global':
            p.error('Loss must match experimental preset and architecture must be global')
        if (spec.topology == 'boost') != (a.global_checkpoint is not None):
            p.error('Boost requires --global-checkpoint; other presets do not accept it')
    elif a.global_checkpoint is not None:
        p.error('--global-checkpoint requires a boost experiment')
    if (a.loss == 'balanced') != (a.class_weighting == 'balanced'):
        p.error('Balanced Softmax requires --loss balanced --class-weighting balanced')
    if not (0 <= a.warmup < a.epochs and a.batch_size > 0 and a.workers >= 0 and a.pilot_batches > 0 and a.log_every > 0 and a.eval_every >= 0 and 0 <= a.ema_decay < 1):
        p.error('Invalid epochs/warmup, batch, workers, pilot batches, log interval or EMA')
    if not 0 <= a.train_eval_seed < 2**32:
        p.error('--train-eval-seed must be in [0, 2**32)')
    if not math.isfinite(a.clip_norm) or a.clip_norm <= 0:
        p.error('--clip-norm must be positive and finite')
    if a.freeze_bn is None:
        a.freeze_bn = a.batch_size < 16
    if not a.device.startswith('cuda'):
        a.amp = 'off'
    elif not torch.cuda.is_available():
        p.error('CUDA requested but unavailable')
    elif a.amp == 'auto':
        a.amp = 'bf16' if torch.cuda.is_bf16_supported() else 'fp16'
    if a.amp == 'bf16' and not torch.cuda.is_bf16_supported():
        p.error('BF16 not supported')
    amp_dtype = torch.bfloat16 if a.amp == 'bf16' else torch.float16
    seed_everything(a.seed, a.deterministic)
    tr, va, labels = load_fold(a.root, a.splits, a.fold)
    weights = class_weights(torch.from_numpy(labels), a.class_weighting).to(a.device)
    clean_indices = train_eval_indices(tr, labels, len(va), a.train_eval_seed)
    train_ds = RetinaDataset(a.root, tr, PairedTransform(a.size, train=True, clahe=a.clahe, jitter=a.jitter, policy=a.augmentation))
    eval_transform = PairedTransform(a.size, train=False, clahe=a.clahe)
    val_ds = RetinaDataset(a.root, va, eval_transform)
    train_eval_ds = RetinaDataset(a.root, clean_indices, eval_transform)
    config = {k: str(v) if isinstance(v, Path) else v for k,v in vars(a).items() if k not in ('resume', 'allow_nonexact_resume')}
    if a.save_every == 1:
        config.pop('save_every', None)
    if not a.channels_last:
        config.pop('channels_last', None)
    if not a.experiment:
        config.pop('experiment'); config.pop('global_checkpoint')
    if a.architecture == 'global':
        config.pop('architecture')  # preserve legacy global run identity and resume
    else:
        config['spatial_protocol'] = 'grid4_valid_meanmax_ln_angle4_prob16_v1'
        if a.architecture.startswith('residual_'):
            config['residual_protocol'] = 'global_concat_zero_regional_readout_v2'
        if a.architecture.endswith('_vqc'):
            config['quantum_protocol'] = 'ry_encoding_rx_ry_ring_cnot_depth2_v1'
    if spec is not None:
        from dataclasses import asdict
        config['experimental_protocol'] = 'sqret_experimental_v1'
        config['experimental_spec'] = asdict(spec)
        if a.experiment.startswith('n30_'):
            config['experimental_protocol'] = 'sqret_night_spatial_v1'
            config['experimental_spec']['grids'] = list(spec.grids)
        if a.experiment.startswith('final_'):
            config['experimental_protocol'] = 'sqret_final_v1'
            config['experimental_spec']['grids'] = list(spec.grids)
            if spec.backbone != 'hrnet':
                from .model_dino import backbone_info
                model_name, sha, _, _ = backbone_info(spec.backbone)
                config['backbone_checkpoint'] = model_name
                config['backbone_checkpoint_sha256'] = sha
                config['adapter_lr'] = a.head_lr
        if a.global_checkpoint:
            base_config = json.loads((a.global_checkpoint.parent/'config.json').read_text())
            base_metrics = json.loads((a.global_checkpoint.parent/'metrics.json').read_text())
            expected = {'loss':'coral', 'fold':a.fold, 'seed':a.seed, 'size':a.size,
                        'head_norm':a.head_norm, 'pilot':False,
                        'split_sha256':hashlib.sha256(a.splits.read_bytes()).hexdigest()}
            if (any(base_config.get(k) != v for k,v in expected.items()) or
                base_config.get('architecture','global') != 'global' or base_config.get('experiment') or
                base_metrics.get('checkpoint') != 'final_ema' or a.global_checkpoint.name != 'last.pt'):
                raise ValueError('Boost source must be a completed matching global CORAL fold/seed')
            config['global_checkpoint_sha256'] = hashlib.sha256(a.global_checkpoint.read_bytes()).hexdigest()
    config['train_eval_indices'] = clean_indices.tolist()
    config['fov_fallback'] = 'full_canvas_v1'
    if a.loss == 'mse':
        config['mse_init'] = 'normal_std_1e-3_weighted_bias_v1'
    config['split_sha256'] = hashlib.sha256(a.splits.read_bytes()).hexdigest()
    import timm
    from timm.utils import ModelEmaV3
    config.update(torch_version=str(torch.__version__), timm_version=timm.__version__)
    out = run_directory(a, config)
    name = out.name
    if a.resume:
        previous = json.loads((out/'config.json').read_text())
        # Legacy runs used a fixed clipping threshold of 5.0.
        previous.setdefault('clip_norm', 5.0)
        changed = {k for k in previous.keys() | config.keys() if previous.get(k) != config.get(k)}
        nonexact = changed & {'workers', 'device'}
        incompatible = changed - {'log_every', 'eval_every', 'workers', 'device'}
        if incompatible:
            raise ValueError(f'Resume training configuration differs: {sorted(incompatible)}')
        if nonexact and not a.allow_nonexact_resume:
            raise ValueError(f'Resume changes {sorted(nonexact)}; use --allow-nonexact-resume explicitly')
        if nonexact:
            warnings.warn(f'Non-exact resume: changed {sorted(nonexact)}; augmentation/numerics may differ')
        if changed:
            with (out/'resume_changes.jsonl').open('a') as f:
                f.write(json.dumps({k: [previous.get(k), config.get(k)] for k in sorted(changed)}) + '\n')
            (out/'config.json').write_text(json.dumps(config, indent=2))
    else:
        out.mkdir(parents=True, exist_ok=False)
        (out/'config.json').write_text(json.dumps(config, indent=2))
    if spec is not None:
        from .model_experimental import ExperimentalHRNet
        model = ExperimentalHRNet(a.experiment, pretrained=not (a.resume or a.global_checkpoint), head_norm=a.head_norm)
        if a.global_checkpoint and not a.resume:
            state = torch.load(a.global_checkpoint, map_location='cpu', weights_only=True)
            if state['epoch'] != base_config['epochs']:
                raise ValueError('Boost source checkpoint is incomplete')
            model.load_global(state['ema'])
        print('Trainable head parameters:', sum(p.numel() for n,p in model.named_parameters() if not n.startswith('backbone.') and p.requires_grad), flush=True)
    elif a.architecture == 'global':
        model = HRNetClassifier(pretrained=not a.resume, head_norm=a.head_norm)
        model.classifier = make_head(a.loss, sum(CHANNELS))
    else:
        from .model_spatial import SpatialHRNetClassifier
        model = SpatialHRNetClassifier(a.architecture, a.loss, pretrained=not a.resume, head_norm=a.head_norm)
        print('Trainable head parameters:', sum(p.numel() for n,p in model.named_parameters() if not n.startswith('backbone.') and p.requires_grad), flush=True)
    if a.loss == 'mse' and not a.resume:
        y_train = torch.from_numpy(labels).to(a.device)
        w_train = weights[y_train]
        with torch.no_grad():
            # Keep initial regression outputs close to the weighted label mean.
            # A small nonzero weight also allows backbone gradients on step 1.
            if a.architecture.startswith('residual_'):
                nn.init.normal_(model.classifier.weight[:, :sum(CHANNELS)], mean=0.0, std=1e-3)
            else:
                nn.init.normal_(model.classifier.weight, mean=0.0, std=1e-3)
            model.classifier.bias.fill_(((w_train * y_train.float()).sum() / w_train.sum()).item())
    model = model.to(a.device)
    if a.channels_last:
        model.backbone.to(memory_format=torch.channels_last)
    print(f'Channels last: {a.channels_last}', flush=True)
    ema = ModelEmaV3(model, decay=a.ema_decay, exclude_buffers=False, use_warmup=a.ema_warmup)
    ema.module.eval()
    if spec is not None:
        from .model_experimental import SplitScore
        groups = [*parameter_groups(model.backbone, a.backbone_lr, a.weight_decay, 'backbone'),
                  *parameter_groups(model.head_norm, a.head_lr, a.weight_decay, 'head_norm'),
                  *parameter_groups(model.projection, a.head_lr, a.weight_decay, 'projection'),
                  *parameter_groups(model.regional_transform, a.head_lr*spec.transform_lr_factor, a.weight_decay, 'regional_transform'),
                  *parameter_groups(model.attention_readout, a.head_lr, a.weight_decay, 'attention'),
                  *parameter_groups(model.aux_classifier, a.head_lr, a.weight_decay, 'auxiliary')]
        if a.experiment.startswith('final_'):
            if spec.backbone != 'hrnet':
                groups = [g for g in groups if not g['group_name'].startswith('backbone_')]
                groups += parameter_groups(model.backbone.encoder, a.backbone_lr, a.weight_decay, 'dino_encoder')
                groups += parameter_groups(model.backbone.adapter, a.head_lr, a.weight_decay, 'dino_adapter')
            groups += parameter_groups(model.classifier, a.head_lr, a.weight_decay, 'head')
            groups += parameter_groups(model.global_aux_classifier, a.head_lr, a.weight_decay, 'global_auxiliary')
        elif isinstance(model.classifier.score, SplitScore):
            groups += parameter_groups(model.classifier.score.global_readout, a.head_lr*spec.global_lr_factor, a.weight_decay, 'global_readout')
            groups += parameter_groups(model.classifier.score.regional_readout, a.head_lr, a.weight_decay, 'regional_readout')
            cuts = [p for p in (model.classifier.first, model.classifier.gaps) if p.requires_grad]
            if cuts:
                groups.append(dict(params=cuts, lr=a.head_lr, base_lr=a.head_lr, weight_decay=0., group_name='cutpoints'))
        else:
            groups += parameter_groups(model.classifier, a.head_lr, a.weight_decay, 'head')
        ids = [id(p) for g in groups for p in g['params']]
        assert len(ids) == len(set(ids)) and set(ids) == {id(p) for p in model.parameters() if p.requires_grad}
        optimizer = torch.optim.AdamW(groups)
    else:
        optimizer = torch.optim.AdamW([
            *parameter_groups(model.backbone, a.backbone_lr, a.weight_decay, 'backbone'),
            *parameter_groups(model.classifier, a.head_lr, a.weight_decay, 'head'),
            *parameter_groups(model.head_norm, a.head_lr, a.weight_decay, 'head_norm'),
            *parameter_groups(getattr(model, 'projection', nn.Identity()), a.head_lr, a.weight_decay, 'projection'),
            *parameter_groups(getattr(model, 'regional_transform', nn.Identity()), a.head_lr, a.weight_decay, 'regional_transform'),
        ])
    scaler = torch.amp.GradScaler('cuda', enabled=a.amp == 'fp16')
    history = []
    start_epoch = 0
    ema_updates = 0
    if a.resume:
        state = torch.load(out/'last.pt', map_location='cpu', weights_only=True)
        model.load_state_dict(state['model']); ema.module.load_state_dict(state['ema'])
        optimizer.load_state_dict(state['optimizer']); scaler.load_state_dict(state['scaler'])
        history = state['history']; start_epoch = state['epoch']
        ema_updates = state['ema_updates']
    steps = len(train_ds) // a.batch_size
    if steps == 0:
        p.error('Training batch size exceeds fold training size (drop_last=True)')
    if a.pilot:
        steps = min(steps, a.pilot_batches)
    print(f'{name}: train={len(tr)} val={len(va)} steps={steps} amp={a.amp} freeze_bn={a.freeze_bn} clip_norm={a.clip_norm}', flush=True)
    print('Train class weights:', weights.tolist(), flush=True)
    if a.device.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats(a.device)
    final_evaluation = None
    for epoch in range(start_epoch, a.epochs):
        # Reproducible epoch-level resume, no mutable DataLoader state needed.
        epoch_seed = a.seed + epoch * 100003
        seed_everything(epoch_seed, a.deterministic)
        entry = train_epoch(model, ema, loader(train_ds, a, True, epoch_seed), optimizer, scaler,
                            a, weights, epoch, steps, amp_dtype, ema_updates)
        ema_updates = entry['ema_updates']
        # Diagnostics only; never choose a checkpoint or modify training from these scores.
        if (a.eval_every and (epoch + 1) % a.eval_every == 0) or epoch + 1 == a.epochs:
            current, _ = evaluate(model, loader(val_ds, a, False, a.seed), a, weights, amp_dtype)
            averaged, predictions = evaluate(ema.module, loader(val_ds, a, False, a.seed), a, weights, amp_dtype)
            clean, _ = evaluate(ema.module, loader(train_eval_ds, a, False, a.train_eval_seed), a, weights, amp_dtype)
            entry['ema_train_eval_loss'] = clean['val_loss']
            entry['ema_train_eval_qwk'] = clean['qwk']
            for prefix, metrics in (('raw', current), ('ema', averaged)):
                for key in ('val_loss', 'accuracy', 'macro_f1', 'qwk', 'auc_0_vs_1'):
                    entry[f'{prefix}_{key}'] = metrics[key]
                for c, recall in enumerate(metrics['recall']):
                    entry[f'{prefix}_recall_{c}'] = recall
            if epoch + 1 == a.epochs:
                final_evaluation = averaged, predictions
        if a.device.startswith('cuda'):
            entry['peak_allocated_gib'] = torch.cuda.max_memory_allocated(a.device)/2**30
        history.append(entry)
        if (epoch + 1) % a.save_every == 0 or epoch + 1 == a.epochs:
            atomic_save({'epoch':epoch+1, 'model':model.state_dict(), 'ema':ema.module.state_dict(),
                         'optimizer':optimizer.state_dict(), 'scaler':scaler.state_dict(), 'history':history,
                         'ema_updates':ema_updates}, out/'last.pt')
        with (out/'history.csv').open('w', newline='') as f:
            fields = list(dict.fromkeys(k for row in history for k in row))
            writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(history)
        print(json.dumps(entry), flush=True)
    # Final EMA is the only reported CV result, even if diagnostic curves exist.
    if final_evaluation is None:
        final_evaluation = evaluate(ema.module, loader(val_ds,a,False,a.seed), a, weights, amp_dtype)
    result, predictions = final_evaluation
    result.update(augmentation=a.augmentation, fov_fallback=config['fov_fallback'], pilot=a.pilot, fold=a.fold, loss=a.loss, head_norm=a.head_norm, class_weighting=a.class_weighting, clip_norm=a.clip_norm, n=len(predictions['labels']), checkpoint='final_ema', mse_thresholds=[.5,1.5,2.5,3.5] if a.loss=='mse' else None)
    if a.experiment:
        result['experiment'] = a.experiment
        result['total_head_parameters'] = sum(p.numel() for n,p in model.named_parameters() if not n.startswith('backbone.'))
        result['head_parameters'] = sum(p.numel() for n,p in model.named_parameters() if not n.startswith('backbone.') and p.requires_grad)
    elif a.architecture != 'global':
        result['architecture'] = a.architecture
        result['head_parameters'] = sum(p.numel() for n,p in model.named_parameters() if not n.startswith('backbone.') and p.requires_grad)
    (out/'metrics.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    np.savez_compressed(out/'predictions.npz', **predictions)
    print(json.dumps(result, indent=2), flush=True)
    print(f'Saved {out}', flush=True)


if __name__ == '__main__':
    main()
