"""Paired group bootstrap on saved FEP modern fold-0 predictions; CPU only."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

RUNS = ('C_residual_vqc', 'C_residual_trig', 'C_drop10_vqc', 'C_drop10_trig', 'C_drop25_vqc')
MODES = ('normal', 'no_regional', 'no_global', 'constant_regional',
         *(f'permuted_{s}' for s in range(2026, 2031)))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def qwk(conf: np.ndarray) -> np.ndarray:
    """Quadratic weighted kappa for (..., 5, 5) confusion matrices."""
    w = (np.arange(5)[:, None] - np.arange(5)[None, :]) ** 2
    n = conf.sum(axis=(-2, -1))
    row, col = conf.sum(-1), conf.sum(-2)
    observed = (conf * w).sum(axis=(-2, -1))
    expected = ((row[..., :, None] * col[..., None, :]) * w).sum(axis=(-2, -1))
    return 1 - np.divide(n * observed, expected,
                         out=np.full_like(observed, np.nan, dtype=float), where=expected > 0)


def group_conf(y: np.ndarray, pred: np.ndarray, groups: np.ndarray, n: int) -> np.ndarray:
    if pred.shape != y.shape or not np.isin(pred, np.arange(5)).all():
        raise ValueError('Invalid prediction vector')
    return np.bincount(groups * 25 + y * 5 + pred.astype(np.int64),
                       minlength=n * 25).reshape(n, 25)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('sl2026-retina-set-c'))
    p.add_argument('--splits', type=Path, default=Path('outputs/stage2/cv_splits.npz'))
    p.add_argument('--training', type=Path, default=Path('outputs/stage2/training_modern'))
    p.add_argument('--ablations', type=Path, default=Path('outputs/stage2/ablations_modern'))
    p.add_argument('--output', type=Path, default=Path('outputs/stage2/bootstrap_modern_dropout'))
    p.add_argument('--runs', nargs='+', default=list(RUNS))
    p.add_argument('--resamples', type=int, default=10000)
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--batch', type=int, default=128)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    if len(set(a.runs)) != len(a.runs):
        raise ValueError('Duplicate run names')
    if min(a.resamples, a.batch) < 1:
        raise ValueError('Positive resamples and batch required')
    labels_path = a.root / 'labels.csv'
    df = pd.read_csv(labels_path, dtype={'group': str})
    if df[['label', 'group']].isna().any().any():
        raise ValueError('Missing labels/groups')
    split_hash = sha(a.splits)
    with np.load(a.splits, allow_pickle=False) as sp:
        if str(sp['labels_sha256'].item()) != sha(labels_path):
            raise ValueError('labels.csv checksum mismatch')
        ids = sp['val_0'].astype(np.int64)
        tr = sp['train_0'].astype(np.int64)
        if np.intersect1d(ids, tr).size or np.unique(ids).size != ids.size:
            raise ValueError('Invalid validation split')
    y = df.label.to_numpy()[ids].astype(np.int64)
    if not np.isin(y, np.arange(5)).all():
        raise ValueError('Invalid ground truth')
    group_names, groups = np.unique(df.group.to_numpy()[ids], return_inverse=True)
    if set(group_names) & set(df.group.to_numpy()[tr]):
        raise ValueError('Train/validation group leakage')
    n = len(group_names)
    matrices: list[np.ndarray] = []
    keys: list[str] = []
    for run in a.runs:
        training = a.training / run
        ablation = a.ablations / run
        config = json.loads((training / 'config.json').read_text())
        tm = json.loads((training / 'metrics.json').read_text())
        am = json.loads((ablation / 'metrics.json').read_text())
        d = am['diagnostics']
        if not config.get('channels_last') or not d.get('channels_last'):
            raise ValueError(f'{run}: expected modern channels_last')
        seed_match = re.search(r'_s(43|44)$', run)
        expected_seed = int(seed_match[1]) if seed_match else 42
        if config['fold'] != 0 or config['seed'] != expected_seed or config['loss'] != 'coral' or config['pilot']:
            raise ValueError(f'{run}: unexpected training protocol')
        if d.get('training_seed', 42) != expected_seed:
            raise ValueError(f'{run}: ablation seed mismatch')
        if run.startswith('C_n30_') and (config['epochs'] != 30 or d.get('training_epochs') != 30):
            raise ValueError(f'{run}: 30-epoch protocol mismatch')
        if re.search(r'_ep40(?:_s(?:43|44))?$', run):
            if config['epochs'] != 40 or d.get('training_epochs') != 40:
                raise ValueError(f'{run}: 40-epoch protocol mismatch')
        if d.get('experiment') != config.get('experiment'):
            raise ValueError(f'{run}: ablation experiment mismatch')
        if config['split_sha256'] != split_hash or d['split_sha256'] != split_hash or d['fold'] != 0:
            raise ValueError(f'{run}: split mismatch')
        if d['prediction_agreement_normal_vs_saved'] != 1 or d['prediction_agreement_reconstructed_vs_normal'] != 1:
            raise ValueError(f'{run}: prediction agreement failed')
        with np.load(training / 'predictions.npz', allow_pickle=False) as tp, np.load(ablation / 'predictions.npz', allow_pickle=False) as ap:
            for pred_file in (tp, ap):
                if not np.array_equal(pred_file['indices'], ids) or not np.array_equal(pred_file['labels'], y):
                    raise ValueError(f'{run}: indices/labels differ from validation')
            if not np.array_equal(tp['predictions'], ap['normal_predictions']):
                raise ValueError(f'{run}: normal predictions mismatch')
            for mode in MODES:
                m = group_conf(y, ap[f'{mode}_predictions'], groups, n)
                point = float(qwk(m.sum(0).reshape(5, 5)))
                if not np.isclose(point, am[mode]['qwk'], atol=1e-10, rtol=0):
                    raise ValueError(f'{run}/{mode}: QWK mismatch')
                if mode == 'normal' and not np.isclose(point, tm['qwk'], atol=1e-10, rtol=0):
                    raise ValueError(f'{run}: training QWK mismatch')
                matrices.append(m)
                keys.append(f'{run}/{mode}')
    mat = np.concatenate(matrices, axis=1).astype(np.float64)
    point = qwk(mat.sum(0).reshape(len(keys), 5, 5))
    rng = np.random.default_rng(a.seed)
    draws = np.empty((a.resamples, len(keys)), dtype=np.float64)
    prob = np.full(n, 1 / n)
    for start in range(0, a.resamples, a.batch):
        stop = min(start + a.batch, a.resamples)
        counts = rng.multinomial(n, prob, size=stop-start)
        draws[start:stop] = qwk((counts @ mat).reshape(stop-start, len(keys), 5, 5))
    # Use one common validity mask for all contrasts.
    valid = np.isfinite(draws).all(1)
    draws = draws[valid]
    if not len(draws):
        raise ValueError('No valid bootstrap samples')
    lookup = {k: i for i, k in enumerate(keys)}
    def key(run: str, mode: str = 'normal') -> str:
        return f'{run}/{mode}'
    contrasts: dict[str, dict[str, float]] = {}
    def contrast(name, coefficients):
        if all(r in a.runs for r in coefficients):
            contrasts[name] = {key(r): v for r, v in coefficients.items()}
    for level in ('residual', 'drop10', 'drop25', 'drop50'):
        v, t = f'C_{level}_vqc', f'C_{level}_trig'
        contrast(f'{level}_vqc_minus_trig', {v: 1, t: -1})
        if level != 'residual':
            contrast(f'{level}_vqc_minus_residual', {v: 1, 'C_residual_vqc': -1})
            contrast(f'{level}_trig_minus_residual', {t: 1, 'C_residual_trig': -1})
            contrast(f'{level}_interaction', {v: 1, 'C_residual_vqc': -1, t: -1, 'C_residual_trig': 1})
    contrast('drop25_vqc_minus_drop10_vqc', {'C_drop25_vqc': 1, 'C_drop10_vqc': -1})

    # Matched combined interventions; all contrasts use the same group draws.
    for aux in (25, 50):
        av, at = f'C_aux{aux}_vqc', f'C_aux{aux}_trig'
        for drop in (2, 5, 10):
            level = f'drop{drop:02d}aux{aux}'
            v, t = f'C_{level}_vqc', f'C_{level}_trig'
            contrast(f'{level}_vqc_minus_trig', {v: 1, t: -1})
            contrast(f'{level}_vqc_minus_aux', {v: 1, av: -1})
            contrast(f'{level}_trig_minus_aux', {t: 1, at: -1})
            contrast(f'{level}_transform_interaction', {v: 1, av: -1, t: -1, at: 1})
            for run, kind, a_run in ((v, 'vqc', av), (t, 'trig', at)):
                base = f'C_residual_{kind}'
                contrast(f'{level}_{kind}_minus_residual', {run: 1, base: -1})
                if drop == 10:
                    d_run = f'C_drop10_{kind}'
                    contrast(f'{level}_{kind}_minus_drop10', {run: 1, d_run: -1})
                    contrast(f'{level}_{kind}_drop_aux_interaction',
                             {run: 1, a_run: -1, d_run: -1, base: 1})
    for run in a.runs:
        for mode in ('no_regional', 'no_global', 'constant_regional'):
            contrasts[f'{run}:full_minus_{mode}'] = {key(run): 1, key(run, mode): -1}
        contrasts[f'{run}:full_minus_mean_permuted'] = {
            key(run): 1, **{key(run, f'permuted_{s}'): -.2 for s in range(2026, 2031)}}
    for aux in (25, 50):
        for drop in (2, 5, 10):
            level = f'drop{drop:02d}aux{aux}'
            v, t = f'C_{level}_vqc', f'C_{level}_trig'
            for left, right, suffix in ((v, t, 'vqc_minus_trig'),
                                         (v, f'C_aux{aux}_vqc', 'vqc_minus_aux'),
                                         (t, f'C_aux{aux}_trig', 'trig_minus_aux')):
                if left not in a.runs or right not in a.runs:
                    continue
                contrasts[f'{level}_{suffix}_constant_contribution'] = {
                    key(left): 1, key(left, 'constant_regional'): -1,
                    key(right): -1, key(right, 'constant_regional'): 1}
                contrasts[f'{level}_{suffix}_permuted_contribution'] = {
                    key(left): 1, key(right): -1,
                    **{key(left, f'permuted_{s}'): -.2 for s in range(2026, 2031)},
                    **{key(right, f'permuted_{s}'): .2 for s in range(2026, 2031)}}
    # New capacity/encoding contrasts against the same regularization baseline.
    for method in ('linearangle', 'softsign', 'tempered', 'multi2', 'multi4', 'multi8', 'reupload'):
        v, t = f'C_d05a25_{method}_vqc', f'C_d05a25_{method}_trig'
        bv, bt = 'C_drop05aux25_vqc', 'C_drop05aux25_trig'
        contrast(f'd05a25_{method}_vqc_minus_trig', {v: 1, t: -1})
        contrast(f'd05a25_{method}_vqc_minus_base', {v: 1, bv: -1})
        contrast(f'd05a25_{method}_trig_minus_base', {t: 1, bt: -1})
        contrast(f'd05a25_{method}_interaction', {v: 1, bv: -1, t: -1, bt: 1})
    pairs = [('C_drop05aux25_vqc'+s, 'C_drop05aux25_trig'+s) for s in ('', '_s43', '_s44')]
    for v, t in pairs[1:]:
        contrast(f'{v}_minus_trig', {v: 1, t: -1})
    if all(r in a.runs for pair in pairs for r in pair):
        contrast('drop05aux25_mean3_vqc_minus_trig',
                 {r: sign/3 for v,t in pairs for r,sign in ((v,1),(t,-1))})
        for kind in ('vqc', 'trig'):
            runs = [f'C_drop05aux25_{kind}'+s for s in ('', '_s43', '_s44')]
            for mode in ('no_regional', 'no_global', 'constant_regional'):
                contrasts[f'drop05aux25_{kind}_mean3:full_minus_{mode}'] = {
                    k: w for r in runs for k,w in ((key(r),1/3),(key(r,mode),-1/3))}
            contrasts[f'drop05aux25_{kind}_mean3:full_minus_mean_permuted'] = {
                k:w for r in runs for k,w in [(key(r),1/3), *[(key(r,f'permuted_{s}'),-1/15) for s in range(2026,2031)]]}
    # Duration comparisons on the same validation groups, seed 42.
    for stem in ('C_drop05aux25', 'C_d05a25_linearangle', 'C_d05a25_reupload'):
        v, t = stem + '_vqc', stem + '_trig'
        v40, t40 = v + '_ep40', t + '_ep40'
        contrast(f'{stem}:ep40_vqc_minus_trig', {v40: 1, t40: -1})
        contrast(f'{stem}:vqc_ep40_minus_ep20', {v40: 1, v: -1})
        contrast(f'{stem}:trig_ep40_minus_ep20', {t40: 1, t: -1})
        contrast(f'{stem}:duration_transform_interaction', {v40: 1, v: -1, t40: -1, t: 1})
    for kind in ('vqc', 'trig'):
        contrast(f'linearangle_ep40_{kind}_minus_base', {
            f'C_d05a25_linearangle_{kind}_ep40': 1, f'C_drop05aux25_{kind}_ep40': -1})
        contrast(f'reupload_ep40_{kind}_minus_base', {
            f'C_d05a25_reupload_{kind}_ep40': 1, f'C_drop05aux25_{kind}_ep40': -1})
    for stem in ('C_d05a25_reupload', 'C_d05a25_linearangle_ep40'):
        # ep40 appears after the transform in the registry.
        base = stem.removesuffix('_ep40')
        duration = '_ep40' if stem.endswith('_ep40') else ''
        pairs = [(base + '_vqc' + duration + s, base + '_trig' + duration + s)
                 for s in ('', '_s43', '_s44')]
        for v, t in pairs:
            contrast(f'{v}_minus_matched_trig', {v: 1, t: -1})
        if all(r in a.runs for pair in pairs for r in pair):
            contrast(f'{stem}:mean3_vqc_minus_trig',
                     {r: sign/3 for v,t in pairs for r,sign in ((v,1),(t,-1))})
            for k, kind in enumerate(('vqc', 'trig')):
                runs = [pair[k] for pair in pairs]
                for mode in ('no_regional', 'no_global', 'constant_regional'):
                    contrasts[f'{stem}:{kind}_mean3:full_minus_{mode}'] = {
                        j: w for r in runs for j,w in ((key(r),1/3),(key(r,mode),-1/3))}
                contrasts[f'{stem}:{kind}_mean3:full_minus_mean_permuted'] = {
                    j:w for r in runs for j,w in [(key(r),1/3), *[(key(r,f'permuted_{s}'),-1/15) for s in range(2026,2031)]]}
    for option in ('base','linear','pool','poolpos','self','selfpos','selflin','selflinpos',
                   'multiscale','multiscaleatt','auxdecay','regdrop'):
        v, t = f'C_n30_{option}_vqc', f'C_n30_{option}_trig'
        contrast(f'n30_{option}:vqc_minus_trig', {v: 1, t: -1})
        if option != 'base':
            base = 'linear' if option in ('selflin','selflinpos') else 'base'
            bv, bt = f'C_n30_{base}_vqc', f'C_n30_{base}_trig'
            contrast(f'n30_{option}:vqc_minus_base', {v: 1, bv: -1})
            contrast(f'n30_{option}:trig_minus_base', {t: 1, bt: -1})
            contrast(f'n30_{option}:interaction', {v: 1, bv: -1, t: -1, bt: 1})
    for left,right in (('poolpos','pool'),('selfpos','self'),('selflinpos','selflin'),
                       ('self','pool'),('selfpos','poolpos'),('selflin','self'),
                       ('selflinpos','selfpos'),('multiscaleatt','multiscale')):
        for kind in ('vqc','trig'):
            contrast(f'n30_{left}_minus_{right}:{kind}',
                     {f'C_n30_{left}_{kind}':1,f'C_n30_{right}_{kind}':-1})
    # Follow-up interventions, matched 30-epoch runs only.
    parents = {
        'linpool': ('linear', 'pool'),
        'linmultiatt': ('linear', 'multiscaleatt', 'linpool'),
        'linauxdecay': ('linear', 'auxdecay'),
        'multiattaux': ('base', 'multiscaleatt', 'auxdecay'),
        'linmultiattaux': ('linear', 'linmultiatt', 'linauxdecay', 'multiattaux'),
        'regdrop02': ('base', 'regdrop'),
        'regdrop05': ('base', 'regdrop02', 'regdrop'),
        'linregdrop05': ('linear', 'regdrop05'),
        'multiattreg05': ('base', 'multiscaleatt', 'regdrop05'),
        'auxreg05': ('base', 'auxdecay', 'regdrop05'),
        'multiattauxreg05': ('multiattaux', 'multiattreg05', 'auxreg05'),
        'linmultiattauxreg05': ('linmultiattaux', 'linregdrop05', 'multiattauxreg05'),
    }
    def run30(option, kind):
        return f'C_n30_{option}_{kind}'
    def branch_change(name, left, right, mode):
        if left in a.runs and right in a.runs:
            contrasts[name] = {key(left):1, key(left,mode):-1,
                               key(right):-1, key(right,mode):1}
    for option, bases in parents.items():
        v, t = run30(option,'vqc'), run30(option,'trig')
        contrast(f'followup:{option}:vqc_minus_trig', {v:1,t:-1})
        for base in bases:
            bv, bt = run30(base,'vqc'), run30(base,'trig')
            contrast(f'followup:{option}_minus_{base}:interaction', {v:1,bv:-1,t:-1,bt:1})
            for kind in ('vqc','trig'):
                left, right = run30(option,kind), run30(base,kind)
                contrast(f'followup:{option}_minus_{base}:{kind}', {left:1,right:-1})
                for mode in ('no_global','no_regional','constant_regional'):
                    branch_change(f'followup:{option}_minus_{base}:{kind}:contribution_{mode}',left,right,mode)
    # Directly test the prior aux-decay branch contribution hypothesis.
    for kind in ('vqc','trig'):
        for mode in ('no_global','no_regional','constant_regional'):
            branch_change(f'followup:auxdecay_minus_base:{kind}:contribution_{mode}',
                          run30('auxdecay',kind),run30('base',kind),mode)
    # Two-factor interactions and full tanh 2x2x2 factorial (M=multiscale attention,
    # A=auxiliary decay, R=5% regional dropout), same global dropout throughout.
    factorial = {
        'tanh_M_A': {'multiattaux':1,'multiscaleatt':-1,'auxdecay':-1,'base':1},
        'linear_M_A': {'linmultiattaux':1,'linmultiatt':-1,'linauxdecay':-1,'linear':1},
        'tanh_M_R': {'multiattreg05':1,'multiscaleatt':-1,'regdrop05':-1,'base':1},
        'tanh_A_R': {'auxreg05':1,'auxdecay':-1,'regdrop05':-1,'base':1},
        'tanh_M_A_R': {'multiattauxreg05':1,'multiattaux':-1,'multiattreg05':-1,
                       'auxreg05':-1,'multiscaleatt':1,'auxdecay':1,'regdrop05':1,'base':-1},
        'linear_MA_R': {'linmultiattauxreg05':1,'linmultiattaux':-1,'linregdrop05':-1,'linear':1},
    }
    for label, coeffs in factorial.items():
        for kind in ('vqc','trig'):
            contrast(f'followup:factorial:{label}:{kind}', {run30(o,kind):w for o,w in coeffs.items()})
        contrast(f'followup:factorial:{label}:transform_interaction',
                 {run30(o,k):w*sign for o,w in coeffs.items() for k,sign in (('vqc',1),('trig',-1))})
    # Compare image-specific contributions for each available matched pair.
    for v in a.runs:
        if '_vqc' not in v:
            continue
        t = v.replace('_vqc', '_trig', 1)
        if t not in a.runs:
            continue
        for mode in ('no_regional', 'no_global', 'constant_regional'):
            contrasts[f'{v}:vqc_minus_trig_contribution_{mode}'] = {
                key(v): 1, key(v, mode): -1, key(t): -1, key(t, mode): 1}
        contrasts[f'{v}:vqc_minus_trig_contribution_permuted'] = {
            key(v): 1, key(t): -1,
            **{key(v, f'permuted_{s}'): -.2 for s in range(2026, 2031)},
            **{key(t, f'permuted_{s}'): .2 for s in range(2026, 2031)}}
    rows = []
    sample_contrasts = []
    for name, coeffs in contrasts.items():
        weights = np.zeros(len(keys))
        for k, v in coeffs.items():
            weights[lookup[k]] = v
        bs = draws @ weights
        lo, hi = np.percentile(bs, [2.5, 97.5])
        rows.append(dict(comparison=name, delta_qwk=float(point @ weights),
                         ci_low=float(lo), ci_high=float(hi),
                         bootstrap_se=float(bs.std(ddof=1)) if len(bs) > 1 else None))
        sample_contrasts.append(bs)
    summary = pd.DataFrame(rows)
    a.output.mkdir(parents=True, exist_ok=False)
    summary.to_csv(a.output / 'contrasts.csv', index=False)
    np.savez_compressed(a.output / 'bootstrap.npz', keys=np.array(keys), point_qwk=point,
                        qwk_draws=draws, comparison=np.array(list(contrasts)),
                        contrast_draws=np.stack(sample_contrasts, axis=1))
    meta = dict(fold=0, seed=a.seed, n_images=len(ids), n_groups=n,
                n_resamples=a.resamples, n_valid=len(draws), split_sha256=split_hash,
                group_size_counts={str(k): int(v) for k,v in zip(*np.unique(np.bincount(groups), return_counts=True))},
                method='paired nonparametric group bootstrap; percentile 95% CI; fixed fitted models and predictions; unadjusted exploratory comparisons; constant and shuffled scores fixed from validation')
    (a.output / 'metadata.json').write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    print(summary.round(6).to_string(index=False))


if __name__ == '__main__':
    main()
