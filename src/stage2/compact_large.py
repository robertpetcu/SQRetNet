"""Atomically retain exact EMA tensors for inference; never compact an unfinished run."""
import argparse
import json
from pathlib import Path
import torch


def compact(run: Path) -> None:
    config = json.loads((run / 'config.json').read_text())
    metrics = json.loads((run / 'metrics.json').read_text())
    if metrics['checkpoint'] != 'final_ema' or not (run / 'predictions.npz').is_file():
        raise ValueError('Run not completed')
    path = run / 'last.pt'
    old_size = path.stat().st_size
    old = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    if old['epoch'] != config['epochs'] or not old['ema']:
        raise ValueError('Incomplete EMA checkpoint')
    if set(old) == {'epoch', 'ema'}:
        print(f'Already compact: {path}', flush=True)
        return
    temp = run / 'last.compact.tmp'
    if temp.exists():
        raise FileExistsError(temp)
    try:
        torch.save({'epoch': old['epoch'], 'ema': old['ema']}, temp)
        check = torch.load(temp, map_location='cpu', weights_only=True, mmap=True)
        if check['epoch'] != old['epoch'] or check['ema'].keys() != old['ema'].keys():
            raise ValueError('EMA structure mismatch')
        for k, v in old['ema'].items():
            w = check['ema'][k]
            if v.dtype != w.dtype or v.shape != w.shape or not torch.equal(v, w):
                raise ValueError(f'EMA mismatch: {k}')
        del check, old
        temp.replace(path)
        print(f'{path}: {old_size/2**30:.3f} -> {path.stat().st_size/2**30:.3f} GiB', flush=True)
    finally:
        if temp.exists():
            temp.unlink()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path, nargs='+')
    p.add_argument('--discard-resume', action='store_true', required=True)
    a = p.parse_args()
    for run in a.run:
        compact(run)


if __name__ == '__main__':
    main()
