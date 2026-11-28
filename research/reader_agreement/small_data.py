"""Does fitting together with other sources help a source that has little material of its own?

For each target source, keep a nested share of its fitting families and fit the final-layer reader twice:
on the target's endpoints alone, and together with every other source at full material.  Both fits keep the
step with the lowest validation loss of the target.  The forecasts of all targets are then pooled into one
archive per share, seed and fit, ready for `score.py`.  The comparison is fixed in protocol.md, "Training
with other sources when a source has little material".
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from research.reader_agreement.agreement import clean
from research.reader_agreement.joint import SETTINGS, fit, write_forecasts
from research.reader_agreement.local import PACKET, SHARDS, final_states
from research.union_training.fit_observations import load_tasks


TARGETS = ('ambistory', 'blott', 'clear', 'context-readback', 'currie', 'cwi', 'first-readback', 'frick', 'oliver',
           'textcomplexityde', 'yadav', 'zhan')
SHARES = {'12': 0.125, '25': 0.25, '50': 0.5, '100': 1.0}
FITS = ('alone', 'together')


def run(out, share, seed, targets, device, settings=SETTINGS):
    """Fit both arms for every target at one share and seed.  A finished target is skipped on a rerun."""
    matrix, lookup = final_states(PACKET, SHARDS)
    cache = torch.from_numpy(matrix)[:, None, :].to(device)
    tasks = load_tasks(PACKET, lookup, device)
    for source in targets:
        mine = [task for task in tasks if task.source == source]
        if not mine:
            raise ValueError(f'No endpoint of source {source}')
        chosen = {**settings, 'share_sources': [source], 'source_share': SHARES[share]}
        for name in FITS:
            target = out / f'share-{share}' / f'seed-{seed}' / f'{name}-{source}'
            if (target / 'fitting.json').exists():
                continue
            target.mkdir(parents=True, exist_ok=True)
            model, record = fit(mine if name == 'alone' else tasks, cache, PACKET, weighting='reliability',
                                seed=seed, settings=chosen, select={source}, log=lambda *a, **k: None)
            write_forecasts(model, cache, mine, target / 'predictions.npz')
            record.pop('history')
            (target / 'fitting.json').write_text(json.dumps(clean(record), indent=1) + '\n', encoding='utf-8')
            print(f"share {share} seed {seed} {name:8s} {source:16s} stopped {record['steps']:5d} "
                  f"selected {record['selected_step']['selected']:5d} validation {record['validation']:.4f} "
                  f"fitting rows {record['fitting_rows']:7d} {record['seconds']:4.0f} s", flush=True)


def pool(out, share, seed, targets, fits=FITS):
    """One archive per fit holding the forecasts of every target's endpoints from that target's own run."""
    folder = out / f'share-{share}' / f'seed-{seed}'
    for name in fits:
        merged = {}
        for source in targets:
            with np.load(folder / f'{name}-{source}' / 'predictions.npz', allow_pickle=False) as archive:
                for key in archive.files:
                    if key in merged:
                        raise ValueError(f'Two targets wrote {key}')
                    merged[key] = archive[key]
        np.savez_compressed(folder / f'{name}.npz', **merged)
    return [folder / f'{name}.npz' for name in fits]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--share', choices=list(SHARES), required=True)
    parser.add_argument('--seed', type=int, default=1729)
    parser.add_argument('--targets', nargs='+', default=list(TARGETS), choices=list(TARGETS))
    parser.add_argument('--device', default='mps' if torch.backends.mps.is_available() else 'cpu')
    parser.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE', help='override a training setting (smoke tests)')
    parser.add_argument('--pool-only', action='store_true', help='only merge finished forecasts')
    options = parser.parse_args()
    torch.set_num_threads(4)
    settings = {**SETTINGS, **{key: json.loads(value) for key, value in (item.split('=', 1) for item in options.set)}}
    if not options.pool_only:
        run(options.out, options.share, options.seed, options.targets, torch.device(options.device), settings)
    if options.targets == list(TARGETS) or options.pool_only:
        print(*pool(options.out, options.share, options.seed, options.targets))
