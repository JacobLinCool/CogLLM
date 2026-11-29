"""Score the frozen final-layer arms on every material family by cross-fitting.

The fixed split leaves most endpoints with four to nine development families.  Here the material families
of each endpoint are dealt into five folds by a hash of their name.  Each fold is forecast by a model fitted
on the other four, so every row of the packet receives one forecast from a model that never saw its family.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from research.reader_agreement.agreement import clean
from research.reader_agreement.joint import SETTINGS, fit, write_forecasts
from research.reader_agreement.local import ARMS, PACKET, load_states
from research.union_training.fit_observations import load_tasks


FOLDS = 5


def fold_of(family):
    return int(sha256(('fold:' + family).encode('utf-8')).hexdigest(), 16) % FOLDS


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--arm', choices=list(ARMS), required=True)
    parser.add_argument('--seed', type=int, default=1729)
    parser.add_argument('--device', default='mps' if torch.backends.mps.is_available() else 'cpu')
    parser.add_argument('--layers', type=Path, help='folder of four-depth states; the arm is then named layers-*')
    options = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device(options.device)
    cache, lookup = load_states(options.layers, device)
    tasks = load_tasks(PACKET, lookup, device)
    folds = {task.name: np.asarray([fold_of(name) for name in task.family]) for task in tasks}
    weighting, separate = ARMS[options.arm]
    arm = options.arm.replace('wide', 'layers') if options.layers else options.arm
    target = options.out / f'{arm}-{options.seed}'
    target.mkdir(parents=True, exist_ok=True)
    merged, records = {}, []
    for fold in range(FOLDS):
        for task in tasks:      # rows of this fold are held out; an endpoint with one family stays in fitting
            held = folds[task.name] == fold
            task.role = np.where(held if not held.all() else np.zeros_like(held), 1, 0)
        model, record = fit(tasks, cache, PACKET, weighting=weighting, separate_sources=separate, seed=options.seed,
                            settings=SETTINGS, log=lambda *a, **k: None)
        write_forecasts(model, cache, tasks, target / 'fold.npz')
        with np.load(target / 'fold.npz') as archive:
            for key in archive.files:
                name, side, field = key.split('.', 2)
                if side == 'development':
                    merged.setdefault((name, field), []).append(archive[key])
        records.append({'fold': fold, 'steps': record['steps'], 'selected_step': record['selected_step'],
                        'validation': record['validation'], 'seconds': record['seconds']})
        print(f"{arm} seed {options.seed} fold {fold}: validation {record['validation']:.4f}, "
              f"{record['seconds']:.0f} s", flush=True)
    (target / 'fold.npz').unlink()
    forecasts = {}
    for task in tasks:
        if (task.name, 'rows') not in merged:
            continue
        rows = np.concatenate(merged[task.name, 'rows'])
        order = np.argsort(rows)
        for (name, field), parts in merged.items():
            if name == task.name:
                forecasts[f'{name}.crossfit.{field}'] = np.concatenate(parts)[order]
    np.savez_compressed(target / 'predictions.npz', **forecasts)
    (target / 'fitting.json').write_text(json.dumps(clean({'arm': arm, 'seed': options.seed, 'folds': FOLDS,
                                                           'settings': SETTINGS, 'runs': records}), indent=1) + '\n',
                                         encoding='utf-8')
