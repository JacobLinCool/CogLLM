"""Why the refit beat the released checkpoint: vary the input and the shared layer, one at a time.

The released checkpoint reads 48 coordinates of the final layer and passes them through six shared
states of 12 values each.  The refit reads all 2,048 coordinates and passes them through one shared
vector of 64 values.  This script trains the four combinations with the same trainer, split and data.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from research.reader_agreement.agreement import clean
from research.reader_agreement.joint import SETTINGS, fit, head, write_forecasts
from research.reader_agreement.local import PACKET, SHARDS, final_states
from research.union_training import fit_observations as registered
from research.union_training.fit_observations import load_tasks


LIGHT = {'dropout': 0.2, 'input_dropout': 0.1, 'weight_decay': 0.05, 'head_weight_decay': 0.0}


class Ablated(nn.Module):
    """One linear layer and a tanh between the input state and the endpoint heads."""

    def __init__(self, tasks, hidden, settings, *, registered_states, normalize):
        super().__init__()
        self.registered_states, self.normalize = registered_states, normalize
        self.input_dropout, self.dropout = nn.Dropout(settings['input_dropout']), nn.Dropout(settings['dropout'])
        if registered_states:   # the released layout: each endpoint reads its registered 12-value states
            names = sorted({state for task in tasks for state in task.states})
            self.projections = nn.ModuleDict({name: nn.Linear(hidden, registered.STATE_WIDTH) for name in names})
            self.heads = nn.ModuleDict({task.name: registered.Measurement(task) for task in tasks})
        else:                   # the refit layout: every endpoint reads one shared vector
            self.projections = nn.ModuleDict({'shared': nn.Linear(hidden, settings['width'])})
            self.heads = nn.ModuleDict({task.name: head(task, settings['width']) for task in tasks})

    def by_observation(self, task, cache, rows):
        positions = task.coordinates[rows]
        states = cache[positions.clamp_min(0)][..., 0, :].float()
        if self.normalize:
            states = F.layer_norm(states, states.shape[-1:])
        states = self.input_dropout(states)
        chosen = task.states if self.registered_states else ('shared',)
        shared = torch.cat([self.projections[name](states).tanh() for name in chosen], dim=-1)
        return self.heads[task.name](self.dropout(shared), positions >= 0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--input', choices=('coordinates48', 'full2048'), required=True)
    parser.add_argument('--shared', choices=('states12', 'vector64'), required=True)
    parser.add_argument('--regularisation', choices=('chosen', 'light'), required=True)
    parser.add_argument('--seed', type=int, default=1729)
    parser.add_argument('--device', default='mps' if torch.backends.mps.is_available() else 'cpu')
    options = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device(options.device)
    if options.input == 'full2048':
        matrix, lookup = final_states(PACKET, SHARDS)
    else:   # the 48 coordinates the released checkpoint was trained on, taken as stored
        _, lookup = None, {(row['id'], stop): i for i, (row, stop) in enumerate(
            (row, stop) for row in map(json.loads, (PACKET / 'coordinates.jsonl').open(encoding='utf-8')) for stop in row['stops'])}
        matrix = np.load(PACKET / 'states.npy', allow_pickle=False)
    cache = torch.from_numpy(matrix)[:, None, :].to(device)
    tasks = load_tasks(PACKET, lookup, device)
    settings = {**SETTINGS, **(LIGHT if options.regularisation == 'light' else {})}
    model, record = fit(
        tasks, cache, PACKET, weighting='reliability', seed=options.seed, settings=settings, log=lambda *a, **k: None,
        build=lambda tasks, cache, settings: Ablated(tasks, cache.shape[2], settings,
                                                     registered_states=options.shared == 'states12',
                                                     normalize=options.input == 'full2048'))
    target = options.out / f'{options.input}-{options.shared}-{options.regularisation}-{options.seed}'
    target.mkdir(parents=True, exist_ok=True)
    write_forecasts(model, cache, tasks, target / 'predictions.npz')
    (target / 'fitting.json').write_text(json.dumps(clean({**record, 'input': options.input, 'shared': options.shared,
                                                           'regularisation': options.regularisation}), indent=1) + '\n',
                                         encoding='utf-8')
    print(f"{target.name}: validation {record['validation']:.4f} at step {record['selected_step']['all']} "
          f"of {record['steps']}, {record['parameters']} parameters, {record['seconds']:.0f} s", flush=True)
