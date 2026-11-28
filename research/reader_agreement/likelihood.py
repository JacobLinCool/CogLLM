"""Likelihood of saved forecasts on development rows, under each endpoint's registered likelihood.

The correlation score in `score.py` rewards the order of the unit means only.  This check scores the whole
forecast distribution: the mean negative log likelihood per response, in nats, where lower is better.
Gaussian endpoints are scored in their standardised units, which shifts every model of one endpoint by the
same constant, so values compare models within an endpoint, not endpoints with each other.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from research.union_training.fit_observations import COUNT_MODELS, load_tasks, row_nll, weights


def forecast_tensor(task, archive, prefix):
    if task.likelihood in COUNT_MODELS:
        return torch.log(torch.as_tensor(archive[prefix + 'probabilities'], dtype=torch.float64).clamp_min(1e-300))
    if task.likelihood == 'paired_gaussian':
        means = (archive[prefix + 'means'] - task.center) / task.spread
        scales = archive[prefix + 'scales'] / task.spread
        return torch.as_tensor(np.column_stack([means, scales, archive[prefix + 'correlation']]), dtype=torch.float64)
    return torch.as_tensor(np.column_stack([(archive[prefix + 'mean'] - task.center) / task.spread,
                                            archive[prefix + 'scale'] / task.spread]), dtype=torch.float64)


def development_nll(packet, agreement, forecasts):
    tasks = load_tasks(Path(packet), defaultdict(int), torch.device('cpu'))
    archives = {name: np.load(path, allow_pickle=False) for name, path in forecasts.items()}
    tier = {record['endpoint']: record['tier'] for record in json.loads(Path(agreement).read_text()) if record['primary']}
    rows = []
    for task in tasks:
        held = np.flatnonzero(task.role == 1)
        if not len(held):
            continue
        prefix = f'{task.name}.development.'
        mass = weights(task, held)
        response = task.response[torch.as_tensor(held)].double()
        entry = {'endpoint': task.name, 'source': task.source, 'likelihood': task.likelihood,
                 'tier': tier[task.name], 'rows': len(held), 'nll': {}}
        for name, archive in archives.items():
            if list(archive[prefix + 'rows']) != list(held):
                raise ValueError(f'{name}: development rows differ for {task.name}')
            nll = row_nll(task, forecast_tensor(task, archive, prefix), response).numpy()
            entry['nll'][name] = float(np.dot(nll, mass) / np.dot(task.trials[held], mass))
        rows.append(entry)
    names = list(forecasts)
    summary = {}
    for group in ('agree', 'clean_mean', 'half_noise', 'mostly_noise', 'unknown', 'all'):
        chosen = [row for row in rows if group == 'all' or row['tier'] == group]
        if chosen:
            summary[group] = {'endpoints': len(chosen),
                              'mean_nll': {name: float(np.mean([row['nll'][name] for row in chosen])) for name in names},
                              'lower_than_first': {name: int(sum(row['nll'][name] < row['nll'][names[0]] for row in chosen))
                                                   for name in names[1:]}}
    return {'reference': names[0], 'summary': summary, 'endpoints': rows}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--packet', type=Path, required=True)
    parser.add_argument('--agreement', type=Path, required=True)
    parser.add_argument('--forecast', action='append', required=True, metavar='NAME=PATH',
                        help='the first forecast is the reference for the counts')
    parser.add_argument('--out', type=Path, required=True)
    options = parser.parse_args()
    result = development_nll(options.packet, options.agreement, dict(item.split('=', 1) for item in options.forecast))
    options.out.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    for group, item in result['summary'].items():
        print(group, item['endpoints'], {k: round(v, 4) for k, v in item['mean_nll'].items()}, item['lower_than_first'])
