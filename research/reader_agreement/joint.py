"""Jointly fit every registered endpoint on states of the text, with weights set by reader agreement.

The state at each reading stop is layer-normalised and projected to one shared vector.  Each endpoint
keeps its registered likelihood and reads that vector through its own head.  Arms differ in how many
depths of the backbone they read, how endpoints are weighted, and whether sources share the projection.
"""

from collections import Counter
from hashlib import sha256
from math import ceil
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from research.reader_agreement.agreement import measure
from research.union_training import fit_observations as registered
from research.union_training.fit_observations import evaluate, row_nll, weights


# Chosen among twelve settings on the validation families only, with the archived final-layer states.
SETTINGS = {'width': 64, 'dropout': 0.6, 'input_dropout': 0.5, 'lr': 1e-3, 'weight_decay': 1.0,
            'head_weight_decay': 4.0, 'batch': 128, 'steps': 4000, 'check_every': 100, 'patience': 10, 'floor': 0.1,
            'validation_folds': 5, 'min_validation_families': 5}


def held_for_validation(family, folds):
    return int(sha256(family.encode('utf-8')).hexdigest(), 16) % folds == 0


def split_rows(task, settings):
    """Fitting rows, and the fitting families set aside to choose the stopping point."""
    fitting = np.flatnonzero(task.role == 0)
    families = sorted(set(task.family[fitting]))
    if len(families) < settings['min_validation_families']:
        return fitting, fitting[:0]
    chosen = np.asarray([held_for_validation(name, settings['validation_folds']) for name in task.family[fitting]])
    if not chosen.any() or chosen.all():
        return fitting, fitting[:0]
    kept = fitting[~chosen]
    if task.source in settings.get('share_sources', ()):
        # A nested share of this source's fitting families: the first ones in hash order, at least one.
        order = sorted(set(task.family[kept]), key=lambda name: sha256(('share:' + name).encode('utf-8')).hexdigest())
        keep = order[:max(1, ceil(settings['source_share'] * len(order)))]
        return kept[np.isin(task.family[kept], keep)], fitting[chosen]
    share = settings.get('fitting_share', 1.0)
    if share < 1:   # learning curve: keep a fixed, nested subset of the fitting families
        part = np.asarray([int(sha256(('share:' + name).encode('utf-8')).hexdigest(), 16) % 1000 < share * 1000
                           for name in task.family[kept]])
        kept = kept[part] if part.any() else kept
    return kept, fitting[chosen]


def endpoint_multipliers(packet, tasks, mode, floor):
    """Weight of each endpoint within its source: equal, or by the reliability of its fitting rows."""
    if mode == 'equal':
        return {task.name: 1.0 for task in tasks}
    if mode != 'reliability':
        raise ValueError(f'Unknown endpoint weighting: {mode}')
    measured = {record['endpoint']: record['reliability'] for record in measure(packet, role=0) if record['primary']}
    known = [max(value, floor) for value in measured.values() if value is not None]
    middle = float(np.median(known))
    raw = {task.name: middle if measured[task.name] is None else max(measured[task.name], floor) for task in tasks}
    by_source = {}
    for task in tasks:
        by_source.setdefault(task.source, []).append(raw[task.name])
    return {task.name: raw[task.name] / float(np.mean(by_source[task.source])) for task in tasks}


def head(task, width):
    """The registered head for this likelihood, reading a vector of the given width."""
    shim = SimpleNamespace(likelihood=task.likelihood, states=('shared',), coordinates=task.coordinates,
                           output_width=task.output_width)
    previous, registered.STATE_WIDTH = registered.STATE_WIDTH, width
    try:
        return registered.Measurement(shim)
    finally:
        registered.STATE_WIDTH = previous


class Projection(nn.Module):
    def __init__(self, depths, hidden, settings):
        super().__init__()
        self.scalars = int(settings.get('scalars', 0))    # scalar features stored at the start of the last slot
        vectors = depths - (1 if self.scalars else 0)
        self.maps = nn.ModuleList(nn.Linear(hidden, settings['width'], bias=False) for _ in range(vectors))
        if self.scalars:
            self.scalar_map = nn.Linear(self.scalars, settings['width'], bias=False)
        self.bias = nn.Parameter(torch.zeros(settings['width']))
        self.input_dropout = nn.Dropout(settings['input_dropout'])
        self.dropout = nn.Dropout(settings['dropout'])
        for layer in self.maps:
            nn.init.normal_(layer.weight, std=hidden ** -0.5)

    def forward(self, states):
        """states: [..., depths, hidden] -> [..., width]"""
        if self.scalars:
            numbers, states = states[..., -1, :self.scalars].float(), states[..., :-1, :]
        states = self.input_dropout(F.layer_norm(states.float(), states.shape[-1:]))
        total = sum(layer(states[..., depth, :]) for depth, layer in enumerate(self.maps))
        if self.scalars:
            total = total + self.scalar_map(numbers)
        return self.dropout(torch.tanh((total + self.bias) / len(self.maps) ** 0.5))


class Reader(nn.Module):
    """Shared (or per-source) projection of the reading state, followed by one head per endpoint."""

    def __init__(self, tasks, depths, hidden, settings, separate_sources=False):
        super().__init__()
        owners = sorted({task.source for task in tasks}) if separate_sources else ['shared']
        self.separate = separate_sources
        self.projections = nn.ModuleDict({'p_' + name: Projection(depths, hidden, settings) for name in owners})
        self.heads = nn.ModuleDict({task.name: head(task, settings['width']) for task in tasks})

    def read(self, task, states, available):
        projection = self.projections['p_' + (task.source if self.separate else 'shared')]
        return self.heads[task.name](projection(states), available)

    def by_observation(self, task, cache, rows):
        positions = task.coordinates[rows]
        return self.read(task, cache[positions.clamp_min(0)], positions >= 0)


def mean_loss(model, task, cache, rows, row_weight):
    """Mean negative log likelihood per response over the given rows."""
    index = torch.as_tensor(rows, device=cache.device)
    weight = torch.as_tensor(row_weight, device=cache.device, dtype=torch.float32)
    loss = row_nll(task, model.by_observation(task, cache, index), task.response[index])
    return loss.dot(weight) / float(np.dot(task.trials[rows], row_weight))


def fit(tasks, cache, packet, *, weighting, separate_sources=False, seed=1729, settings=SETTINGS, log=print,
        build=None, select=None):
    """Train one arm.  Returns the fitted model and a record of the run.

    `build(tasks, cache, settings)` may supply another reader with the same `by_observation` interface.
    `select`, a set of source names, makes the validation loss of those sources alone decide when to stop
    and which state to keep.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = (build(tasks, cache, settings) if build is not None
             else Reader(tasks, cache.shape[1], cache.shape[2], settings, separate_sources)).to(cache.device)
    def kind(name):
        if name.endswith('weight') and name.startswith('projections'):
            return 'weight_decay'
        return 'head_weight_decay' if name.endswith('linear.weight') else None

    named = list(model.named_parameters())
    optimizer = torch.optim.AdamW(
        [{'params': [p for name, p in named if kind(name) == key], 'weight_decay': settings.get(key, 0.0) if key else 0.0}
         for key in ('weight_decay', 'head_weight_decay', None)], lr=settings['lr'])
    multiplier = endpoint_multipliers(packet, tasks, weighting, settings['floor'])
    per_source = Counter(task.source for task in tasks)
    coefficient = {task.name: multiplier[task.name] / (len(per_source) * per_source[task.source]) for task in tasks}
    if select and 'select_share' in settings:
        # The selected sources carry this share of the training loss; the other sources share the rest equally.
        mine = [name for name in per_source if name in select]
        others = len(per_source) - len(mine)
        if not mine or not others:
            raise ValueError('select_share needs both selected and other sources')
        coefficient = {task.name: multiplier[task.name] / per_source[task.source] * (
            settings['select_share'] / len(mine) if task.source in select else (1 - settings['select_share']) / others)
            for task in tasks}
    parts = {task.name: split_rows(task, settings) for task in tasks}
    row_weight = {task.name: {int(row): w for row, w in zip(np.flatnonzero(task.role == 0),
                                                           weights(task, np.flatnonzero(task.role == 0)))}
                  for task in tasks}
    order = {task.name: rng.permutation(parts[task.name][0]) for task in tasks}
    cursor = Counter()
    groups = ['selected'] if select else sorted(per_source) if separate_sources else ['all']

    def batch(task):
        rows, size = order[task.name], settings['batch']
        if cursor[task.name] + size > len(rows):
            order[task.name], cursor[task.name] = rng.permutation(parts[task.name][0]), 0
            rows = order[task.name]
        chosen = rows[cursor[task.name]:cursor[task.name] + size]
        cursor[task.name] += size
        return chosen

    @torch.no_grad()
    def validate():
        model.eval()
        totals = Counter()
        for task in tasks:
            rows = parts[task.name][1]
            if len(rows):
                value = float(mean_loss(model, task, cache, rows, [row_weight[task.name][int(r)] for r in rows]))
                totals[task.source if separate_sources else 'all'] += coefficient[task.name] * value
                totals['overall'] += coefficient[task.name] * value
                if select and task.source in select:
                    totals['selected'] += coefficient[task.name] * value
                detail[task.name] = value
        model.train()
        return totals

    def owned(group):
        if group in ('all', 'selected'):
            return list(model.state_dict())
        names = {task.name for task in tasks if task.source == group}
        return [key for key in model.state_dict()
                if key.startswith(f'projections.p_{group}.') or key.split('.')[1] in names and key.startswith('heads.')]

    detail = {}
    best = {group: (float('inf'), 0) for group in groups + ['overall']}
    kept = {}
    history = []
    started = perf_counter()
    model.train()
    for step in range(1, settings['steps'] + 1):
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for task in tasks:
            rows = batch(task)
            total = total + coefficient[task.name] * mean_loss(
                model, task, cache, rows, [row_weight[task.name][int(r)] for r in rows])
        total.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        optimizer.step()
        if step % settings['check_every'] == 0:
            scores = validate()
            state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            improved_overall = scores['overall'] < best['overall'][0] - 1e-5
            if improved_overall:
                best['overall'] = (scores['overall'], step)
            for group in groups:
                # A source with no validation rows follows the overall stopping point.
                value, better = (scores[group], scores[group] < best[group][0] - 1e-5) if group in scores else (
                    None, improved_overall)
                if better:
                    best[group] = (value if value is not None else scores['overall'], step)
                    kept.update({key: state[key] for key in owned(group)})
            history.append({'step': step, 'train': float(total.detach()), 'validation': scores['overall'],
                            'by_endpoint': dict(detail), 'seconds': perf_counter() - started})
            log(f'  step {step:5d} train {float(total.detach()):.4f} validation {scores["overall"]:.4f}', flush=True)
            if step - max(best[group][1] for group in groups) >= settings['patience'] * settings['check_every']:
                break
    model.load_state_dict({**model.state_dict(), **kept})
    model.eval()
    record = {'weighting': weighting, 'separate_sources': separate_sources, 'seed': seed, 'settings': settings,
              'select': sorted(select) if select else None,
              'steps': step, 'selected_step': {group: best[group][1] for group in groups},
              'validation': best['overall'][0], 'seconds': perf_counter() - started, 'history': history,
              'multipliers': multiplier,
              'fitting_rows': int(sum(len(parts[task.name][0]) for task in tasks)),
              'validation_rows': int(sum(len(parts[task.name][1]) for task in tasks)),
              'parameters': int(sum(p.numel() for p in model.parameters()))}
    return model, record


@torch.no_grad()
def write_forecasts(model, cache, tasks, path, batch=1024):
    """Forecasts for fitting and development rows in the registered archive layout."""
    model.eval()
    return evaluate(model.by_observation, cache, tasks, batch, path)
