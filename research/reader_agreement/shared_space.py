"""What limits sharing a projection, and can a projection learned without responses serve a small source?

Six fits per target source, share of its fitting families and seed: alone, together, together with a wider
shared vector, together with the target carrying half of the training loss, and two fits that train only the
target's heads on a fixed projection.  The fixed projections come from the texts of the other sources alone:
PCA whitening, and a linear map trained with the LeJEPA loss (a prediction loss plus SIGReg).  The comparison is
fixed in protocol.md, "What limits sharing, and a projection learned without responses".

    python -m research.reader_agreement.shared_space --stage prepare --out OUT --seed 1729
    python -m research.reader_agreement.shared_space --stage fit --out OUT --fit together --share 12 --seed 1729
    python -m research.reader_agreement.shared_space --stage pool --out OUT --share 12 --seed 1729
"""

import argparse
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from research.reader_agreement.agreement import clean
from research.reader_agreement.joint import SETTINGS, Reader, fit, write_forecasts
from research.reader_agreement.local import PACKET, SHARDS, final_states, load_states
from research.reader_agreement.small_data import TARGETS, pool
from research.union_training.fit_observations import load_tasks


SHARES = {'12': 0.125, '100': 1.0}
FITS = ('alone', 'together', 'together-128', 'together-half', 'whitened', 'predictive')
FIXED = ('whitened', 'predictive')
# The same 1,000 steps of patience, checked four times as often; heads on a fixed projection need more than the
# 4,000 steps of the frozen arms (protocol.md, step limit changed after a pilot).
CHECKS = {'check_every': 25, 'patience': 40, 'steps': 20000}
PREDICTIVE = {'width': 64, 'hidden': 256, 'lambda': 0.05, 'slices': 1024, 'points': 17, 'span': 5.0,
              'stops': 512, 'pairs': 512, 'ahead': 8, 'lr': 1e-3, 'steps': 20000, 'check_every': 500,
              'patience': 10, 'held_out_folds': 10, 'validation_batches': 8}


def layer_normed(matrix, rows, device, chunk=16384):
    """Layer-normalised states at the given rows, as the reader's projection sees them."""
    return torch.cat([F.layer_norm(matrix[torch.as_tensor(rows[i:i + chunk], device=matrix.device)].to(device).float(),
                                   (matrix.shape[1],)) for i in range(0, len(rows), chunk)])


class Corpus:
    """Reading stops of the packet grouped by document, and which sources and roles read each document."""

    def __init__(self, lookup, tasks):
        self.size = len(lookup)
        self.document = np.empty(self.size, dtype=object)
        self.position = np.empty(self.size, dtype=np.int64)
        for (document, stop), index in lookup.items():
            self.document[index], self.position[index] = document, stop
        self.readers = defaultdict(set)    # document -> {(source, role)}
        for task in tasks:
            coordinates = task.coordinates.cpu().numpy() if torch.is_tensor(task.coordinates) else task.coordinates
            for row, role in zip(coordinates, task.role):
                for index in row[row >= 0]:
                    self.readers[self.document[index]].add((task.source, int(role)))

    def training_documents(self, target):
        """Fitting documents of the other sources that no row of the target reads and no development row reads."""
        return sorted(document for document, readers in self.readers.items()
                      if any(source != target and role == 0 for source, role in readers)
                      and not any(source == target or role != 0 for source, role in readers))

    def stops(self, documents):
        """Stop indices of these documents, each document's stops in reading order."""
        wanted = set(documents)
        grouped = defaultdict(list)
        for index in range(self.size):
            if self.document[index] in wanted:
                grouped[self.document[index]].append(index)
        return {document: sorted(rows, key=lambda i: self.position[i]) for document, rows in grouped.items()}


def participation(values):
    """Participation ratio of the covariance: how many directions carry the variance, from 1 to the width."""
    eigenvalues = np.clip(np.linalg.eigvalsh(np.cov(values.cpu().double().numpy(), rowvar=False)), 0, None)
    return float(eigenvalues.sum() ** 2 / (eigenvalues ** 2).sum())


def whitened(matrix, rows, width, device):
    """Centre the layer-normalised states and project them on their leading principal directions at unit variance."""
    total, outer = torch.zeros(matrix.shape[1], dtype=torch.float64), torch.zeros(matrix.shape[1], matrix.shape[1],
                                                                                    dtype=torch.float64)
    for i in range(0, len(rows), 16384):
        part = layer_normed(matrix, rows[i:i + 16384], device).cpu().double()
        total += part.sum(0)
        outer += part.T @ part
    mean = total / len(rows)
    covariance = outer / len(rows) - torch.outer(mean, mean)
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    eigenvalues, eigenvectors = eigenvalues.flip(0)[:width], eigenvectors.flip(1)[:, :width]
    weight = (eigenvectors / eigenvalues.sqrt()).T
    return weight.float(), (-weight @ mean).float(), {'kept_variance': float(eigenvalues.sum() / covariance.trace()),
                                                       'smallest_kept_eigenvalue': float(eigenvalues[-1])}


def sigreg(values, directions, points, span):
    """SIGReg: the Epps-Pulley statistic of each one-dimensional projection against N(0, 1), averaged."""
    t = torch.linspace(-span, span, points, device=values.device)
    target = torch.exp(-0.5 * t ** 2)
    projected = (values @ directions).unsqueeze(-1) * t                       # stops, directions, points
    error = (projected.cos().mean(0) - target) ** 2 + projected.sin().mean(0) ** 2
    return (torch.trapezoid(error * target, t, dim=-1) * values.shape[0]).mean()


def random_directions(width, count, generator, device):
    directions = torch.randn(width, count, generator=generator)
    return (directions / directions.norm(dim=0)).to(device)


class Pairs:
    """Draw a stop and a later stop of the same document among the next few, with the token gap between them."""

    def __init__(self, grouped, position, ahead):
        first, start, count, flat = [], [], [], []
        for rows in grouped.values():
            base = len(flat)
            flat.extend(rows)
            for k in range(len(rows) - 1):
                first.append(base + k)
                count.append(min(ahead, len(rows) - 1 - k))
        self.flat = np.asarray(flat)
        self.first = np.asarray(first)
        self.count = np.asarray(count)
        self.position = position
        self.all_stops = self.flat

    def draw(self, size, rng):
        pick = rng.integers(len(self.first), size=size)
        here = self.first[pick]
        there = here + 1 + (rng.random(size) * self.count[pick]).astype(np.int64)
        source, target = self.flat[here], self.flat[there]
        gap = np.log1p(self.position[target] - self.position[source]).astype(np.float32)
        return source, target, gap


def predictive(matrix, grouped, position, seed, device, settings=PREDICTIVE, log=print):
    """Train a linear map with the LeJEPA loss on these documents; return the map with the lowest held-out loss."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    held = {document for document in grouped
            if int(sha256(('predictive:' + document).encode('utf-8')).hexdigest(), 16) % settings['held_out_folds'] == 0}
    training = Pairs({d: r for d, r in grouped.items() if d not in held}, position, settings['ahead'])
    validation = Pairs({d: r for d, r in grouped.items() if d in held}, position, settings['ahead'])
    width, hidden = settings['width'], matrix.shape[1]
    encoder = nn.Linear(hidden, width).to(device)
    nn.init.normal_(encoder.weight, std=hidden ** -0.5)
    nn.init.zeros_(encoder.bias)
    predictor = nn.Sequential(nn.Linear(width + 1, settings['hidden']), nn.GELU(),
                              nn.Linear(settings['hidden'], width)).to(device)
    optimizer = torch.optim.AdamW([*encoder.parameters(), *predictor.parameters()], lr=settings['lr'], weight_decay=0.0)
    generator = torch.Generator().manual_seed(seed)

    def loss(source, target, gap, stops, directions):
        here, there = encoder(layer_normed(matrix, source, device)), encoder(layer_normed(matrix, target, device))
        guess = predictor(torch.cat([here, torch.as_tensor(gap, device=device)[:, None]], 1))
        prediction = (guess - there).square().mean()
        spread = sigreg(encoder(layer_normed(matrix, stops, device)), directions, settings['points'], settings['span'])
        return (1 - settings['lambda']) * prediction + settings['lambda'] * spread, prediction, spread

    fixed_rng = np.random.default_rng(0)
    fixed_generator = torch.Generator().manual_seed(0)
    checks = [(*validation.draw(settings['pairs'], fixed_rng),
               validation.all_stops[fixed_rng.integers(len(validation.all_stops), size=settings['stops'])],
               random_directions(width, settings['slices'], fixed_generator, device))
              for _ in range(settings['validation_batches'])]
    best, kept, history, started = (float('inf'), 0), None, [], perf_counter()
    for step in range(1, settings['steps'] + 1):
        source, target, gap = training.draw(settings['pairs'], rng)
        stops = training.all_stops[rng.integers(len(training.all_stops), size=settings['stops'])]
        total, _, _ = loss(source, target, gap, stops, random_directions(width, settings['slices'], generator, device))
        optimizer.zero_grad(set_to_none=True)
        total.backward()
        optimizer.step()
        if step % settings['check_every'] == 0:
            with torch.no_grad():
                parts = np.asarray([[float(x) for x in loss(*check)] for check in checks]).mean(0)
            history.append({'step': step, 'train': float(total.detach()), 'validation': float(parts[0]),
                            'prediction': float(parts[1]), 'sigreg': float(parts[2])})
            log(f'  predictive step {step:6d} train {float(total.detach()):.4f} held-out {parts[0]:.4f} '
                f'(prediction {parts[1]:.4f}, SIGReg {parts[2]:.4f})', flush=True)
            if parts[0] < best[0] - 1e-5:
                best = (float(parts[0]), step)
                kept = (encoder.weight.detach().clone(), encoder.bias.detach().clone())
            if step - best[1] >= settings['patience'] * settings['check_every']:
                break
    with torch.no_grad():
        sample = validation.all_stops[np.random.default_rng(1).integers(len(validation.all_stops), size=8192)]
        values = layer_normed(matrix, sample, device) @ kept[0].T + kept[1]
    record = {'settings': settings, 'seed': seed, 'selected_step': best[1], 'held_out_loss': best[0], 'steps': step,
              'seconds': perf_counter() - started, 'history': history,
              'training_documents': len(grouped) - len(held), 'held_out_documents': len(held),
              'training_pair_starts': int(len(training.first)),
              'held_out_mean_variance': float(values.var(0).mean()), 'held_out_participation': participation(values)}
    return kept[0].cpu(), kept[1].cpu(), record


def projection_path(out, kind, source, seed):
    return out / 'projections' / (f'{kind}-{source}.pt' if kind == 'whitened' else f'{kind}-{source}-{seed}.pt')


def prepare(out, seed, targets, matrix, corpus, device):
    """Fit the fixed projections of every target, left out of the texts they are learned from."""
    for source in targets:
        for kind in FIXED:
            path = projection_path(out, kind, source, seed)
            if path.exists():
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            grouped = corpus.stops(corpus.training_documents(source))
            rows = np.concatenate([np.asarray(r) for r in grouped.values()])
            if kind == 'whitened':
                weight, bias, record = whitened(matrix, rows, PREDICTIVE['width'], device)
                record.update({'documents': len(grouped), 'stops': int(len(rows))})
            else:
                weight, bias, record = predictive(matrix, grouped, corpus.position, seed, device,
                                                  log=lambda *a, **k: None)
            torch.save({'weight': weight, 'bias': bias}, path)
            path.with_suffix('.json').write_text(json.dumps(clean(record), indent=1) + '\n', encoding='utf-8')
            print(f'{kind:10s} {source:16s} seed {seed} documents {len(grouped):6d} stops {len(rows):7d} '
                  f"{'selected step %d held-out %.4f' % (record['selected_step'], record['held_out_loss']) if kind == 'predictive' else 'kept variance %.3f' % record['kept_variance']}",
                  flush=True)


def fixed_reader(weight, bias):
    """A reader whose projection is the given map, frozen, so that only the heads train."""
    def build(tasks, cache, settings):
        model = Reader(tasks, cache.shape[1], cache.shape[2], settings)
        projection = model.projections['p_shared']
        if projection.maps[0].weight.shape != weight.shape:
            raise ValueError('Fixed projection does not match the reader width')
        with torch.no_grad():
            projection.maps[0].weight.copy_(weight)
            projection.bias.copy_(bias)
        projection.maps[0].weight.requires_grad_(False)
        projection.bias.requires_grad_(False)
        return model
    return build


def run(out, name, share, seed, targets, device, layers=None, cache=None, lookup=None, packet=PACKET, until=None):
    if cache is None:
        cache, lookup = load_states(layers, device)
    tasks = load_tasks(packet, lookup, device)
    for source in targets:
        target = out / f'share-{share}' / f'seed-{seed}' / f'{name}-{source}'
        if (target / 'fitting.json').exists():
            continue
        if until is not None and until():
            print(f'share {share} seed {seed} {name} {source}: no time left', flush=True)
            return
        mine = [task for task in tasks if task.source == source]
        settings = {**SETTINGS, **CHECKS, 'share_sources': [source], 'source_share': SHARES[share]}
        build = None
        if name == 'together-128':
            settings['width'] = 128
        if name == 'together-half':
            settings['select_share'] = 0.5
        if name in FIXED:
            settings['input_dropout'] = 0.0
            stored = torch.load(projection_path(out, name, source, seed), map_location='cpu')
            build = fixed_reader(stored['weight'], stored['bias'])
        target.mkdir(parents=True, exist_ok=True)
        model, record = fit(tasks if name.startswith('together') else mine, cache, packet, weighting='reliability',
                            seed=seed, settings=settings, select={source}, build=build, log=lambda *a, **k: None)
        write_forecasts(model, cache, mine, target / 'predictions.npz')
        selected = [entry for entry in record.pop('history') if entry['step'] == record['selected_step']['selected']]
        record['selected_validation'] = {key: selected[0]['by_endpoint'][key] for key in
                                         (task.name for task in mine) if key in selected[0]['by_endpoint']}
        record['trainable_parameters'] = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
        (target / 'fitting.json').write_text(json.dumps(clean(record), indent=1) + '\n', encoding='utf-8')
        print(f"share {share} seed {seed} {name:13s} {source:16s} stopped {record['steps']:5d} "
              f"selected {record['selected_step']['selected']:5d} target validation "
              f"{np.mean(list(record['selected_validation'].values())):.4f} {record['seconds']:4.0f} s", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--stage', choices=('prepare', 'fit', 'pool'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--fit', choices=FITS)
    parser.add_argument('--share', choices=list(SHARES))
    parser.add_argument('--seed', type=int, default=1729)
    parser.add_argument('--targets', nargs='+', default=list(TARGETS), choices=list(TARGETS))
    parser.add_argument('--device', default='mps' if torch.backends.mps.is_available() else 'cpu')
    parser.add_argument('--layers', type=Path, help='folder of four-depth states (protocol.md, "Four depths")')
    parser.add_argument('--fits', nargs='+', default=list(FITS), choices=list(FITS), help='fits to pool')
    options = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device(options.device)
    if options.stage == 'prepare':
        matrix, lookup = final_states(PACKET, SHARDS)
        corpus = Corpus(lookup, load_tasks(PACKET, lookup, torch.device('cpu')))
        prepare(options.out, options.seed, options.targets, torch.from_numpy(matrix).to(device), corpus, device)
    elif options.stage == 'fit':
        run(options.out, options.fit, options.share, options.seed, options.targets, device, options.layers)
    else:
        print(*pool(options.out, options.share, options.seed, options.targets, options.fits))
