"""Measure how much readers agree on each registered response, and score forecasts against that limit.

One *unit* is one measured item: a text position or version together with the
readers who responded to it.  For every endpoint the variance of a single
response is split into the part that depends on the unit and the part that
remains between readers who saw the same unit.

    agreement    share of one response's variance explained by the unit
    reliability  share of the variance of the observed unit means that is a
                 real difference between units rather than reader sampling

A forecast is scored by its correlation with the observed unit means.  The
square root of the reliability is the correlation a forecast of the true unit
means would reach, so `correlation / sqrt(reliability)` is the share of the
attainable correlation that the forecast reached.
"""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


DRAWS = 2000
SEED = 20261127
MIN_CEILING_RELIABILITY = 0.05
# Fixed in protocol.md before any forecast was scored.
AGREE, CLEAN, HALF = 0.25, 0.75, 0.50
TIERS = ('agree', 'clean_mean', 'half_noise', 'mostly_noise', 'unknown')


@dataclass
class Units:
    family: np.ndarray
    n: np.ndarray            # readers per unit; nan when only a published error is known
    mean: np.ndarray         # units x dimensions
    var: np.ndarray          # population variance within the unit, units x dimensions
    pred: np.ndarray | None = None
    noise: np.ndarray | None = None  # known sampling variance of the unit mean, units x dimensions


def read_jsonl(path):
    with open(path, encoding='utf-8') as source:
        return [json.loads(line) for line in source]


def _counts(counts, values):
    counts = np.asarray(counts, float)
    total = counts.sum()
    mean = float(counts @ values / total)
    return total, [mean], [max(float(counts @ values ** 2 / total) - mean * mean, 0.0)]


def hazards(probabilities, stops):
    """First-event masses at the visited stops -> chance of a first report among readers still at risk."""
    mass = np.asarray(probabilities[:stops], float)
    survival = 1.0 - np.concatenate(([0.0], np.cumsum(mass)[:-1]))
    return mass / np.clip(survival, 1e-9, None)


def build_units(task, rows, forecast=None):
    """Return {score label: Units}.  `forecast` holds arrays aligned with `rows`."""
    kind, labels = task['likelihood'], task['labels']
    family, n, mean, var, pred = [], [], [], [], []

    def add(row, total, m, v, p=None):
        family.append(row['family']); n.append(total); mean.append(m); var.append(v); pred.append(p)

    def chance(i):
        return None if forecast is None else np.asarray(forecast['probabilities'][i], float)

    if kind == 'known_error_gaussian':
        values = np.asarray([row['outcome'] for row in rows], float)
        return {'published coefficient': Units(
            np.asarray([row['family'] for row in rows]), np.full(len(rows), np.nan), values[:, :1],
            np.zeros((len(rows), 1)), None if forecast is None else np.asarray(forecast['mean'], float)[:, None],
            values[:, 1:] ** 2)}
    if kind == 'paired_gaussian':
        groups = defaultdict(list)
        for i, row in enumerate(rows):
            groups[row['family'], json.dumps(row['coordinates'])].append(i)
        result = {}
        for label, pick, key in (('rating after reading', lambda o: o[1], 'means'),
                                 ('change in rating', lambda o: o[1] - o[0], 'difference')):
            fam, count, m, v, p = [], [], [], [], []
            for (name, _), members in groups.items():
                x = np.asarray([pick(rows[i]['outcome']) for i in members], float)
                fam.append(name); count.append(len(x)); m.append([x.mean()]); v.append([x.var()])
                if forecast is not None:
                    values = np.asarray(forecast[key], float)[members]
                    p.append([float((values[:, 1] if values.ndim == 2 else values).mean())])
            result[label] = Units(np.asarray(fam), np.asarray(count, float), np.asarray(m), np.asarray(v),
                                  np.asarray(p) if p else None)
        return result
    if kind == 'gaussian':
        label = 'mean reported value'
        for i, row in enumerate(rows):
            count, m, v = row['outcome']
            add(row, count, [m], [v], None if forecast is None else [float(forecast['mean'][i])])
    elif kind == 'first_event':
        label = 'first report among readers still at risk'
        binary = np.array([0.0, 1.0])
        for i, row in enumerate(rows):
            counts = np.asarray(row['outcome'], float)
            at_risk = counts[::-1].cumsum()[::-1]
            rate = None if forecast is None else hazards(forecast['probabilities'][i], len(counts) - 1)
            for stop in range(len(counts) - 1):
                if at_risk[stop] > 0:
                    add(row, *_counts([at_risk[stop] - counts[stop], counts[stop]], binary),
                        None if rate is None else [float(rate[stop])])
    elif kind == 'choice':
        label = 'answered correctly'
        binary = np.array([0.0, 1.0])
        for i, row in enumerate(rows):
            counts, key = np.asarray(row['outcome'], float), row['correct_index']
            add(row, *_counts([counts.sum() - counts[key], counts[key]], binary),
                None if forecast is None else [float(chance(i)[key])])
    elif kind in ('ordinal', 'ordinal_binary'):
        levels = len(labels) if kind == 'ordinal' else len(labels) // 2
        label = f'rating on {levels} ordered levels'
        values = np.arange(len(labels), dtype=float) if kind == 'ordinal' else np.arange(len(labels)) // 2 * 1.0
        for i, row in enumerate(rows):
            add(row, *_counts(row['outcome'], values), None if forecast is None else [float(chance(i) @ values)])
    elif kind == 'hurdle_ordinal':
        label = 'word marked'
        binary = np.array([0.0, 1.0])
        for i, row in enumerate(rows):
            counts = np.asarray(row['outcome'], float)
            add(row, *_counts([counts[0], counts[1:].sum()], binary),
                None if forecast is None else [float(1.0 - chance(i)[0])])
    elif kind in ('categorical', 'ordered_choice') and len(labels) == 2:
        label = f'chose {labels[1]!r} over {labels[0]!r}'
        binary = np.array([0.0, 1.0])
        for i, row in enumerate(rows):
            add(row, *_counts(row['outcome'], binary), None if forecast is None else [float(chance(i)[1])])
    elif kind == 'categorical':
        label = f'choice among {len(labels)} categories'
        for i, row in enumerate(rows):
            counts = np.asarray(row['outcome'], float)
            share = counts / counts.sum()
            add(row, counts.sum(), list(share), list(share * (1 - share)),
                None if forecast is None else list(chance(i)[:len(share)]))
    else:
        raise ValueError(f'Unregistered likelihood: {kind}')
    return {label: Units(np.asarray(family), np.asarray(n, float), np.asarray(mean, float), np.asarray(var, float),
                         None if forecast is None else np.asarray(pred, float))}


def analyse(units, draws=DRAWS, seed=SEED, keep=False):
    """Agreement, reliability and (with a forecast) correlation, each with a family-bootstrap interval.

    Unit means count equally, as they do when a forecast is scored.  Each unit's sampling variance comes
    from its own readers, so the estimate stays right when units differ in how many readers they have.
    With `keep`, also return the resampled values.  Two forecasts of the same units share the seed and
    therefore the resamples, which makes their difference a paired comparison.
    """
    keys, index = np.unique(units.family, return_inverse=True)
    families = len(keys)

    def total(x):
        out = np.zeros((families,) + x.shape[1:])
        np.add.at(out, index, x)
        return out

    mean, known = units.mean, units.noise is not None
    count = total(np.ones(len(mean)))
    multi = count >= 2
    if known:
        noise_unit = units.noise.sum(1)
    else:
        n = units.n
        within_unit = (n[:, None] * units.var).sum(1)                 # (n - 1) x unbiased variance
        within, freedom = total(within_unit), total(n - 1)
        pooled = within.sum() / max(freedom.sum(), 1.0)
        # Sampling variance of each unit mean; a unit with one reader borrows the pooled reader variance.
        noise_unit = np.where(n >= 2, within_unit / np.maximum(n * (n - 1), 1.0), pooled / n)
        # Reader-weighted sums for agreement, which describes one response rather than one unit mean.
        weight, square = total(n), total(n ** 2)
        weighted, weighted_square = total(n[:, None] * mean), total((n[:, None] * mean ** 2).sum(1))
        between_f = np.where(multi, weighted_square - (weighted ** 2).sum(1) / np.where(weight > 0, weight, 1), 0.0)
        scale_f = np.where(multi, weight - square / np.where(weight > 0, weight, 1), 0.0)
    noise = total(noise_unit)
    noise_within = np.where(multi, noise * (1 - 1 / count), 0.0)
    plain, plain_square = total(mean), total((mean ** 2).sum(1))
    centred = np.where(multi, plain_square - (plain ** 2).sum(1) / count, 0.0)
    free_f = np.where(multi, count - 1, 0.0)
    scored = units.pred is not None
    if scored:
        pred = units.pred
        guess, guess_square, cross = total(pred), total((pred ** 2).sum(1)), total((pred * mean).sum(1))
        centred_guess = np.where(multi, guess_square - (guess ** 2).sum(1) / count, 0.0)
        centred_cross = np.where(multi, cross - (guess * plain).sum(1) / count, 0.0)

    def solve(w):
        w = np.atleast_2d(w).astype(float)
        items = w @ count
        with np.errstate(divide='ignore', invalid='ignore'):
            spread = (w @ plain_square - ((w @ plain) ** 2).sum(1) / items) / (items - 1)   # variance of unit means
            spread_within = (w @ centred) / (w @ free_f)
            real = np.maximum(spread - (w @ noise) / items, 0.0)
            real_within = np.maximum(spread_within - (w @ noise_within) / (w @ free_f), 0.0)
            if known:
                agreement = agreement_within = np.full(len(w), np.nan)
            else:
                single = np.where(w @ freedom > 0, (w @ within) / (w @ freedom), np.nan)
                people = w @ weight
                between = np.maximum((w @ weighted_square - ((w @ weighted) ** 2).sum(1) / people - (items - 1) * single)
                                     / (people - (w @ square) / people), 0.0)
                between_within = np.maximum(((w @ between_f) - (w @ free_f) * single) / (w @ scale_f), 0.0)
                agreement, agreement_within = between / (between + single), between_within / (between_within + single)
            out = {'agreement': agreement, 'agreement_within': agreement_within,
                   'reliability': real / spread, 'reliability_within': real_within / spread_within}
            if scored:
                var_guess = w @ guess_square - ((w @ guess) ** 2).sum(1) / items
                covariance = w @ cross - ((w @ guess) * (w @ plain)).sum(1) / items
                out['correlation'] = covariance / np.sqrt(var_guess * spread * (items - 1))
                out['correlation_within'] = (w @ centred_cross) / np.sqrt((w @ centred_guess) * (w @ centred))
                for suffix in ('', '_within'):
                    limit = np.where(out['reliability' + suffix] >= MIN_CEILING_RELIABILITY,
                                     np.sqrt(out['reliability' + suffix]), np.nan)
                    out['attained' + suffix] = out['correlation' + suffix] / limit
        return out

    point = {name: float(value[0]) for name, value in solve(np.ones(families)).items()}
    record = {'units': int(len(mean)), 'families': int(families), 'families_with_several_units': int(multi.sum()),
              'readers_per_unit': None if known else float(np.median(units.n)), **point}
    sample = None
    if families >= 2 and draws:
        sample = solve(np.random.default_rng(seed).multinomial(families, np.ones(families) / families, size=draws))
        for name, value in sample.items():
            finite = value[np.isfinite(value)]
            record[name + '_interval'] = ([float(x) for x in np.percentile(finite, [2.5, 97.5])]
                                          if len(finite) >= draws // 2 else None)
    return (record, sample) if keep else record


def estimable(units):
    """Reader spread can be measured only when units carry several readers or a published error."""
    return units.noise is not None or float(np.median(units.n)) >= 2


def tier(record):
    if record is None or record.get('reliability') is None:
        return 'unknown'
    reliable, agree = record['reliability'], record['agreement']
    if reliable >= 0.8 and agree == agree and agree >= AGREE:
        return 'agree'
    return 'clean_mean' if reliable >= CLEAN else 'half_noise' if reliable >= HALF else 'mostly_noise'


def measure(packet, role=None):
    """Agreement record for the primary score of each endpoint in a prepared packet."""
    packet = Path(packet)
    records = []
    for task in json.loads((packet / 'index.json').read_text(encoding='utf-8'))['tasks']:
        rows = [row for row in read_jsonl(packet / task['file']) if role is None or row['role'] == role]
        for position, (label, units) in enumerate(build_units(task, rows).items() if rows else ()):
            base = {'endpoint': task['name'], 'source': task['source'], 'likelihood': task['likelihood'],
                    'score': label, 'primary': position == 0}
            if estimable(units):
                record = {**base, **analyse(units)}
            else:
                record = {**base, 'units': len(units.mean), 'families': len(set(units.family)),
                          'readers_per_unit': float(np.median(units.n)), 'reliability': None, 'agreement': None}
            records.append({**record, 'tier': tier(record)})
    return records


def clean(value):
    """Replace non-finite numbers with null so the stored JSON is standard."""
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def show(value, interval=None):
    if value is None or value != value:
        return '–'
    text = f'{value:.2f}'
    return text if not interval else f'{text} [{interval[0]:.2f}, {interval[1]:.2f}]'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('packet', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    options = parser.parse_args()
    records = measure(options.packet)
    options.out.parent.mkdir(parents=True, exist_ok=True)
    options.out.write_text(json.dumps(clean(records), indent=1, ensure_ascii=False, allow_nan=False) + '\n',
                           encoding='utf-8')
    for record in sorted(records, key=lambda r: (TIERS.index(r['tier']), -(r['reliability'] or 0))):
        print(f"{record['tier']:13s} {record['endpoint']:50s} {record['score'][:28]:28s} units {record['units']:6d} "
              f"families {record['families']:5d} agreement {show(record['agreement']):5s} "
              f"reliability {show(record['reliability'], record.get('reliability_interval'))}")
