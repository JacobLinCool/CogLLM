"""Score forecasts on development rows against the correlation that reader agreement allows."""

import argparse
import json
from pathlib import Path

import numpy as np

from research.reader_agreement.agreement import (
    DRAWS, TIERS, analyse, build_units, clean, estimable, read_jsonl, show,
)


MIN_FAMILIES, MIN_UNITS = 4, 8
FORECAST_FIELDS = ('probabilities', 'mean', 'means', 'difference')


def development_units(packet, task, archive, part='development'):
    """Units of the scored rows: the development rows, or with `crossfit` every row that has a forecast."""
    rows = read_jsonl(packet / task['file'])
    prefix = f"{task['name']}.{part}."
    if prefix + 'rows' not in archive:
        return {}
    held = [int(i) for i in archive[prefix + 'rows']] if part == 'crossfit' else [
        i for i, row in enumerate(rows) if row['role'] == 1]
    if not held:
        return {}
    if list(archive[prefix + 'rows']) != held or held != sorted(set(held)):
        raise ValueError(f"Forecast rows do not match the scored rows of {task['name']}")
    forecast = {name: archive[prefix + name] for name in FORECAST_FIELDS if prefix + name in archive}
    return build_units(task, [rows[i] for i in held], forecast)


def score(packet, agreement, forecasts, pairs=None, part='development'):
    """Return per-endpoint records, tier means, and paired differences (by default from the first forecast)."""
    packet = Path(packet)
    tiers = {(record['endpoint'], record['score']): record for record in agreement}
    tasks = json.loads((packet / 'index.json').read_text(encoding='utf-8'))['tasks']
    names = list(forecasts)
    archives = {name: np.load(path, allow_pickle=False) for name, path in forecasts.items()}
    records, draws = [], {}
    for task in tasks:
        per_model = {name: development_units(packet, task, archives[name], part) for name in names}
        for label in per_model[names[0]]:
            reference = tiers[task['name'], label]
            base = {'endpoint': task['name'], 'source': task['source'], 'score': label,
                    'primary': reference['primary'], 'tier': reference['tier']}
            for name in names:
                units = per_model[name][label]
                if estimable(units):
                    record, sample = analyse(units, keep=True)
                    record['counted'] = bool(reference['primary'] and record['families'] >= MIN_FAMILIES
                                             and record['units'] >= MIN_UNITS and np.isfinite(record['attained']))
                    if sample is not None:
                        draws[name, task['name'], label] = sample
                else:   # no reader spread: report the plain correlation without a limit
                    plain = analyse(type(units)(units.family, np.full(len(units.n), 2.0), units.mean,
                                                units.var, units.pred), draws=0)
                    record = {'units': plain['units'], 'families': plain['families'],
                              'correlation': plain['correlation'], 'correlation_within': plain['correlation_within'],
                              'reliability': None, 'attained': None, 'counted': False}
                records.append({**base, 'model': name, **record})

    def members(name, level, field):
        return [(r['endpoint'], r['score']) for r in records
                if r['model'] == name and r['tier'] == level and r['counted'] and np.isfinite(r.get(field) or np.nan)]

    summary, differences = {}, {}
    for name in names:
        summary[name] = {}
        for level in TIERS:
            for field in ('attained', 'attained_within'):
                keys = members(name, level, field)
                chosen = [r for r in records if r['model'] == name and (r['endpoint'], r['score']) in set(keys)]
                summary[name].setdefault(level, {'endpoints': len(members(name, level, 'attained'))})[field] = (
                    float(np.mean([r[field] for r in chosen])) if chosen else None)
                if field == 'attained' and chosen:
                    summary[name][level]['correlation'] = float(np.mean([r['correlation'] for r in chosen]))
                    summary[name][level]['attainable'] = float(np.mean([np.sqrt(r['reliability']) for r in chosen]))
    for name, reference in (pairs if pairs is not None else [(name, names[0]) for name in names[1:]]):
        label = f'{name} − {reference}'
        differences[label] = {}
        for level in TIERS:
            for field in ('attained', 'attained_within'):
                shared = sorted(set(members(reference, level, field)) & set(members(name, level, field)))
                if not shared:
                    continue
                point = {m: {(r['endpoint'], r['score']): r.get(field) for r in records if r['model'] == m}
                         for m in (reference, name)}
                gap = np.mean([point[name][key] - point[reference][key] for key in shared])
                sampled = np.nanmean([draws[name, *key][field] - draws[reference, *key][field] for key in shared], axis=0)
                differences[label].setdefault(level, {})[field] = {
                    'endpoints': len(shared), 'difference': float(gap),
                    'interval': [float(x) for x in np.nanpercentile(sampled, [2.5, 97.5])]}
    return {'draws': DRAWS, 'min_families': MIN_FAMILIES, 'min_units': MIN_UNITS,
            'summary': summary, 'differences': differences, 'endpoints': records}


def report(result):
    names = list(result['summary'])
    print('Mean attained share of the attainable correlation, development rows')
    for level in TIERS:
        cells = []
        for name in names:
            cell = result['summary'][name].get(level)
            if cell and cell['attained'] is not None:
                cells.append(f"{name}: {cell['attained']:.3f} (r {cell['correlation']:.3f} of {cell['attainable']:.3f}; "
                             f"within family {show(cell['attained_within'])}; n={cell['endpoints']})")
        if cells:
            print(f'  {level:13s}', ' | '.join(cells))
    for name, levels in result['differences'].items():
        for level, fields in levels.items():
            for field, d in fields.items():
                print(f"  {name} [{level}, {field}]: {d['difference']:+.3f} "
                      f"[{d['interval'][0]:+.3f}, {d['interval'][1]:+.3f}] over {d['endpoints']} endpoints")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--packet', type=Path, required=True)
    parser.add_argument('--agreement', type=Path, required=True)
    parser.add_argument('--forecast', action='append', required=True, help='name=predictions.npz; the first is the reference')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--compare', action='append', default=None, metavar='NAME:REFERENCE',
                        help='paired difference to report; default is every forecast against the first')
    parser.add_argument('--part', choices=('development', 'crossfit'), default='development',
                        help='score the development rows, or every row of cross-fitted forecasts')
    parser.add_argument('--table', action='store_true', help='also print one line per endpoint')
    options = parser.parse_args()
    forecasts = dict(item.split('=', 1) for item in options.forecast)
    pairs = None if options.compare is None else [tuple(item.split(':', 1)) for item in options.compare]
    result = score(options.packet, json.loads(options.agreement.read_text(encoding='utf-8')), forecasts, pairs,
                   options.part)
    options.out.parent.mkdir(parents=True, exist_ok=True)
    options.out.write_text(json.dumps(clean(result), indent=1, ensure_ascii=False, allow_nan=False) + '\n',
                           encoding='utf-8')
    report(result)
    if options.table:
        order = {level: i for i, level in enumerate(TIERS)}
        for r in sorted(result['endpoints'], key=lambda r: (order[r['tier']], r['endpoint'], r['score'], r['model'])):
            limit = None if not r.get('reliability') else float(np.sqrt(r['reliability']))
            print(f"{r['tier']:13s} {r['endpoint'][:44]:44s} {r['model'][:14]:14s} units {r['units']:6d} fam {r['families']:4d} "
                  f"r {show(r['correlation']):>5s} of {show(limit):>5s} attained "
                  f"{show(r.get('attained'), r.get('attained_interval'))} {'' if r['counted'] else '(not counted)'}")
