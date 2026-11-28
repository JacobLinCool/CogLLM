"""Do the sources share what they learn, and do they agree on difficulty?

Every source is fitted alone.  Its projection is then frozen under each target's heads (how much one source's
projection carries what another needs), and its difficulty heads forecast the texts of the other sources that
rate difficulty (whether the sources agree on what is hard).  Only fitting and validation rows are used.  The
analysis is fixed in protocol.md, "Do the sources share what they learn, and do they agree on difficulty?".

    python -m research.reader_agreement.transfer --stage donors --out OUT --seed 1729
    python -m research.reader_agreement.transfer --stage transfer --out OUT --seed 1729 --targets frick cwi
    python -m research.reader_agreement.transfer --stage agree --out OUT --seed 1729
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from research.reader_agreement.agreement import analyse, build_units, clean, read_jsonl
from research.reader_agreement.joint import SETTINGS, Reader, fit, split_rows
from research.reader_agreement.local import PACKET, SHARDS, final_states
from research.reader_agreement.shared_space import CHECKS, fixed_reader
from research.reader_agreement.small_data import TARGETS
from research.union_training.fit_observations import load_tasks


WHITENED = Path('.cache/cogllm/reader-agreement/shared-space/projections')
# Higher means harder: +1; higher means easier: -1; None: taken from the observed means of the paired endpoint.
DIFFICULTY = {
    'complex_word_difficulty': 1, 'cwi_native_marked': 1, 'cwi_nonnative_marked': 1, 'clear_excerpt_easiness': -1,
    'kerwer_confusion': 1, 'kerwer_comprehensibility': None,
    'plaba_overall_processing_ease': -1, 'plaba_overall_perceived_understanding': -1, 'plaba_processing_ease': -1,
    'plaba_perceived_understanding': -1, 'plaba_quiz_effort': None,
    'studentannotations_comprehension_difficulty': 1,
    'textcomplexityde_complexity': 1, 'textcomplexityde_lexical_difficulty': 1,
    'textcomplexityde_understandability': None,
    'yadav_full_sentence_difficulty': 1, 'yadav_paced_words_difficulty': 1,
}
ORIENTED_BY = {'kerwer_comprehensibility': 'kerwer_confusion', 'plaba_quiz_effort': 'plaba_overall_processing_ease',
               'textcomplexityde_understandability': 'textcomplexityde_complexity'}
SETTINGS_ALONE = {**SETTINGS, **CHECKS}
SETTINGS_HEADS = {**SETTINGS, **CHECKS, 'input_dropout': 0.0}


def load(device):
    matrix, lookup = final_states(PACKET, SHARDS)
    cache = torch.from_numpy(matrix)[:, None, :].to(device)
    return cache, load_tasks(PACKET, lookup, device)


def donors(out, seed, device):
    """Fit every source alone on all of its fitting families and keep the model."""
    cache, tasks = load(device)
    for source in sorted({task.source for task in tasks}):
        path = out / 'donors' / f'{source}-{seed}.pt'
        mine = [task for task in tasks if task.source == source]
        if path.exists():
            continue
        if not any(len(split_rows(task, SETTINGS_ALONE)[1]) for task in mine):
            print(f'{source:20s} has no validation families: left out', flush=True)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        model, record = fit(mine, cache, PACKET, weighting='reliability', seed=seed, settings=SETTINGS_ALONE,
                            select={source}, log=lambda *a, **k: None)
        record.pop('history')
        torch.save({'state': model.state_dict(), 'tasks': [task.name for task in mine]}, path)
        path.with_suffix('.json').write_text(json.dumps(clean(record), indent=1) + '\n', encoding='utf-8')
        print(f"{source:20s} seed {seed} stopped {record['steps']:5d} kept {record['selected_step']['selected']:5d} "
              f"validation {record['validation']:.4f} {record['seconds']:4.0f} s", flush=True)


def transfer(out, seed, targets, device):
    """Train each target's heads on the frozen projection of every source, its own and the whitened one."""
    cache, tasks = load(device)
    available = sorted(path.stem.rsplit('-', 1)[0] for path in (out / 'donors').glob(f'*-{seed}.pt'))
    for target in targets:
        mine = [task for task in tasks if task.source == target]
        for donor in ['whitened'] + available:
            path = out / 'transfer' / f'seed-{seed}' / target / f'{donor}.json'
            if path.exists():
                continue
            if donor == 'whitened':
                stored = torch.load(WHITENED / f'whitened-{target}.pt', map_location='cpu')
                weight, bias = stored['weight'], stored['bias']
            else:
                state = torch.load(out / 'donors' / f'{donor}-{seed}.pt', map_location='cpu')['state']
                weight, bias = state['projections.p_shared.maps.0.weight'], state['projections.p_shared.bias']
            path.parent.mkdir(parents=True, exist_ok=True)
            _, record = fit(mine, cache, PACKET, weighting='reliability', seed=seed, settings=SETTINGS_HEADS,
                            select={target}, build=fixed_reader(weight, bias), log=lambda *a, **k: None)
            summary = {'target': target, 'donor': donor, 'seed': seed, 'validation': record['validation'],
                       'steps': record['steps'], 'selected_step': record['selected_step']['selected'],
                       'seconds': record['seconds']}
            path.write_text(json.dumps(clean(summary), indent=1) + '\n', encoding='utf-8')
            print(f"seed {seed} {target:16s} <- {donor:20s} validation {record['validation']:.4f} "
                  f"kept {summary['selected_step']:5d} {record['seconds']:4.0f} s", flush=True)


def observed_direction(name, rows_by_endpoint):
    """Sign of an endpoint whose direction is not documented, from its paired endpoint on the same rows."""
    reference = ORIENTED_BY[name]
    means = {}
    for endpoint in (name, reference):
        task_meta, rows = rows_by_endpoint[endpoint]
        units = next(iter(build_units(task_meta, rows).values()))
        means[endpoint] = {json.dumps(row['coordinates']): float(m[0]) for row, m in zip(rows, units.mean)}
    shared = sorted(set(means[name]) & set(means[reference]))
    if len(shared) < 3:
        return None, None, len(shared)     # the direction cannot be settled: the endpoint is left out
    correlation = float(np.corrcoef([means[name][k] for k in shared], [means[reference][k] for k in shared])[0, 1])
    return int(np.sign(correlation)) * DIFFICULTY[reference], correlation, len(shared)


def location(task, raw):
    """The output of a head that moves its forecast up the response scale."""
    if task.likelihood == 'categorical':
        return raw[:, 1] - raw[:, 0]
    return raw[:, 1] if task.likelihood == 'hurdle_ordinal' else raw[:, 0]


def agree(out, seed, device):
    """Forecast each source's difficulty endpoints on the fitting rows of the others and correlate."""
    cache, tasks = load(device)
    index = {task['name']: task for task in json.loads((PACKET / 'index.json').read_text(encoding='utf-8'))['tasks']}
    by_name = {task.name: task for task in tasks}
    names = [name for name in DIFFICULTY if name in by_name]
    rows_by_endpoint = {}
    for name in names:
        rows = read_jsonl(PACKET / index[name]['file'])
        rows_by_endpoint[name] = (index[name], [row for row in rows if row['role'] == 0])
    sign, orientation = dict(DIFFICULTY), {}
    for name in ORIENTED_BY:
        sign[name], correlation, count = observed_direction(name, rows_by_endpoint)
        orientation[name] = {'reference': ORIENTED_BY[name], 'correlation': correlation, 'rows': count,
                             'sign': sign[name]}
    names = [name for name in names if sign[name] is not None]
    models = {}
    for source in sorted({by_name[name].source for name in names}):
        path = out / 'donors' / f'{source}-{seed}.pt'
        if not path.exists():
            continue
        stored = torch.load(path, map_location='cpu')
        mine = [by_name[name] for name in stored['tasks']]
        model = Reader(mine, cache.shape[1], cache.shape[2], SETTINGS_ALONE).to(device)
        model.load_state_dict(stored['state'])
        models[source] = model.eval()
    results = []
    with torch.no_grad():
        for forecaster in names:
            task_a = by_name[forecaster]
            if task_a.source not in models:
                continue
            model = models[task_a.source]
            projection, head = model.projections['p_shared'], model.heads[forecaster]
            slots = task_a.coordinates.shape[1]
            for recipient in names:
                task_b = by_name[recipient]
                if recipient == forecaster:
                    continue
                fitting = np.flatnonzero(task_b.role == 0)
                positions = task_b.coordinates[torch.as_tensor(fitting, device=task_b.coordinates.device)]
                if slots == 1:
                    keep = (positions[:, 0] >= 0).cpu().numpy()
                    vectors = projection(cache[positions[:, 0].clamp_min(0)])
                elif positions.shape[1] == slots:
                    keep = (positions >= 0).all(1).cpu().numpy()
                    vectors = torch.cat([projection(cache[positions[:, k].clamp_min(0)]) for k in range(slots)], -1)
                else:
                    continue
                forecast = location(task_a, head.linear(vectors.flatten(1))).float().cpu().numpy()
                task_meta, rows = rows_by_endpoint[recipient]
                chosen = [row for row, k in zip(rows, keep) if k]
                units = next(iter(build_units(task_meta, chosen).values()))
                units.pred = (sign[forecaster] * sign[recipient] * forecast[keep])[:, None]
                record = analyse(units)
                interval = record.get('attained_interval') or record.get('correlation_interval')
                results.append({'forecaster': forecaster, 'recipient': recipient, 'seed': seed,
                                'same_source': task_a.source == task_b.source, **record, 'sign_interval': interval})
                print(f"seed {seed} {forecaster:44s} -> {recipient:44s} r {record['correlation']:+.2f} "
                      f"interval [{interval[0]:+.2f}, {interval[1]:+.2f}]" if interval else
                      f"seed {seed} {forecaster} -> {recipient}: no interval", flush=True)
    target = out / 'agreement' / f'seed-{seed}.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(clean({'orientation': orientation, 'signs': sign, 'pairs': results}), indent=1) + '\n',
                      encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--stage', choices=('donors', 'transfer', 'agree'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=1729)
    parser.add_argument('--targets', nargs='+', default=list(TARGETS), choices=list(TARGETS))
    parser.add_argument('--device', default='mps' if torch.backends.mps.is_available() else 'cpu')
    options = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device(options.device)
    {'donors': lambda: donors(options.out, options.seed, device),
     'transfer': lambda: transfer(options.out, options.seed, options.targets, device),
     'agree': lambda: agree(options.out, options.seed, device)}[options.stage]()
