"""Check the released reader against the fitted reader and its L4 forecasts.

1. On random states, the released projection and heads equal the training code's reader.
2. On development documents, a CPU forward through the released path reproduces the L4 forecasts.
3. Sentence forecasts do not change when only later text changes.
4. One passage through `analyze` takes one forward and gives values in their ranges.
"""

from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from release.reader import ReaderModel
from research.backbone_transfer.extract import stream_rows


ROOT = Path(__file__).resolve().parents[1]
PACKET = ROOT / '.cache/cogllm/adaptive-joint/inputs/observations'
STIMULI = ROOT / '.cache/cogllm/union-training/observations-2/stimuli.jsonl'
ARM = ROOT / 'research/results/reader-agreement/l4-frozen/layers-reliability-2718'
EXAMPLE = ("The committee postponed its decision. Several members wanted more evidence before approving the "
           "plan, and the chair agreed. A new report will be ready next month. Nobody objected.")


def same_as_training(reader):
    """The released projection and heads against research.reader_agreement.joint.Reader on random states."""
    from research.reader_agreement.joint import SETTINGS, Reader as Trained
    from research.union_training.fit_observations import first_event_log_probs, load_tasks

    tasks = load_tasks(PACKET, defaultdict(int), torch.device('cpu'))
    trained = Trained(tasks, 4, 2048, {**SETTINGS, 'scalars': 0})
    trained.load_state_dict(torch.load(ARM / 'reader.pt', map_location='cpu', weights_only=True))
    trained.eval()
    states = torch.randn((32, 4, 2048), generator=torch.Generator().manual_seed(0)).to(torch.bfloat16)
    with torch.no_grad():
        shared = trained.projections['p_shared'](states)
        worst = float((shared - reader.project(states.float())).abs().max())
        for name, endpoint in reader.endpoints.items():
            stops = 2 if endpoint.stops == 'word_and_passage_end' else (4 if endpoint.stops == 'sentence_path' else 1)
            vectors = shared[:8 * stops].reshape(8, stops, 64)
            expected = trained.heads[name](vectors, torch.ones(8, stops, dtype=torch.bool))
            if endpoint.likelihood == 'first_event':
                mass, survival = first_event_log_probs(reader.head(name, vectors)[..., 0])
                got = torch.cat((mass, survival[:, -1:]), dim=1)
            else:
                raw = reader.head(name, vectors.flatten(1))
                got = (torch.log_softmax(raw, dim=1) if endpoint.likelihood == 'categorical'
                       else torch.stack((raw[:, 0], torch.nn.functional.softplus(raw[:, 1]) + 0.02), dim=1))
            worst = max(worst, float((expected - got).abs().max()))
    return worst


def reproduce(model, per_endpoint):
    """Forecasts from one CPU forward per document at the packet's stops, against the stored L4 forecasts."""
    archive = np.load(ARM / 'predictions.npz', allow_pickle=False)
    chosen = {}
    for name in model.reader.endpoints:
        rows = [(i, row) for i, row in enumerate(stream_rows(PACKET / f'{name}.jsonl')) if row['role'] == 1]
        documents = sorted({row['coordinates'][0][0] for _, row in rows})
        keep = set(documents[::max(1, len(documents) // per_endpoint)][:per_endpoint])
        chosen[name] = [(i, row) for i, row in rows if row['coordinates'][0][0] in keep]
    wanted = {row['coordinates'][0][0] for rows in chosen.values() for _, row in rows}
    texts = {row['id']: row['text'] for row in stream_rows(STIMULI) if row['id'] in wanted}
    stops = defaultdict(set)
    for rows in chosen.values():
        for _, row in rows:
            for doc, stop in row['coordinates']:
                stops[doc].add(stop)
    vectors = {}
    for doc in sorted(stops):
        encoded = model.tokenizer.encode(texts[doc], add_special_tokens=False)
        ends = {right: i for i, (left, right) in enumerate(encoded.offsets) if left < right}
        order = sorted(stops[doc])
        projected = model.reader.project(model.states(encoded.ids, [ends[stop] for stop in order]))
        vectors.update({(doc, stop): projected[k] for k, stop in enumerate(order)})
    report = {}
    for name, rows in chosen.items():
        endpoint = model.reader.endpoints[name]
        position = {int(row): k for k, row in enumerate(archive[f'{name}.development.rows'])}
        differences = []
        for index, row in rows:
            stack = torch.stack([vectors[tuple(item)] for item in row['coordinates']])
            k = position[index]
            if endpoint.likelihood == 'first_event':
                hazard = torch.sigmoid(model.reader.head(name, stack)[:, 0])
                survival = torch.cumprod(torch.cat((hazard.new_ones(1), 1 - hazard)), dim=0)
                got = torch.cat((survival[:-1] * hazard, survival[-1:])).numpy()
                stored = archive[f'{name}.development.probabilities'][k]   # padded to the longest path; never last
                expected = np.concatenate((stored[:len(hazard)], stored[-1:]))
            elif endpoint.likelihood == 'categorical':
                got = float(torch.softmax(model.reader.head(name, stack.flatten()[None]), dim=1)[0, 1])
                expected = float(archive[f'{name}.development.probabilities'][k, 1])
            else:
                got = float(model.reader.head(name, stack.flatten()[None])[0, 0]) * endpoint.spread + endpoint.center
                expected = float(archive[f'{name}.development.mean'][k])
            differences.append(float(np.max(np.abs(np.asarray(got) - np.asarray(expected)))))
        report[name] = {'rows': len(differences), 'documents': len({row['coordinates'][0][0] for _, row in rows}),
                        'max_absolute_difference': max(differences),
                        'median_absolute_difference': float(np.median(differences))}
    return report


def prefix(model):
    """Replace the last sentence: the forecasts of the earlier sentences must not change."""
    base = model.analyze(EXAMPLE)
    cut = base['sentences'][-2]['end']
    other = model.analyze(EXAMPLE[:cut] + ' The storm that followed closed the city for a week.')
    worst = 0.0
    for a, b in zip(base['sentences'][1:-1], other['sentences'][1:-1]):
        if (a['start'], a['end']) != (b['start'], b['end']):
            raise ValueError('Sentence offsets changed before the cut')
        for key in ('frick_first_report.hazard', 'frick_log_keypress_seconds.seconds'):
            worst = max(worst, abs(a[key] - b[key]) / max(abs(a[key]), 1e-6))
    return worst


def analyze_once(model):
    before = model.forwards
    result = model.analyze(EXAMPLE)
    checks = {
        'forwards': model.forwards - before, 'words': len(result['words']), 'sentences': len(result['sentences']),
        'shares_in_range': all(0 <= word[name] <= 1 for word in result['words']
                               for name in ('cwi_native_marked', 'cwi_nonnative_marked')),
        'exact_word_stops': sum(word['exact_stop'] for word in result['words']),
        'exact_sentence_stops': sum(item['exact_stop'] for item in result['sentences']),
        'passage': result['passage'],
    }
    if checks['forwards'] != 1 or not checks['shares_in_range'] or checks['sentences'] != 4:
        raise ValueError(f'Unexpected analysis: {checks}')
    return checks


def main(release, backbone, per_endpoint, out):
    model = ReaderModel.load(release, backbone, max_tokens=512)
    torch.set_num_threads(8)
    record = {'same_as_training_max_abs': same_as_training(model.reader)}
    print('released heads against the training reader:', record['same_as_training_max_abs'], flush=True)
    record['reproduction'] = reproduce(model, per_endpoint)
    for name, item in record['reproduction'].items():
        print(name, item, flush=True)
    record['prefix_max_relative_change'] = prefix(model)
    print('largest relative change before the cut:', record['prefix_max_relative_change'], flush=True)
    record['analysis'] = analyze_once(model)
    print(record['analysis'], flush=True)
    record.update({'torch': torch.__version__, 'device': 'cpu', 'documents_per_endpoint': per_endpoint})
    if out:
        Path(out).write_text(json.dumps(record, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    return record


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--release', type=Path, required=True, help='folder with reader.json, reader.safetensors and manifest.json')
    parser.add_argument('--backbone', type=Path, required=True, help='the Qwen3.5-2B snapshot folder named by its revision')
    parser.add_argument('--documents', type=int, default=8, help='development documents per shown endpoint')
    parser.add_argument('--out', type=Path)
    options = parser.parse_args()
    main(options.release, options.backbone, options.documents, options.out)
