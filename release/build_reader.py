"""Build the released reader files from the fitted four-depth reader and the observation packet.

The reader is the four-depth arm with seed 2718, chosen over seed 1729 by its validation loss.  Its
weights are copied unchanged.  `reader.json` records, for every endpoint, the scale on which its head
was fitted, its reader agreement and its development score, and marks the endpoints the app shows.
"""

from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from release.reader import CONFIG, SCHEMA, WEIGHTS, digest
from research.backbone_transfer.extract import read_json
from research.union_training.fit_observations import load_tasks


ROOT = Path(__file__).resolve().parents[1]
ARM = ROOT / 'research/results/reader-agreement/l4-frozen/layers-reliability-2718'
READER_SHA256 = '71b4c27132f5db7468c42cc76b65874b73d7ce344b314f66d25382ac3d2ed6c8'
PACKET = ROOT / '.cache/cogllm/adaptive-joint/inputs/observations'
AGREEMENT = ROOT / 'research/results/reader-agreement/agreement.json'
SCORES = ROOT / 'research/results/reader-agreement/scores-colab.json'
SCORED_AS = 'l4-layers-2718'
FROZEN_JOB = 'cogllm-reader-agreement-frozen-20261127T003001Z-85bd24'
OUT = ROOT / 'research/results/reader-release'

# Shown endpoints: readers agree or the mean is clean, English material, counted with an attained share of
# at least one half, and a unit that any passage has (a word, a sentence or the whole passage).  The two
# eye-tracking readback endpoints also met these, but their forecasts did not follow the studies' own text
# changes (research/results/reader-agreement/version-contrasts.json), so the app leaves them out.
SHOWN = {
    'cwi_native_marked': 'word_and_passage_end',
    'cwi_nonnative_marked': 'word_and_passage_end',
    'frick_first_report': 'sentence_path',
    'frick_log_keypress_seconds': 'sentence',
    'clear_excerpt_easiness': 'passage_end',
}


def build(out=OUT):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    reader_path = ARM / 'reader.pt'
    if digest(reader_path) != READER_SHA256:
        raise ValueError('The fitted reader differs from the one scored in results.md')
    state = torch.load(reader_path, map_location='cpu', weights_only=True)
    fitting = read_json(ARM / 'fitting.json')
    index = read_json(PACKET / 'index.json')
    tasks = {task.name: task for task in load_tasks(PACKET, defaultdict(int), torch.device('cpu'))}
    agreement = {record['endpoint']: record for record in read_json(AGREEMENT) if record['primary']}
    scores = {record['endpoint']: record for record in read_json(SCORES)['endpoints']
              if record['model'] == SCORED_AS and record['primary']}
    endpoints = {}
    for registered in index['tasks']:
        name = registered['name']
        task, measured, scored = tasks[name], agreement[name], scores.get(name)
        item = {
            'source': registered['source'], 'likelihood': registered['likelihood'],
            'training_stops': registered['coordinates'], 'labels': registered['labels'],
            'center': task.center, 'spread': task.spread, 'tier': measured['tier'],
            'agreement': measured['agreement'], 'reliability': measured['reliability'],
            'readers_per_unit': measured['readers_per_unit'],
        }
        if scored is not None:
            attainable = scored['reliability'] ** 0.5 if scored.get('reliability') is not None and scored['reliability'] > 0 else None
            item['development'] = {key: scored.get(key) for key in ('units', 'families', 'correlation', 'attained', 'counted')}
            item['development']['attainable'] = attainable
        if name in SHOWN:
            item['stops'] = SHOWN[name]
        endpoints[name] = item
    rows = [json.loads(line) for line in (PACKET / 'clear_excerpt_easiness.jsonl').read_text(encoding='utf-8').splitlines()]
    fitting_values = np.asarray([row['outcome'][0] for row in rows if row['role'] == 0])
    endpoints['clear_excerpt_easiness']['fitting_quantiles'] = np.quantile(fitting_values, np.linspace(0, 1, 101)).tolist()
    backbone = read_json(ROOT / 'research/backbone_transfer/models.json')['models']['qwen']
    config = {
        'schema': SCHEMA,
        'depths': [6, 12, 18, 24], 'width': 64,
        'backbone': {'repo_id': backbone['repo'], 'revision': backbone['revision'], 'files': backbone['sha256'],
                     'precision': 'float32; states rounded to bfloat16 before the projection, as in training'},
        'training': {'arm': 'layers-reliability', 'seed': fitting['seed'], 'job': FROZEN_JOB,
                     'validation_loss': fitting['validation'], 'selected_step': fitting['selected_step'],
                     'parameters': fitting['parameters'], 'endpoint_weighting': fitting['weighting'],
                     'sources': sorted({item['source'] for item in endpoints.values()}),
                     'source_reader_sha256': digest(reader_path)},
        'shown': {'word': ['cwi_native_marked', 'cwi_nonnative_marked'],
                  'path': 'frick_first_report', 'time': 'frick_log_keypress_seconds',
                  'passage': 'clear_excerpt_easiness'},
        'endpoints': endpoints,
    }
    if set(state) != {key for key in state if key.startswith(('projections.p_shared.', 'heads.'))}:
        raise ValueError('Unexpected reader parameters')
    if any(f'heads.{name}.linear.weight' not in state for name in endpoints) or len(endpoints) != 62:
        raise ValueError('The reader must hold one head for each of the 62 endpoints')
    save_file({key: value.contiguous() for key, value in state.items()}, str(out / WEIGHTS),
              metadata={'schema': SCHEMA, 'source_reader_sha256': config['training']['source_reader_sha256']})
    (out / CONFIG).write_text(json.dumps(config, indent=2, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')
    return out


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    print(build(parser.parse_args().out))
