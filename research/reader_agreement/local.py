"""Pilot the joint arms on this machine from the archived final-layer states of the frozen backbone."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from research.reader_agreement.agreement import clean, read_jsonl
from research.reader_agreement.joint import SETTINGS, fit, write_forecasts
from research.union_training.fit_observations import load_tasks


PACKET = Path('.cache/cogllm/adaptive-joint/inputs/observations')
SHARDS = Path('.cache/cogllm/union-training/checkpointed/cogllm-resume-20261121T185154Z-8ade72/shards')
ARMS = {  # name: (endpoint weighting, one projection per source)
    'wide-equal': ('equal', False),
    'wide-reliability': ('reliability', False),
    'separate-reliability': ('reliability', True),
}


def final_states(packet, shards):
    """Full-width final-layer states in the row order of the packet's reading stops."""
    lookup = {(row['id'], stop): i for i, (row, stop) in enumerate(
        (row, stop) for row in read_jsonl(packet / 'coordinates.jsonl') for stop in row['stops'])}
    matrix = np.empty((len(lookup), 2048), dtype=np.float32)
    seen = np.zeros(len(lookup), dtype=bool)
    for folder in sorted(shards.iterdir()):
        states = np.load(folder / 'states.npy', mmap_mode='r', allow_pickle=False)
        keys = [(row['id'], stop) for row in read_jsonl(folder / 'coordinates.jsonl') for stop in row['stops']]
        if len(keys) != len(states) or states.shape[1] != 2048:
            raise ValueError(f'Shard states and coordinates differ: {folder.name}')
        target = np.asarray([lookup[key] for key in keys])
        matrix[target] = states
        seen[target] = True
    if not seen.all() or not np.isfinite(matrix).all():
        raise ValueError('The archived shards do not cover every registered reading stop')
    return matrix, lookup


def layer_states(folder, packet=PACKET):
    """Four-depth states of the 29 November L4 job, stored as bfloat16 bits, in the packet's stop order."""
    import json as _json
    index = _json.loads((folder / 'index.json').read_text(encoding='utf-8'))
    parts = sorted(folder.glob('part-*.npy'))
    bits = np.concatenate([np.load(part, allow_pickle=False) for part in parts])
    lookup = {(row['id'], stop): i for i, (row, stop) in enumerate(
        (row, stop) for row in read_jsonl(packet / 'coordinates.jsonl') for stop in row['stops'])}
    if bits.shape[0] != index['positions'] or bits.shape[0] != len(lookup) or bits.shape[1] != 4:
        raise ValueError('The four-depth states do not match the packet')
    states = torch.from_numpy(bits).view(torch.bfloat16)
    return states, lookup


def load_states(layers=None, device='cpu'):
    """The cache for `fit`: [stops, depths, 2048] from the archived final layer, or the four depths."""
    if layers is None:
        matrix, lookup = final_states(PACKET, SHARDS)
        return torch.from_numpy(matrix)[:, None, :].to(device), lookup
    states, lookup = layer_states(Path(layers))
    return states.to(device).float() if str(device) != 'cpu' else states.float(), lookup


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--arms', nargs='+', default=list(ARMS), choices=list(ARMS))
    parser.add_argument('--seeds', nargs='+', type=int, default=[1729])
    parser.add_argument('--steps', type=int, default=SETTINGS['steps'])
    parser.add_argument('--device', default='mps' if torch.backends.mps.is_available() else 'cpu')
    parser.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE', help='override a training setting')
    options = parser.parse_args()
    torch.set_num_threads(8)
    device = torch.device(options.device)
    matrix, lookup = final_states(PACKET, SHARDS)
    cache = torch.from_numpy(matrix)[:, None, :].to(device)
    tasks = load_tasks(PACKET, lookup, device)
    settings = {**SETTINGS, 'steps': options.steps, **{key: json.loads(value) for key, value in (item.split('=', 1) for item in options.set)}}
    options.out.mkdir(parents=True, exist_ok=True)
    for name in options.arms:
        weighting, separate = ARMS[name]
        for seed in options.seeds:
            print(f'{name} seed {seed} on {device}', flush=True)
            model, record = fit(tasks, cache, PACKET, weighting=weighting, separate_sources=separate, seed=seed,
                                settings=settings)
            target = options.out / f'{name}-{seed}'
            target.mkdir(exist_ok=True)
            write_forecasts(model, cache, tasks, target / 'predictions.npz')
            (target / 'fitting.json').write_text(json.dumps(clean(record), indent=1) + '\n', encoding='utf-8')
            print(f"  stopped at step {record['steps']}, selected {record['selected_step']}, "
                  f"{record['seconds']:.0f} s, {record['parameters']} parameters", flush=True)
