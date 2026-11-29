"""Seal the joint training job and run it on one owned Colab L4."""

import argparse
from pathlib import Path

from research.backbone_transfer.colab import run
from research.backbone_transfer.extract import digest, read_json, stream_rows
from research.token_readout.colab import pack_job


PROTOCOL = Path(__file__).with_name('protocol.md')
PACKET = Path('.cache/cogllm/adaptive-joint/inputs/observations')
STIMULI = Path('.cache/cogllm/union-training/observations-2/stimuli.jsonl')
KIND = 'reader-agreement-joint'
BUDGET_SECONDS = {'frozen': 100 * 60, 'adapt': 150 * 60, 'states': 150 * 60, 'sharing': 330 * 60, 'window': 300 * 60}   # one job per phase, so a lost runtime costs less
KEEPALIVE_SECONDS = 120     # a short cell this often; without it Colab reclaims the idle kernel's runtime
CODE = (
    'research/backbone_transfer/extract.py', 'research/stage3/probe.py', 'research/stage3/run.py',
    'research/stage5/complex_tokenization.py', 'research/union_training/fit_observations.py',
    'research/union_training/observation_registry.py', 'research/union_training/observation_losses.py',
    'research/reader_agreement/agreement.py', 'research/reader_agreement/joint.py',
    'research/reader_agreement/train_l4.py', 'research/reader_agreement/shared_space.py',
    'research/reader_agreement/small_data.py', 'research/reader_agreement/local.py',
    'research/reader_agreement/window.py',
)
SETTINGS = {
    'depths': [6, 12, 18, 24], 'read_tokens': 6000, 'read_documents': 128, 'fit': {},
    'closing_seconds': 2400,
    'arms': {
        # The wide arm repeats the laptop arm on the same FP32 final-layer states, as a consistency check.
        'wide-reliability': {'depths': 'final', 'weighting': 'reliability', 'separate_sources': False, 'seeds': [1729],
                             'optional': True},
        'layers-reliability': {'depths': 'all', 'weighting': 'reliability', 'separate_sources': False, 'seeds': [1729, 2718]},
        'wide-tokens-reliability': {'depths': 'final+tokens', 'weighting': 'reliability', 'separate_sources': False,
                                    'seeds': [1729, 2718], 'optional': True},
        'layers-tokens-reliability': {'depths': 'all+tokens', 'weighting': 'reliability', 'separate_sources': False,
                                      'seeds': [1729, 2718], 'optional': True},
    },
    'adapt': {'start_arm': 'layers-reliability', 'start_seed': 1729, 'rank': 8, 'alpha': 16, 'lr': 1e-4,
              'reader_lr': 1e-4, 'weight_decay': 0.01, 'epochs': 3, 'tokens': 2048, 'documents': 64, 'accumulate': 4,
              'warmup': 20, 'clip': 1.0, 'seconds': 4800, 'seed': 1729},
}


def prepare(output, phase, reader=None):
    index = read_json(PACKET / 'index.json')
    names = ['index.json', 'coordinates.jsonl', *(task['file'] for task in index['tasks'])]
    if len(index['tasks']) != 62:
        raise ValueError('Expected the packet of 62 registered endpoints')
    wanted = {row['id'] for row in stream_rows(PACKET / 'coordinates.jsonl')}
    if not wanted <= {row['id'] for row in stream_rows(STIMULI)}:
        raise ValueError('The stimulus file does not cover every document of the packet')
    members = {f'observations/{name}': PACKET / name for name in names}
    members['stimuli.jsonl'] = STIMULI
    settings = {**SETTINGS, 'phases': [phase], 'budget_seconds': BUDGET_SECONDS[phase] - 600}
    if phase == 'sharing':      # seed 2718 of the four-depth sharing fits; seed 1729 runs on the laptop
        settings['sharing'] = {'seed': 2718, 'fits': [['together-half', '100'], ['together', '100'], ['alone', '100'],
                                                      ['alone', '12'], ['together', '12'], ['together-half', '12']]}
        settings['closing_seconds'] = 1500
    if phase == 'window':       # protocol.md, "Reading a short window of recent words"
        settings['window'] = {'arms': [['layers', 0], ['window-4', 4], ['window-8', 8]], 'seeds': [1729, 2718]}
        settings['closing_seconds'] = 1500
    if phase == 'adapt':        # the fitted reader of the starting arm, from the finished frozen job
        if reader is None or not reader.is_file():
            raise ValueError('The adapt phase needs the reader fitted by the frozen phase')
        members['start/reader.pt'] = reader
        settings['adapt'] = {**SETTINGS['adapt'], 'reader': 'start/reader.pt'}
    pack_job(output, PROTOCOL, f'reader-agreement-{phase}', KIND, CODE, members, {'settings.json': settings},
             BUDGET_SECONDS[phase],
             {'packet_index_sha256': digest(PACKET / 'index.json'), 'stimuli_sha256': digest(STIMULI),
              'documents': len(wanted)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    sealing = actions.add_parser('prepare')
    sealing.add_argument('--output', required=True, type=Path)
    sealing.add_argument('--phase', choices=tuple(BUDGET_SECONDS), required=True)
    sealing.add_argument('--reader', type=Path)
    actions.add_parser('run').add_argument('job', type=Path)
    options = vars(parser.parse_args())
    if options.pop('action') == 'prepare':
        prepare(**options)
    else:
        run(**options, protocol=PROTOCOL, keepalive_seconds=KEEPALIVE_SECONDS)
