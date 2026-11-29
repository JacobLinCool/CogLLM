"""Execute one sealed frozen-backbone extraction on the owned L4 kernel."""

import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
from shutil import copyfileobj
import subprocess
import sys
import tarfile
from time import monotonic
import traceback


CHUNK_BYTES = 64 * 1024 * 1024
EXTRACTIONS = {
    'stops': ('research.backbone_transfer.extract', ('--targets', 'targets.jsonl')),
    'union-observations': ('research.union_training.run_observations_l4', ()),
    'observation-formal-stops': ('research.union_training.formal_extract', ()),
    'reader-agreement-joint': ('research.reader_agreement.train_l4', ('--settings', 'settings.json')),
}


def digest(path):
    with path.open('rb') as source:
        return file_digest(source, 'sha256').hexdigest()


def write_json(path, value):
    pending = path.with_suffix('.pending')
    pending.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')
    pending.replace(path)


def unpack(path, destination, expected):
    with tarfile.open(path, 'r:gz') as archive:
        files = archive.getmembers()
        if (len(files) != len(expected) or {item.name for item in files} != expected.keys()
                or any(not item.isfile() for item in files)):
            raise ValueError('The model bundle contains unexpected paths or non-files')
        for item in files:
            folder = destination / item.name
            folder.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(item) as source, folder.open('xb') as target:
                copyfileobj(source, target)
            if digest(folder) != expected[item.name]:
                raise ValueError(f'Model bundle checksum mismatch: {item.name}')


def archive_results(root, kind):
    artifact = root / 'results.tar.gz'
    files = [path for path in (root / 'extraction').rglob('*') if path.is_file()]
    names = {item.relative_to(root).as_posix() for item in files}
    required = {'seal.json', 'causality.json'}
    if kind == 'union-observations':
        required.update(('heads.npz', 'predictions.npz', 'fitting.json', 'extraction.json'))
    elif kind == 'reader-agreement-joint':
        settings = json.loads((root / 'settings.json').read_text(encoding='utf-8'))
        if 'sharing' in settings.get('phases', []) or 'window' in settings.get('phases', []):
            pass                # partial results are still worth returning
        elif 'states' in settings.get('phases', []):
            required.update(('states/index.json', 'states/part-000.npy'))
        elif 'frozen' in settings.get('phases', ['frozen', 'adapt']):
            for arm, spec in settings['arms'].items():
                if not spec.get('optional'):
                    required.update(f'{arm}-{seed}/{name}' for seed in spec['seeds']
                                    for name in ('predictions.npz', 'fitting.json', 'reader.pt'))
        else:
            required.update(f'adapted/{name}' for name in ('predictions.npz', 'fitting.json', 'adapted.pt'))
    elif kind != 'observation-formal-stops':
        required.update(('states.npy', 'coordinates.jsonl'))
    if not {f'extraction/{name}' for name in required} <= names:
        raise ValueError('Incomplete extraction output cannot be collected')
    with tarfile.open(artifact, 'x:gz', compresslevel=2) as output:
        for path in sorted(files):
            output.add(path, arcname=path.relative_to(root), recursive=False)
    pieces = []
    with artifact.open('rb') as stream:
        for i, data in enumerate(iter(lambda: stream.read(CHUNK_BYTES), b'')):
            name = f'part-{i:03}.bin'
            path = root / name
            with path.open('xb') as output:
                output.write(data)
            pieces.append({'name': name, 'bytes': len(data), 'sha256': digest(path)})
    return {'parts': pieces, 'archive_sha256': digest(artifact), 'archive_bytes': artifact.stat().st_size,
            'members_sha256': {path.relative_to(root).as_posix(): digest(path) for path in sorted(files)}}


def run(root, seconds, payload_sha256, worker_sha256):
    if digest(Path(__file__)) != worker_sha256 or digest(root.with_suffix('.tar.gz')) != payload_sha256:
        raise ValueError('Received a different worker or model bundle')
    plan = json.loads(root.with_suffix('.plan.json').read_text(encoding='utf-8'))
    if plan['run_id'] != root.name or plan['payload_sha256'] != payload_sha256 or plan['worker_sha256'] != worker_sha256:
        raise ValueError('Plan does not identify this owned job and its exact input')
    deadline = monotonic() + seconds
    root.mkdir(mode=0o700)
    status = {'run_id': root.name, 'candidate': plan['candidate'], 'payload_sha256': payload_sha256,
              'protocol_sha256': plan['protocol_sha256'], 'finished': False}

    def update(phase):
        status['phase'] = phase
        write_json(root / 'status.json', status)

    def invoke(*cmd):
        remaining = deadline - monotonic()
        if remaining < 10:
            raise TimeoutError('Owned Colab worker exhausted its deadline')
        with (root / 'worker.log').open('ab') as log:
            subprocess.run([sys.executable, '-u', *map(str, cmd)], cwd=root, env=env, check=True,
                           stdout=log, stderr=subprocess.STDOUT, timeout=remaining)

    env = {**os.environ, 'HF_HUB_DISABLE_TELEMETRY': '1', 'HF_HUB_DISABLE_XET': '1',
           'HF_HUB_DOWNLOAD_TIMEOUT': '120', 'TOKENIZERS_PARALLELISM': 'false', 'OMP_NUM_THREADS': '2'}
    try:
        unpack(root.with_suffix('.tar.gz'), root, plan['payload_members_sha256'])
        registry = json.loads((root / 'research/backbone_transfer/models.json').read_text(encoding='utf-8'))
        kind = plan['extraction_kind']
        version = registry['models'][plan['candidate']].get('transformers', registry['transformers'])
        update('dependencies')
        dependencies = [f'transformers=={version}', 'accelerate==1.13.0']
        invoke('-m', 'pip', 'install', '--quiet', *dependencies)

        def extract(candidate, target):
            update('model-download')
            invoke('-c', '''import json
from pathlib import Path
import sys
from huggingface_hub import snapshot_download
registry = json.loads(Path('research/backbone_transfer/models.json').read_text(encoding='utf-8'))
spec = registry['models'][sys.argv[1]]
location = snapshot_download(repo_id=spec['repo'], revision=spec['revision'], allow_patterns=spec['files'],
                             max_workers=6, token=False)
Path('snapshot-path.txt').write_text(location, encoding='utf-8')
''', candidate)
            snapshot = (root / 'snapshot-path.txt').read_text(encoding='utf-8')
            update('extraction')
            module, extra = EXTRACTIONS[kind]
            invoke('-m', module, '--candidate', candidate, '--model', snapshot,
                   '--stimuli', 'stimuli.jsonl', '--output', target, '--protocol-sha256', plan['protocol_sha256'], *extra)

        extract(plan['candidate'], 'extraction')
        update('archive')
        status['result'] = archive_results(root, kind)
        status['finished'] = True
        update('finished')
    except BaseException as error:
        with (root / 'worker.log').open('a', encoding='utf-8') as log:
            traceback.print_exc(file=log)
        status['error'] = type(error).__name__
        status['finished'] = True
        update('failed')
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--seconds', required=True, type=int)
    parser.add_argument('--payload-sha256', required=True)
    parser.add_argument('--worker-sha256', required=True)
    run(**vars(parser.parse_args()))
