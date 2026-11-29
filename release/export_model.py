"""Stage the public CogLLM reader in an empty directory for Hub publication."""

from argparse import ArgumentParser
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from release.reader import CONFIG, SCHEMA, WEIGHTS, digest


ROOT = Path(__file__).resolve().parents[1]
BUILT = ROOT / 'research/results/reader-release'
MODEL_ID = 'JacobLinCool/CogLLM-Qwen3.5-2B'
SPACE_ID = 'JacobLinCool/CogLLM'


def stage(path, model_id=MODEL_ID, space_id=SPACE_ID):
    target = Path(path).resolve()
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise ValueError('The export destination must be empty')
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as work:
        tree = Path(work) / 'model'
        tree.mkdir()
        for name in (WEIGHTS, CONFIG):
            copyfile(BUILT / name, tree / name)
        config = json.loads((tree / CONFIG).read_text(encoding='utf-8'))
        manifest = {
            'schema': SCHEMA,
            'model_id': model_id,
            'space_id': space_id,
            'base_model': {'repo_id': config['backbone']['repo_id'], 'revision': config['backbone']['revision'],
                           'files': config['backbone']['files']},
            'files': {name: digest(tree / name) for name in (WEIGHTS, CONFIG)},
        }
        (tree / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n', encoding='utf-8')
        card = (ROOT / 'release/MODEL_CARD.md').read_text(encoding='utf-8')
        (tree / 'README.md').write_text(card.replace(MODEL_ID, model_id).replace('spaces/' + SPACE_ID, 'spaces/' + space_id),
                                        encoding='utf-8')
        copyfile(ROOT / 'release/WEIGHTS_LICENSE', tree / 'LICENSE')     # the weights' licence, not the code's
        tree.replace(target)
    return target


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--model-id', default=MODEL_ID)
    parser.add_argument('--space-id', default=SPACE_ID)
    args = parser.parse_args()
    print(stage(args.destination, args.model_id, args.space_id))
