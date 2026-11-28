"""Compare the public app's answers with the same passages analysed locally from the staged release."""

import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen


REFERENCE = Path(__file__).resolve().parents[1] / 'research/results/reader-release/local-analysis.json'
PUBLIC = 'https://jacoblincool-cogllm.hf.space'
LABELS = ['Native English readers would mark the word as hard',
          'A reader first reports that the sentence does not fit']
TOLERANCE = 2e-3     # largest difference allowed in a share, a chance, a time in seconds or the ease value


def analyze(server, text):
    url = server.rstrip('/') + '/gradio_api/call/analyze'
    request = Request(url, data=json.dumps({'data': [text, *LABELS]}).encode(), headers={'Content-Type': 'application/json'})
    with urlopen(request, timeout=240) as response:
        event = json.load(response)['event_id']
    with urlopen(f'{url}/{event}', timeout=900) as response:
        kind = None
        for raw in response:
            line = raw.decode().rstrip('\r\n')
            if line.startswith('event: '):
                kind = line[7:]
            if line.startswith('data: ') and kind in {'complete', 'error'}:
                payload = json.loads(line[6:])
                if kind == 'error':
                    raise RuntimeError(f'The public Gradio queue returned an error: {payload}')
                return payload
    raise RuntimeError('Gradio closed the event stream before the analysis completed.')


def largest_difference(expected, got):
    worst = 0.0
    for part in ('words', 'sentences'):
        if [(a['start'], a['end']) for a in expected[part]] != [(b['start'], b['end']) for b in got[part]]:
            raise AssertionError(f'The public {part} have other character offsets.')
        for a, b in zip(expected[part], got[part]):
            for key, value in a.items():
                if isinstance(value, float):
                    worst = max(worst, abs(value - b[key]))
    for key, value in expected['passage'].items():
        if isinstance(value, float) and not key.endswith('percentile'):
            worst = max(worst, abs(value - got['passage'][key]))
    return worst


def verify(server):
    reference = json.loads(REFERENCE.read_text(encoding='utf-8'))
    samples = []
    for case in reference['cases']:
        payload = analyze(server, case['text'])
        result = payload[-1]       # the raw output, last of the click outputs
        if result['tokens'] != case['result']['tokens']:
            raise AssertionError('The public app tokenized the passage differently.')
        error = largest_difference(case['result'], result)
        if error > TOLERANCE:
            raise AssertionError(f'The public values differ from the local analysis by {error}.')
        samples.append({'words': len(result['words']), 'sentences': len(result['sentences']),
                        'max_absolute_difference': error})
    return {'server': server, 'route': '/analyze', 'tolerance': TOLERANCE, 'passages': samples}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default=PUBLIC)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    record = verify(args.url)
    print(json.dumps(record, indent=2))
    if args.out:
        args.out.write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
