"""Score the released reader once on the four sealed formal holdouts (protocol.md, "Formal holdouts with the released reader").

Three stages, run in order on the laptop so that no holdout text leaves it:

  vectors   one causal FP32 pass per prepared holdout text; the released projection at every prepared stop; a
            prefix check on a sample of stops.  Reads no human response of any holdout.
  forecast  the readouts of the four scoring notes, reading the released 64-value vector where the notes read
            the earlier fit's 12-value state.  Development data only (Paape, OneStop); writes sealed forecasts.
  score     the unchanged scoring functions of the four notes, on the sealed forecasts.

The forecast seals carry the hashes of the unchanged scoring notes and their code, which the scoring functions
check, together with the hashes of this driver, the released reader and the vectors it read.
"""

import argparse
import json
import math
from pathlib import Path
import random

import numpy as np
import torch

from research.backbone_transfer import extract
from research.backbone_transfer.extract import digest, read_json, stream_rows, write_json, write_rows

CACHE = Path('.cache/cogllm')
ASSAYS = {
    'sap': CACHE / 'union-training/sap-spr-assay-v1/stimuli.jsonl',
    'onestop': CACHE / 'union-training/timkey-eye-assay-v1/all-stimuli.jsonl',
    'anglin': CACHE / 'union-training/formal-anglin/stimuli.jsonl',
    'meco': CACHE / 'union-training/formal-meco/stimuli.jsonl',
}
SAP_ASSAY = CACHE / 'union-training/sap-spr-assay-v1'
EYE_ASSAY = CACHE / 'union-training/timkey-eye-assay-v1'
ANGLIN_PREPARED = CACHE / 'union-training/formal-anglin'
MECO_PREPARED = CACHE / 'union-training/formal-meco'
SAP_SOURCE = CACHE / 'union-training/heldout/sap'
MECO_SOURCE = CACHE / 'union-training/heldout/chinese-meco'
ANGLIN_SOURCE = CACHE / 'anglin'
PAAPE_SOURCE = CACHE / 'semantic-tracking/context-6uv37-source'
ONESTOP_EYE = CACHE / 'onestop-rereading/raw/ia_Paragraph_ordinary.csv.zip'
PACKET = CACHE / 'adaptive-joint/inputs/observations'
READER = Path('research/results/reader-release')
PROTOCOL = Path(__file__).with_name('protocol.md')
SECTION = '## Formal holdouts with the released reader'
LONGEST = 4096                 # the Anglin histories, as its note fixes
PREFIX_SAMPLE = 48
PREFIX_TOLERANCE = 1e-3


def backbone_folder(config):
    root = Path.home() / '.cache/huggingface/hub/models--Qwen--Qwen3.5-2B/snapshots' / config['backbone']['revision']
    for name, expected in config['backbone']['files'].items():
        if digest(root / name) != expected:
            raise ValueError(f'Backbone file differs from the released reader: {name}')
    return root


def protocol_section():
    text = PROTOCOL.read_text(encoding='utf-8')
    start = text.index(SECTION)
    return text[start:text.index('\n## ', start + len(SECTION))]


def released():
    from safetensors.torch import load_file

    from release.reader import Reader

    config = read_json(READER / 'reader.json')
    weights = load_file(str(READER / 'reader.safetensors'))
    return config, weights, Reader(weights, config)


def vectors(output):
    import transformers
    from tokenizers import Tokenizer

    if output.exists():
        raise FileExistsError(output)
    config, _, reader = released()
    folder = backbone_folder(config)
    encoder, _ = extract.load_language_model(folder, 'qwen', torch, transformers, serving_device='cpu')
    torch.set_num_threads(2)          # faster than more threads for these short CPU passes
    tokenizer = Tokenizer.from_file(str(folder / 'tokenizer.json'))
    depths = tuple(config['depths'])
    count = len(encoder.layers)

    @torch.inference_mode()
    def states(ids, positions):
        answer = encoder(input_ids=torch.tensor([list(ids)]), use_cache=False, output_hidden_states=True,
                         output_attentions=False)
        shift = len(answer.hidden_states) - count
        layers = [answer.last_hidden_state if depth == count else answer.hidden_states[depth - 1 + shift]
                  for depth in depths]
        index = torch.tensor(list(positions))
        return torch.stack([layer[0, index] for layer in layers], dim=1).float()

    output.mkdir(parents=True)
    usual, extract.MAX_INPUT_TOKENS = extract.MAX_INPUT_TOKENS, LONGEST
    rng = random.Random(1729)
    record = {'protocol_section_sha256': digest_text(protocol_section()), 'driver_sha256': digest(Path(__file__)),
              'reader_sha256': {name: digest(READER / name) for name in ('reader.json', 'reader.safetensors')},
              'backbone_revision': config['backbone']['revision'], 'precision': 'float32 pass; bfloat16 before projection',
              'assays': {}, 'prefix_check': []}
    try:
        for assay, path in ASSAYS.items():
            documents = list(stream_rows(path))
            coordinates, rows, documents_with_tokens = [], [], []
            for document in documents:
                encoded = tokenizer.encode(document['text'], add_special_tokens=False)
                geometry = extract.certify(document['id'], document['text'], document['stops'], encoded, tokenizer)
                if sorted(geometry.certified) != sorted(document['stops']):
                    raise ValueError(f'Stops are not stable token ends: {document["id"]}')
                positions = [geometry.certified[stop] for stop in document['stops']]
                raw = states(encoded.ids, positions)
                rows.append(reader.project(raw))
                coordinates.append({'id': document['id'], 'stops': document['stops']})
                documents_with_tokens.append((document, encoded.ids, positions, raw))
            for document, ids, positions, raw in rng.sample(documents_with_tokens,
                                                           min(len(documents_with_tokens), PREFIX_SAMPLE // 4)):
                which = rng.randrange(len(positions))
                cut = states(ids[:positions[which] + 1], [positions[which]])[0]
                full = raw[which]
                change = float((cut - full).pow(2).mean().sqrt() / full.pow(2).mean().sqrt())
                record['prefix_check'].append({'assay': assay, 'id': document['id'],
                                               'stop': document['stops'][which], 'relative_rms': change})
            table = torch.cat(rows).numpy()
            if not np.isfinite(table).all():
                raise ValueError(f'Nonfinite vectors in {assay}')
            np.save(output / f'{assay}.npy', table)
            write_rows(output / f'{assay}-coordinates.jsonl', coordinates)
            record['assays'][assay] = {'stimuli_sha256': digest(path), 'documents': len(documents),
                                       'stops': int(table.shape[0])}
            print(assay, len(documents), table.shape, flush=True)
    finally:
        extract.MAX_INPUT_TOKENS = usual
    worst = max(row['relative_rms'] for row in record['prefix_check'])
    record['prefix_check_max'] = worst
    if worst >= PREFIX_TOLERANCE:
        raise ValueError(f'A stop state depends on later text: {worst}')
    record['files_sha256'] = {file.name: digest(file) for file in sorted(output.iterdir())}
    write_json(output / 'seal.json', record)


def digest_text(text):
    from hashlib import sha256
    return sha256(text.encode('utf-8')).hexdigest()


def load_vectors(folder):
    seal = read_json(folder / 'seal.json')
    for name, expected in seal['files_sha256'].items():
        if digest(folder / name) != expected:
            raise ValueError(f'Vector file changed after sealing: {name}')
    if seal['reader_sha256'] != {name: digest(READER / name) for name in ('reader.json', 'reader.safetensors')}:
        raise ValueError('Vectors come from another reader')
    table = {}
    for assay, path in ASSAYS.items():
        if seal['assays'][assay]['stimuli_sha256'] != digest(path):
            raise ValueError(f'Prepared stimuli changed: {assay}')
        values = np.load(folder / f'{assay}.npy').astype(np.float64)
        keys = [(row['id'], stop) for row in stream_rows(folder / f'{assay}-coordinates.jsonl') for stop in row['stops']]
        table[assay] = dict(zip(keys, values, strict=True))
    return seal, table


def provenance(vector_folder):
    return {'reader_protocol_section_sha256': digest_text(protocol_section()), 'driver_sha256': digest(Path(__file__)),
            'vectors_seal_sha256': digest(vector_folder / 'seal.json'),
            'reader_sha256': {name: digest(READER / name) for name in ('reader.json', 'reader.safetensors')},
            'reader': 'layers-reliability, seed 2718 (released v0.2.0)'}


def forecast_sap(states, vector_folder, output):
    from research.union_training import formal_sap as sap

    design = sap.verified_design(SAP_ASSAY)
    targets = list(stream_rows(SAP_ASSAY / 'sap-targets.jsonl'))
    dev_targets = list(stream_rows(SAP_ASSAY / 'paape-targets.jsonl'))
    if not {(row['id'], row['stop']) for row in targets + dev_targets} <= states.keys():
        raise ValueError('Vectors do not cover the SAP and Paape targets')
    observations = sap.paape_observations(PAAPE_SOURCE / 'data_brms.Rda', dev_targets)
    x = np.array([sap.features(row, states) for row, _ in observations])
    y = np.array([value for _, value in observations])
    means = x.mean(axis=0)
    centered = x - means
    slopes = np.linalg.solve(centered.T @ centered / len(y) + 0.01 * np.eye(x.shape[1]),
                             centered.T @ (y - y.mean()) / len(y))
    intercept = y.mean() - means @ slopes
    predictions = [{'id': row['id'], 'stop': row['stop'],
                    'forecast': float(intercept + np.dot(sap.features(row, states), slopes))} for row in targets]
    if not all(math.isfinite(row['forecast']) for row in predictions):
        raise ValueError('Nonfinite SAP forecast')
    output.mkdir(parents=True)
    write_rows(output / 'predictions.jsonl', predictions)
    write_json(output / 'seal.json', {
        'protocol_sha256': digest(sap.PROTOCOL), 'code_sha256': digest(Path(sap.__file__)),
        'design_sha256': digest(SAP_ASSAY / 'design.json'), 'predictions_sha256': digest(output / 'predictions.jsonl'),
        'calibration_source_sha256': sap.PAAPE_RT_SHA256, 'calibration_positions': len(observations),
        'calibration_in_sample_r': float(np.corrcoef(x @ slopes + intercept, y)[0, 1]),
        'slopes': slopes.tolist(), 'intercept': float(intercept), 'prediction_count': len(predictions),
        'formal_participant_outcomes_used': False, 'scale': 'development log-duration',
        'design_files_sha256': design['files_sha256'], **provenance(vector_folder),
    })


def forecast_timkey(sap_states, eye_states, vector_folder, output):
    from research.union_training import formal_sap as sap
    from research.union_training import formal_timkey as eye

    design = read_json(EYE_ASSAY / 'geometry.json')
    if digest(eye.PROTOCOL) != design['protocol_sha256']:
        raise ValueError('Eye protocol has changed')
    sap.check_digest(EYE_ASSAY / 'all-stimuli.jsonl', design['stimuli_sha256'])
    sap.check_digest(EYE_ASSAY / 'material-index.jsonl', design['material_index_sha256'])
    documents = {row['id']: row for row in stream_rows(EYE_ASSAY / 'all-stimuli.jsonl')}
    groups = {row['id']: row['article_batch'] for row in stream_rows(EYE_ASSAY / 'material-index.jsonl')}
    dev_x, points = eye.feature_columns(documents.values(), eye_states)
    data = eye.measurements(ONESTOP_EYE, documents, {key: index for index, key in enumerate(points)})
    folds = np.array([groups[key] for key, _ in points])
    sap.verified_design(SAP_ASSAY)
    test_docs, targets = eye.raw_geometry(SAP_ASSAY, SAP_SOURCE)
    selected = {(row['id'], row['stop']) for row in targets}
    test_x, test_points = eye.feature_columns(
        ({**doc, 'stops': [stop for stop in doc['stops'] if (doc['id'], stop) in selected]} for doc in test_docs.values()),
        {key: value for key, value in sap_states.items() if key in selected})
    index = {point: row for row, point in enumerate(test_points)}
    widths = {'intercept': 0, 'lexical_position': 2, 'cogllm': dev_x.shape[1]}
    forecasts = [{**row, 'forecasts': {}} for row in targets]
    fits, development = {}, {}
    for endpoint, stats in zip(eye.OUTCOMES, data, strict=True):
        fits[endpoint], development[endpoint] = {}, {}
        binary = endpoint == 'regressions_out'
        for mode, count in widths.items():
            features, test = dev_x[:, :count], test_x[:, :count]
            held = []
            for fold in (1, 2, 3):
                train = folds != fold
                fit = eye.fit_measurement(features[train], stats[train], binary)
                values, _ = eye.outputs(features[~train], fit)
                losses = eye.wloss(stats[~train], values, fit['variance'])
                held.append({'batch': fold, 'outcomes': int(stats[~train, 0].sum()),
                             'nll': float(losses.sum() / stats[~train, 0].sum())})
            fit = eye.fit_measurement(features, stats, binary)
            values, means = eye.outputs(test, fit)
            if not np.isfinite(values).all() or not np.isfinite(means).all():
                raise ValueError('Nonfinite eye forecast')
            fits[endpoint][mode], development[endpoint][mode] = fit, held
            for row in forecasts:
                position = index[row['id'], row['stop']]
                row['forecasts'].setdefault(endpoint, {})[mode] = {
                    'value': float(values[position]), 'mean': float(means[position]), 'variance': fit['variance']}
    output.mkdir(parents=True)
    write_rows(output / 'predictions.jsonl', forecasts)
    write_json(output / 'fit.json', {'models': fits, 'development': development, 'widths': widths,
                                     'measurement_totals': dict(zip(eye.OUTCOMES, data[:, :, 0].sum(axis=1).astype(int).tolist()))})
    write_json(output / 'seal.json', {
        'protocol_sha256': digest(eye.PROTOCOL), 'forecast_code_sha256': digest(Path(eye.__file__)),
        'structural_source_sha256': {eye.WORD_INDEX: eye.WORD_INDEX_SHA256}, 'formal_outcome_columns_read': [],
        'forecasts': len(forecasts),
        'files_sha256': {name: digest(output / name) for name in ('predictions.jsonl', 'fit.json')},
        **provenance(vector_folder),
    })


def forecast_anglin(states, config, weights, vector_folder, output):
    from research.union_training import formal_anglin as anglin
    from research.union_training.fit_observations import MIN_SCALE

    receipt = anglin.verify_prepared(ANGLIN_PREPARED)
    endpoint = config['endpoints'][anglin.HEAD]
    if endpoint['likelihood'] != 'paired_gaussian':
        raise ValueError('Unexpected Rodger head')
    prefix = f'heads.{anglin.HEAD}.'
    weight = weights[prefix + 'linear.weight'].double().numpy()
    bias = weights[prefix + 'linear.bias'].double().numpy()
    offset = float(weights[prefix + 'post_offset'])
    responses = []
    for row in stream_rows(ANGLIN_PREPARED / 'stimuli.jsonl'):
        raw = np.stack([states[row['id'], stop] for stop in row['stops']]) @ weight.T + bias
        # The first stop is the rating before reading; the second and third are ratings after reading.
        means = (raw[:, 0] + np.array([0.0, offset, offset])) * endpoint['spread'] + endpoint['center']
        spreads = (np.logaddexp(0, raw[:, 1]) + MIN_SCALE) * endpoint['spread']
        probs = [anglin.ordinal_probability(float(mu), float(sigma)) for mu, sigma in zip(means, spreads, strict=True)]
        responses.append({'id': row['id'], 'rodger_scale_means': means.tolist(), 'rodger_scale_sd': spreads.tolist(),
                          'probs': probs, 'mean_1_to_8': [sum(i * p for i, p in enumerate(time, 1)) for time in probs]})
    if {row['id'] for row in responses} != {row['id'] for row in receipt['histories']}:
        raise ValueError('Anglin forecasts do not cover the eight histories')
    output.mkdir(parents=True)
    write_json(output / 'predictions.json', {'prepared_receipt_sha256': digest(ANGLIN_PREPARED / 'receipt.json'),
                                             'head_sha256': digest(READER / 'reader.safetensors'),
                                             'extraction_sha256': digest(vector_folder / 'seal.json'),
                                             'responses': responses})
    write_json(output / 'seal.json', {'predictions_sha256': digest(output / 'predictions.json'),
                                      'protocol_sha256': digest(anglin.PROTOCOL),
                                      'analysis_code_sha256': digest(Path(anglin.__file__)), **provenance(vector_folder)})


def onestop_baseline(meco):
    """Share of correct first readings in the training rows of the OneStop endpoint, as `formal_meco.baseline`.

    The reader's packet holds no text file, so the passage overlap check of that function is replaced by the
    earlier check against the same 27,167 texts (receipt `source_stimuli_sha256`).
    """
    receipt = read_json(PACKET / 'receipt.json')
    if receipt['source_stimuli_sha256'] != '498b2caf6cb53173edd4a473b8e9c20ca21830fc066ba52760cecc08c88e0e40':
        raise ValueError('The reader trained on other texts than the overlap checks covered')
    index = read_json(PACKET / 'index.json')
    task = next(task for task in index['tasks'] if task['name'] == meco.HEAD)
    if (task['source'], task['likelihood'], task['coordinates'], task['labels']) != (
            'onestop-rereading', 'categorical', 'point', [0, 1]):
        raise ValueError('OneStop training response contract changed')
    if digest(PACKET / task['file']) != receipt['packet_sha256'][task['file']]:
        raise ValueError('OneStop rows changed')
    wrong = correct = 0
    for row in stream_rows(PACKET / task['file']):
        if row['role'] == 0:
            no, yes = row['outcome']
            wrong, correct = wrong + int(no), correct + int(yes)
    return {'study': 'onestop-rereading', 'readout': meco.HEAD, 'correct': correct, 'trials': correct + wrong,
            'probability': correct / (correct + wrong)}


def forecast_meco(states, weights, vector_folder, output):
    from research.union_training import formal_meco as meco

    preparation = read_json(MECO_PREPARED / 'stimulus-seal.json')
    pins = meco.source_pins()
    if (preparation['family'] != meco.FAMILY or preparation['protocol_sha256'] != digest(meco.PROTOCOL)
            or preparation['formal_holdout_sha256'] != digest(meco.HOLDOUT)
            or preparation['stimuli_sha256'] != digest(MECO_PREPARED / 'stimuli.jsonl')):
        raise ValueError('Prepared MECO data no longer match the registered note')
    stimuli = list(stream_rows(MECO_PREPARED / 'stimuli.jsonl'))
    if [row['id'] for row in stimuli] != [meco.passage_id(passage) for passage in meco.PASSAGES]:
        raise ValueError('Unexpected MECO passages')
    prefix = f'heads.{meco.HEAD}.linear.'
    weight, bias = weights[prefix + 'weight'].double(), weights[prefix + 'bias'].double()
    forecasts = []
    for row in stimuli:
        vector = torch.as_tensor(states[row['id'], row['stops'][0]], dtype=torch.float64)
        forecasts.append({'id': row['id'],
                          'log_probabilities': torch.log_softmax(vector @ weight.T + bias, dim=-1).tolist()})
    reference = onestop_baseline(meco)
    output.mkdir(parents=True)
    write_rows(output / 'forecasts.jsonl', forecasts)
    write_json(output / 'forecast-seal.json', {
        'family': meco.FAMILY, 'readout': meco.HEAD, 'baseline': reference,
        'protocol_sha256': digest(meco.PROTOCOL), 'formal_holdout_sha256': digest(meco.HOLDOUT),
        'analysis_code_sha256': digest(Path(meco.__file__)), 'data_sha256': pins[meco.OUTCOME],
        'training_packet_receipt_sha256': digest(PACKET / 'receipt.json'),
        'stimulus_seal_sha256': digest(MECO_PREPARED / 'stimulus-seal.json'),
        'forecasts_sha256': digest(output / 'forecasts.jsonl'), **provenance(vector_folder),
    })


def forecast(vector_folder, output):
    if output.exists():
        raise FileExistsError(output)
    seal, table = load_vectors(vector_folder)
    if seal['protocol_section_sha256'] != digest_text(protocol_section()):
        raise ValueError('The protocol section changed after the vectors were made')
    config, weights, _ = released()
    output.mkdir(parents=True)
    forecast_sap(table['sap'], vector_folder, output / 'sap')
    forecast_timkey(table['sap'], table['onestop'], vector_folder, output / 'timkey')
    forecast_anglin(table['anglin'], config, weights, vector_folder, output / 'anglin')
    forecast_meco(table['meco'], weights, vector_folder, output / 'meco')
    write_json(output / 'seal.json', {
        'files_sha256': {str(path.relative_to(output)): digest(path)
                         for path in sorted(output.rglob('*')) if path.is_file()},
        **provenance(vector_folder)})


def score(forecasts, output):
    from research.union_training import formal_anglin, formal_meco, formal_sap, formal_timkey

    seal = read_json(forecasts / 'seal.json')
    for name, expected in seal['files_sha256'].items():
        if digest(forecasts / name) != expected:
            raise ValueError(f'Forecast changed after sealing: {name}')
    output.mkdir(parents=True, exist_ok=False)
    formal_sap.score(SAP_ASSAY, forecasts / 'sap', SAP_SOURCE, output / 'sap.json')
    formal_timkey.score(forecasts / 'timkey', SAP_SOURCE, output / 'timkey.json')
    formal_anglin.score(ANGLIN_SOURCE, ANGLIN_PREPARED, forecasts / 'anglin', output / 'anglin.json')
    formal_meco.score(MECO_SOURCE, forecasts / 'meco', digest(forecasts / 'meco' / 'forecast-seal.json'),
                      output / 'meco.json')
    write_json(output / 'seal.json', {'forecast_seal_sha256': digest(forecasts / 'seal.json'),
                                      'files_sha256': {path.name: digest(path) for path in sorted(output.glob('*.json'))}})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stage', choices=('vectors', 'forecast', 'score'))
    parser.add_argument('--vectors', type=Path, default=CACHE / 'reader-agreement/holdouts/vectors')
    parser.add_argument('--forecasts', type=Path, default=Path('research/results/reader-agreement/holdouts/forecasts'))
    parser.add_argument('--scores', type=Path, default=Path('research/results/reader-agreement/holdouts/scores'))
    options = parser.parse_args()
    if options.stage == 'vectors':
        vectors(options.vectors)
    elif options.stage == 'forecast':
        forecast(options.vectors, options.forecasts)
    else:
        score(options.forecasts, options.scores)
