"""Do forecasts follow the studies' own text changes, or only the differences between positions?

Several studies show readers more than one version of the same material.  A forecast can correlate highly
with the observed means because positions differ (the first region against a late one, a long sentence
against a short one) while missing what changed between versions.  For each pair of versions of one
material we take the observed difference at each matching position and the forecast difference, and
correlate the two over all pairs and positions of the development rows.

- Frick: two versions of a story differ in one early sentence; the response is the chance that a reader
  who has not yet reported a misfit does so at each later sentence.
- Context readback and first readback: versions of an item differ in context or structure; the response
  is the chance that a reader whose eyes have not yet gone back does so at each region.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from research.backbone_transfer.extract import stream_rows


MIN_READERS = 5     # positions with fewer readers at risk in either version are left out


def first_event_hazards(probabilities, stops):
    mass = np.asarray(probabilities[:stops], dtype=float)
    survival = 1 - np.concatenate(([0.0], np.cumsum(mass)))[:stops]
    return mass / np.maximum(survival, 1e-12)


def observed_hazards(counts):
    counts = np.asarray(counts, dtype=float)
    at_risk = counts.sum() - np.concatenate(([0.0], np.cumsum(counts[:-1])))
    return counts[:-1] / np.maximum(at_risk[:-1], 1e-12), at_risk[:-1]


def frick(packet, archives):
    rows = list(stream_rows(packet / 'frick_first_report.jsonl'))
    first = next(iter(archives.values()))
    families = defaultdict(list)
    for k, i in enumerate(first['frick_first_report.development.rows']):
        families[rows[i]['family']].append((int(i), k))
    differences = {name: [] for name in archives}
    observed, stories = [], []
    for family, members in sorted(families.items()):
        if len(members) != 2:
            continue
        (i, k), (j, m) = members
        hi, ri = observed_hazards(rows[i]['outcome'])
        hj, rj = observed_hazards(rows[j]['outcome'])
        stops = min(len(hi), len(hj))
        keep = (ri[:stops] >= MIN_READERS) & (rj[:stops] >= MIN_READERS)
        change = (hj - hi)[:stops]
        observed += list(change[keep])
        largest = int(np.argmax(np.abs(np.where(keep, change, 0))))
        story = {'family': family, 'sentence': largest + 2, 'observed': [float(hi[largest]), float(hj[largest])]}
        for name, archive in archives.items():
            probabilities = archive['frick_first_report.development.probabilities']
            pi, pj = first_event_hazards(probabilities[k], stops), first_event_hazards(probabilities[m], stops)
            differences[name] += list((pj - pi)[keep])
            story[name] = [float(pi[largest]), float(pj[largest])]
        stories.append(story)
    return {'positions': len(observed), 'families': len(stories),
            'correlation': {name: float(np.corrcoef(observed, values)[0, 1]) for name, values in differences.items()},
            'largest_change_per_story': stories}


def readback(packet, archives, name):
    rows = list(stream_rows(packet / f'{name}.jsonl'))
    first = next(iter(archives.values()))
    documents = defaultdict(list)
    for k, i in enumerate(first[f'{name}.development.rows']):
        row = rows[int(i)]
        documents[row['family'], row['coordinates'][0][0]].append((row['coordinates'][0][1], row['outcome'], k))
    families = defaultdict(list)
    for (family, _), regions in documents.items():
        families[family].append(sorted(regions))
    observed, differences = [], {model: [] for model in archives}
    for versions in families.values():
        for a in range(len(versions)):
            for b in range(a + 1, len(versions)):
                if len(versions[a]) != len(versions[b]):
                    continue
                for (_, ca, ka), (_, cb, kb) in zip(versions[a], versions[b]):
                    if sum(ca) < MIN_READERS or sum(cb) < MIN_READERS:
                        continue
                    observed.append(ca[1] / sum(ca) - cb[1] / sum(cb))
                    for model, archive in archives.items():
                        probability = archive[f'{name}.development.probabilities'][:, 1]
                        differences[model].append(float(probability[ka] - probability[kb]))
    return {'positions': len(observed), 'families': len(families),
            'observed_sd': float(np.std(observed)),
            'forecast_sd': {model: float(np.std(values)) for model, values in differences.items()},
            'correlation': {model: float(np.corrcoef(observed, values)[0, 1]) for model, values in differences.items()}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--packet', type=Path, required=True)
    parser.add_argument('--forecast', action='append', required=True, metavar='NAME=PATH')
    parser.add_argument('--out', type=Path, required=True)
    options = parser.parse_args()
    archives = {name: np.load(path, allow_pickle=False) for name, path in (item.split('=', 1) for item in options.forecast)}
    result = {'frick_first_report': frick(options.packet, archives),
              'context_first_readback': readback(options.packet, archives, 'context_first_readback'),
              'first_readback_risk': readback(options.packet, archives, 'first_readback_risk')}
    options.out.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    for name, item in result.items():
        print(name, item['positions'], 'positions', item['families'], 'families', {k: round(v, 3) for k, v in item['correlation'].items()})
