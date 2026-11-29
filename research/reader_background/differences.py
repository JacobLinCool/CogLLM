"""How large and how reliable are the differences between reader groups?  See protocol.md.

    python -m research.reader_background.differences
"""

import csv
from collections import defaultdict
import io
import json
import math
from pathlib import Path
import zipfile

import numpy as np


CACHE = Path('.cache/cogllm')
OUT = Path('research/results/reader-background/differences.json')
DRAWS, SEED = 2000, 1729
POTEC_VOLUME = {'b0': 'b0', 'b1': 'b1', 'b2': 'b2', 'b3': 'b3-b5', 'b4': 'b3-b5', 'b5': 'b3-b5',
                'p0': 'p0+p3', 'p3': 'p0+p3', 'p1': 'p1+p5', 'p5': 'p1+p5', 'p2': 'p2+p4', 'p4': 'p2+p4'}


class Cells:
    """Responses grouped by unit and reader group, with each unit's material family."""

    def __init__(self):
        self.values = defaultdict(lambda: defaultdict(list))   # unit -> group -> responses
        self.family = {}
        self.keyed = []                                         # (unit, reader, group, value) where readers are known

    def add(self, unit, family, group, value, reader=None):
        self.values[unit][group].append(float(value))
        self.family[unit] = family
        if reader is not None:
            self.keyed.append((unit, reader, group, float(value)))

    def add_counts(self, unit, family, group, marked, seen):
        self.values[unit][group].extend([1.0] * marked + [0.0] * (seen - marked))
        self.family[unit] = family


def summary(cells, first, second):
    result = moment_summary(cells, first, second)
    if result is not None and cells.keyed:
        result.update(split_half(cells, first, second))
    return result


def moment_summary(cells, first, second):
    """Mean difference, reliability of the per-unit difference and agreement between groups, with intervals."""
    units = [u for u, groups in cells.values.items() if groups.get(first) and groups.get(second)]
    if len(units) < 4:
        return None
    pooled = {}
    for g in (first, second):
        values = [v for u in units for v in cells.values[u][g]]
        within = [np.var(cells.values[u][g], ddof=1) for u in units if len(cells.values[u][g]) > 1]
        pooled[g] = float(np.mean(within)) if within else float(np.var(values, ddof=1))
    rows = []
    for u in units:
        row = []
        for g in (first, second):
            x = np.asarray(cells.values[u][g])
            var = np.var(x, ddof=1) if len(x) > 1 else pooled[g]
            row += [x.mean(), var / len(x), len(x)]
        rows.append(row)
    a = np.asarray(rows)
    fam = np.asarray([cells.family[u] for u in units])
    names, index = np.unique(fam, return_inverse=True)
    members = [np.flatnonzero(index == k) for k in range(len(names))]

    def stats(take):
        m1, s1, m2, s2 = a[take, 0], a[take, 1], a[take, 3], a[take, 4]
        d, noise = m1 - m2, s1 + s2
        out = {'mean_difference': d.mean()}
        vd = d.var(ddof=1) if len(d) > 1 else np.nan
        out['difference_reliability'] = (vd - noise.mean()) / vd if vd > 0 else np.nan
        mean = (m1 + m2) / 2
        vm = mean.var(ddof=1) if len(mean) > 1 else np.nan
        out['unit_mean_reliability'] = (vm - (noise / 4).mean()) / vm if vm > 0 else np.nan
        out['group_correlation'] = np.corrcoef(m1, m2)[0, 1] if len(m1) > 2 and m1.std() > 0 and m2.std() > 0 else np.nan
        true_d = max(vd - noise.mean(), 0.0)
        true_m = max(vm - (noise / 4).mean(), 0.0)
        out['difference_to_unit_variance'] = true_d / true_m if true_m > 0 else np.nan
        return out

    point = stats(np.arange(len(units)))
    rng = np.random.default_rng(SEED)
    draws = defaultdict(list)
    for _ in range(DRAWS):
        take = np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
        for key, value in stats(take).items():
            draws[key].append(value)
    result = {'units': len(units), 'families': len(names),
              'readers_per_unit': [float(np.median(a[:, 2])), float(np.median(a[:, 5]))]}
    for key, value in point.items():
        sample = np.asarray(draws[key], dtype=float)
        sample = sample[np.isfinite(sample)]
        result[key] = None if not np.isfinite(value) else float(value)
        result[key + '_interval'] = [float(x) for x in np.percentile(sample, [2.5, 97.5])] if len(sample) else None
    return result


def split_half(cells, first, second, splits=50, draws=500, inner=10):
    """Spearman–Brown split-half reliability of the per-unit group difference, readers split at random."""
    if not cells.keyed:
        return None
    units = sorted({u for u, _, _, _ in cells.keyed}, key=str)
    readers = sorted({r for _, r, _, _ in cells.keyed}, key=str)
    ui, ri = {u: i for i, u in enumerate(units)}, {r: i for i, r in enumerate(readers)}
    total = np.zeros((2, len(units), len(readers)))
    count = np.zeros((2, len(units), len(readers)))
    for u, r, g, v in cells.keyed:
        if g in (first, second):
            k = 0 if g == first else 1
            total[k, ui[u], ri[r]] += v
            count[k, ui[u], ri[r]] += 1
    fam = np.asarray([cells.family[u] for u in units])
    names, index = np.unique(fam, return_inverse=True)
    members = [np.flatnonzero(index == k) for k in range(len(names))]
    rng = np.random.default_rng(SEED)

    def one(take, n_splits):
        values = []
        for _ in range(n_splits):
            half = rng.random(len(readers)) < 0.5
            d = []
            for mask in (half, ~half):
                m = [total[k][take][:, mask].sum(1) / np.maximum(count[k][take][:, mask].sum(1), 1e-9) for k in (0, 1)]
                ok = [(count[k][take][:, mask].sum(1) > 0) for k in (0, 1)]
                d.append((m[0] - m[1], ok[0] & ok[1]))
            keep = d[0][1] & d[1][1]
            if keep.sum() < 4 or d[0][0][keep].std() == 0 or d[1][0][keep].std() == 0:
                continue
            r = np.corrcoef(d[0][0][keep], d[1][0][keep])[0, 1]
            values.append(2 * r / (1 + r) if r > -1 else np.nan)
        return float(np.nanmean(values)) if values else np.nan

    point = one(np.arange(len(units)), splits)
    sample = [one(np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))]), inner)
              for _ in range(draws)]
    sample = np.asarray(sample)[np.isfinite(sample)]
    return {'difference_reliability_split_half': point,
            'difference_reliability_split_half_interval': np.percentile(sample, [2.5, 97.5]).tolist() if len(sample) else None}


def cwi():
    cells = Cells()
    with zipfile.ZipFile(CACHE / 'core-features/cwi-source/cwishareddataset.zip') as archive:
        for name in sorted(archive.namelist()):
            if not (name.startswith('traindevset/english/') and name.endswith('.tsv')):
                continue
            for row in csv.reader(io.TextIOWrapper(archive.open(name), encoding='utf-8'), delimiter='\t', quoting=csv.QUOTE_NONE):
                hit, sentence, start, end = row[0], row[1], row[2], row[3]
                unit = (sentence, start, end)
                if unit in cells.family:
                    continue
                cells.add_counts(unit, hit, 'native', int(row[7]), int(row[5]))
                cells.add_counts(unit, hit, 'non-native', int(row[8]), int(row[6]))
    return {'cwi_marked': {'native − non-native': summary(cells, 'native', 'non-native')}}


def student_annotations():
    base = CACHE / 'studentannotations/guide-v1/local'
    language = {r['reader']: r['language'] for r in map(json.loads, open(base / 'readers.jsonl'))}
    design = {r['trial']: r for r in map(json.loads, open(base / 'trial-design.jsonl'))}
    cells = Cells()
    for row in map(json.loads, open(base / 'outcomes.jsonl')):
        trial = design[row['trial']]
        group = 'German only' if language[trial['reader']] == 0 else 'other home language'
        cells.add(trial['id'], trial['id'], group, row['grade'], trial['reader'])
    return {'studentannotations_difficulty': {
        'German only − other home language': summary(cells, 'German only', 'other home language')}}


def kerwer():
    base = CACHE / 'kerwer-2021/holdout/scoring'
    profiles = {r['reader']: r for r in map(json.loads, open(base / 'prereading-profiles.jsonl'))}
    design = {r['id']: r for r in map(json.loads, open(base / 'design.jsonl'))}
    out = {}
    for variable in ('english_e_pa', 'research_familiarity'):
        known = [p[variable] for p in profiles.values() if p.get(variable) is not None]
        median = float(np.median(known))
        for response in ('comprehensibility', 'confusion', 'frustration'):
            cells = Cells()
            for row in map(json.loads, open(base / 'public-study-ratings.jsonl')):
                value = profiles.get(row['reader'], {}).get(variable)
                if value is None or row.get(response) is None:
                    continue
                group = 'upper' if value > median else 'lower'
                cells.add(row['id'], design[row['id']]['study'], group, row[response], row['reader'])
            out.setdefault(f'kerwer_{response}', {})[f'{variable} upper − lower (median {median:g})'] = \
                summary(cells, 'upper', 'lower')
    return out


def nahatame():
    rows = list(csv.DictReader(open(CACHE / 'nahatame/raw/df_individual.csv', encoding='utf-8-sig')))
    median = float(np.median(sorted({float(r['pro']) for r in rows if r['pro'] not in ('', 'NA')})))
    out = {}
    for response, read in (('difficulty_rating', lambda r: float(r['Subjective'])),
                           ('comprehension_share', lambda r: float(r['acc'])),
                           ('log_fixation_ms_per_word', lambda r: math.log(float(r['sum_duration']) / float(r[' number words'])))):
        cells = Cells()
        for r in rows:
            try:
                value, pro = read(r), float(r['pro'])
            except (ValueError, ZeroDivisionError):
                continue
            cells.add(r['text'], r['text'], 'upper' if pro > median else 'lower', value, r['subject'])
        out[f'nahatame_{response}'] = {f'proficiency upper − lower (median {median:g})': summary(cells, 'upper', 'lower')}
    return out


def potec_rows():
    base = CACHE / 'potec/raw'
    with zipfile.ZipFile(base / 'reading-measures.zip') as archive:
        for member in sorted(archive.namelist()):
            if member.startswith('reading_measures/') and member.endswith('_rm.tsv'):
                yield from csv.DictReader(io.TextIOWrapper(archive.open(member), encoding='utf-8'), delimiter='\t')


def potec_group(row):
    # Discipline matches the text's domain.  PoTeC's own `expert_reading` label also requires graduate level.
    expert = row['reader_discipline_numeric'] == row['text_domain_numeric']
    level = 'graduate' if row['level_of_studies_numeric'] == '1' else 'undergraduate'
    return expert, level


def potec():
    measures = {'log_fprt': {}, 'first_pass_regression': {}, 'reread': {}, 'log_rrt': {}}
    cells = {name: {'expert': Cells(), 'level': Cells(), 'knowledge': Cells()} for name in measures}
    answers = {kind: {'expert': Cells(), 'level': Cells(), 'knowledge': Cells()} for kind in ('tq', 'bq')}
    seen_trial = set()
    for row in potec_rows():
        expert, level = potec_group(row)
        text = row['text_id']
        unit = (text, int(row['sent_index_in_text']), int(row['word_index_in_sent']))
        family = POTEC_VOLUME[text]
        knowledge = f"{'expert' if expert else 'non-expert'} {level}"
        values = {'first_pass_regression': float(row['FPReg']), 'reread': float(row['RR'])}
        if float(row['FPRT']) > 0:
            values['log_fprt'] = math.log(float(row['FPRT']))
        if float(row['RRT']) > 0:
            values['log_rrt'] = math.log(float(row['RRT']))
        reader = row['reader_id']
        for name, value in values.items():
            cells[name]['expert'].add(unit, family, 'expert' if expert else 'non-expert', value, reader)
            cells[name]['knowledge'].add(unit, family, knowledge, value)
            if expert:
                cells[name]['level'].add(unit, family, level, value, reader)
        trial = (row['reader_id'], text)
        if trial not in seen_trial:
            seen_trial.add(trial)
            for kind in ('tq', 'bq'):
                for number in '123':
                    value = row.get(f'acc_{kind}_{number}', '')
                    if value in ('', 'NA', 'nan'):
                        continue
                    question = (text, number)
                    answers[kind]['expert'].add(question, family, 'expert' if expert else 'non-expert', float(value), row['reader_id'])
                    answers[kind]['knowledge'].add(question, family, knowledge, float(value))
                    if expert:
                        answers[kind]['level'].add(question, family, level, float(value), row['reader_id'])
    out = {}
    named = {**{f'potec_{k}': v for k, v in cells.items()},
             'potec_text_question_correct': answers['tq'], 'potec_background_question_correct': answers['bq']}
    for name, groups in named.items():
        out[name] = {'expert − non-expert': summary(groups['expert'], 'expert', 'non-expert'),
                     'graduate − undergraduate, experts': summary(groups['level'], 'graduate', 'undergraduate'),
                     'knowledge_range': knowledge_range(groups['knowledge'])}
    return out


def knowledge_range(cells):
    """Group means in the assumed order of knowledge, and adjacent differences with family intervals."""
    order = ['non-expert undergraduate', 'non-expert graduate', 'expert undergraduate', 'expert graduate']
    units = [u for u, g in cells.values.items() if all(g.get(k) for k in order)]
    fam = np.asarray([cells.family[u] for u in units])
    names, index = np.unique(fam, return_inverse=True)
    members = [np.flatnonzero(index == k) for k in range(len(names))]
    means = np.asarray([[np.mean(cells.values[u][k]) for k in order] for u in units])

    def stat(take):
        m = means[take].mean(0)
        return m, np.diff(m)

    m, d = stat(np.arange(len(units)))
    rng = np.random.default_rng(SEED)
    draws = np.asarray([stat(np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))]))[1]
                        for _ in range(DRAWS)])
    return {'units': len(units), 'order': order, 'group_means': m.tolist(),
            'adjacent_differences': d.tolist(),
            'adjacent_intervals': np.percentile(draws, [2.5, 97.5], axis=0).T.tolist()}


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not math.isfinite(float(x)) else round(float(x), 5)
    if isinstance(x, np.integer):
        return int(x)
    return x


if __name__ == '__main__':
    result = {}
    for part in (cwi, student_annotations, kerwer, nahatame, potec):
        result.update(part())
        print(part.__name__, 'done', flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(clean(result), indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    for name, contrasts in result.items():
        for contrast, s in contrasts.items():
            if contrast == 'knowledge_range' or s is None:
                continue
            f = lambda k: 'NA' if s[k] is None else f"{s[k]:+.3f}" if k == 'mean_difference' else f"{s[k]:.2f}"
            iv = lambda k: '' if not s.get(k + '_interval') else '[{:.2f}, {:.2f}]'.format(*s[k + '_interval'])
            print(f"{name:40s} {contrast:42s} n={s['units']:5d} fam={s['families']:4d} diff={f('mean_difference')} "
                  f"{iv('mean_difference')} relD={f('difference_reliability')} {iv('difference_reliability')} "
                  f"relU={f('unit_mean_reliability')} r={f('group_correlation')} "
                  f"splitD={'NA' if s.get('difference_reliability_split_half') is None else round(s['difference_reliability_split_half'], 2)} "
                  f"{iv('difference_reliability_split_half')}")
