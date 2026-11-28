"""Check the packet-based reliability of unit means against raw responses that carry reader identifiers.

The packet stores each unit's count, mean and variance without reader keys, so `agreement.py` treats the
readers of a unit as exchangeable.  This script goes back to the raw trial-level files, rebuilds the same
units and the same score per response, and estimates the reliability of the full-sample unit means by
splitting the readers into two random halves:

    r            Pearson correlation between the two halves' unit means, over units with a reader in both
    reliability  2 r / (1 + r), the Spearman-Brown correction to the full sample

Where a design assigns readers to lists or conditions, readers are split within those groups.  For the
four endpoints whose packet rows hold one response or one published mean, the script regroups the raw
answers into units that several readers share, where the raw files allow it.

Each record also carries two reader-blind values computed from the count, mean and variance of the same
units: the packet formula of `agreement.py`, and the same formula with every unit weighted equally.  They
separate a gap caused by reader identity from a gap caused by unequal numbers of readers per unit.

    python3 -m research.reader_agreement.reader_keyed
"""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import struct

import numpy as np

from research.reader_agreement.agreement import Units, analyse, build_units, clean, read_jsonl


SPLITS = 1000
SEED = 20261127
FLAG = 0.10
CACHE = Path('.cache/cogllm')
PACKET = CACHE / 'adaptive-joint/inputs/observations'
AGREEMENT = Path('research/results/reader-agreement/agreement.json')
OUT = Path('research/results/reader-agreement/reader-keyed.json')
AFTER, CHANGE = 'rating after reading', 'change in rating'

NO_READER_KEY = {
    'ambistory_joint': 'ambistory/source/*.json and causal-v3 list the five ratings of a story by position only; '
                       'no annotator identifier is released.',
    'clear_excerpt_easiness': 'clear-reading-ease/raw/CLEAR_corpus_final.xlsx holds one easiness coefficient and '
                              'its standard error per excerpt; the pairwise comparisons behind it are not there.',
    'cwi_native_marked': 'core-features/cwi and the released files in core-features/cwi-source hold only the '
                         'number of annotators who marked each target.',
    'cwi_nonnative_marked': 'core-features/cwi and the released files in core-features/cwi-source hold only the '
                            'number of annotators who marked each target.',
    'scarecrow_retrospective_contradiction_mark_ordinal':
        'semantic-tracking/scarecrow/grouped_data.csv lists the ten annotations of a text by position only; '
        'no worker identifier links an annotator across texts.',
    'textcomplexityde_complexity': 'textcomplexityde/raw/ratings.csv holds only vote count, mean and standard '
                                   'deviation per sentence.',
    'textcomplexityde_lexical_difficulty': 'textcomplexityde/raw/ratings.csv holds only vote count, mean and '
                                           'standard deviation per sentence.',
    'textcomplexityde_understandability': 'textcomplexityde/raw/ratings.csv holds only vote count, mean and '
                                          'standard deviation per sentence.',
    'complex_word_difficulty': 'raw/complex/{train,trial,test-labels}/*.tsv hold one published mean per target '
                               '(columns id, corpus, sentence, token, complexity). No per-annotator rating, vote '
                               'count or spread exists locally, so no estimate is possible.',
}


def digest(text):
    return sha256(text.encode('utf-8')).hexdigest()


def point(text, stop=None):
    """Packet coordinate of a response: the text's hash and the character where the response is read."""
    return digest(text), len(text) if stop is None else stop


def indexed(rows, field='id'):
    return {row[field]: row for row in rows}


def lists(seen, minimum=3):
    """Name each reader's list.  Readers with the same set of materials form a list; a reader with a rare
    set (for example after a lost trial) joins the common list that overlaps most with what they saw."""
    sets = {reader: frozenset(items) for reader, items in seen.items()}
    common = [items for items, count in Counter(sets.values()).most_common() if count >= minimum]
    result = {}
    for reader, items in sets.items():
        overlap = [len(items & other) / len(items | other) for other in common]
        best = int(np.argmax(overlap)) if overlap else -1
        result[reader] = f'list-{best + 1}' if best >= 0 and overlap[best] > 0 else 'other'
    return result


class RWorkspace:
    """Read the data frames of a gzip-compressed R workspace (XDR serialisation, versions 2 and 3)."""

    NA = -2147483648

    def __init__(self, path):
        with gzip.open(path, 'rb') as stream:
            data = stream.read()
        if data[:5] not in (b'RDX2\n', b'RDX3\n') or data[5:7] != b'X\n':
            raise ValueError(f'Not a gzip-compressed XDR R workspace: {path}')
        self.data, self.at, self.refs = memoryview(data), 7, []
        version = self.int()
        self.at += 8
        if version == 3:
            skip = self.int()
            self.at += skip

    def int(self):
        value, = struct.unpack_from('>i', self.data, self.at)
        self.at += 4
        return value

    def array(self, kind, size):
        n = self.int()
        if n == -1:
            high, low = self.int(), self.int()
            n = (high << 32) + (low & 0xFFFFFFFF)
        out = np.frombuffer(self.data, dtype=kind, count=n, offset=self.at)
        self.at += n * size
        return out

    def pairs(self, flags):
        items = []
        while flags & 0xFF == 2:
            if flags & 0x200:
                self.item()
            tag = self.item() if flags & 0x400 else None
            items.append((tag, self.item()))
            flags = self.int()
        if flags & 0xFF != 254:
            raise ValueError('Unexpected end of an R pairlist')
        return items

    def item(self):
        flags = self.int()
        kind = flags & 0xFF
        if kind in (254, 253, 252, 251, 250, 242, 241):
            return None
        if kind == 255:
            return self.refs[(flags >> 8 or self.int()) - 1]
        if kind == 1:
            self.refs.append(self.item())
            return self.refs[-1]
        if kind == 2:
            return self.pairs(flags)
        if kind == 9:
            n = self.int()
            if n == -1:
                return None
            text = bytes(self.data[self.at:self.at + n])
            self.at += n
            return text.decode('latin-1' if flags >> 12 & 4 else 'utf-8')
        if kind == 238:
            info, state, attributes = self.item(), self.item(), self.item()
            return self.compact(info[0][1], state, dict(attributes or []))
        if kind in (10, 13):
            value = self.array('>i4', 4)
        elif kind == 14:
            value = self.array('>f8', 8)
        elif kind in (16, 19):
            value = [self.item() for _ in range(self.int())]
        elif kind == 22:
            self.refs.append(None)
            self.item()
            self.item()
            value = None
        else:
            raise ValueError(f'Unsupported R object type {kind}')
        attributes = dict(self.item() or []) if flags & 0x200 else {}
        return {'values': value, 'attributes': attributes} if attributes else value

    def compact(self, name, state, attributes):
        if name in ('compact_intseq', 'compact_realseq'):
            n, start, step = (float(x) for x in state)
            value = start + step * np.arange(int(n))
        elif name == 'deferred_string':
            source = state[0][1]
            source = source['values'] if isinstance(source, dict) else source
            value = [None if x != x or x == self.NA else str(int(x)) if float(x) == int(x) else repr(float(x))
                     for x in np.asarray(source).tolist()]
        elif name.startswith('wrap_'):
            value = state[0]
            if isinstance(value, dict) and not attributes:
                return value
            value = value['values'] if isinstance(value, dict) else value
        else:
            raise ValueError(f'Unsupported compact R vector {name}')
        return {'values': value, 'attributes': attributes} if attributes else value

    @classmethod
    def frames(cls, path):
        """{object name: {column name: list}}; factor columns come back as their labels."""
        def plain(value):
            if isinstance(value, dict):
                levels, value = value['attributes'].get('levels'), value['values']
                if levels is not None:
                    levels = levels['values'] if isinstance(levels, dict) else levels
                    return [None if code == cls.NA else levels[code - 1] for code in np.asarray(value).tolist()]
            return value.tolist() if isinstance(value, np.ndarray) else list(value)

        frames = {}
        for name, value in cls(path).item():
            if isinstance(value, dict) and isinstance(value['values'], list) and 'names' in value['attributes']:
                names = value['attributes']['names']
                names = names['values'] if isinstance(names, dict) else names
                frames[name] = {key: plain(column) for key, column in zip(names, value['values'])}
        return frames


class Raw:
    """Collect one row per raw response: analysis unit, reader, the reader's group, and the score."""

    def __init__(self, cache):
        self.cache = cache
        self.rows = defaultdict(list)       # (endpoint, score label or None) -> responses
        self.files = {}
        self.design = {}
        self.regrouped = {}
        self.opened = []

    def path(self, relative):
        if relative not in self.opened:
            self.opened.append(relative)
        return self.cache / relative

    def jsonl(self, relative):
        return read_jsonl(self.path(relative))

    def add(self, endpoint, unit, reader, score, group='', label=None, coordinate=None):
        """`coordinate` is the packet coordinate of the response when `unit` regroups several of them."""
        self.rows[endpoint, label].append((unit, reader, group, score, unit if coordinate is None else coordinate))

    def load(self, loader):
        self.opened = []
        before = set(self.rows)
        loader(self)
        for key in set(self.rows) - before:
            self.files.setdefault(key, list(self.opened))


# ---------------------------------------------------------------------------------------------------------
# One loader per source.  Each mirrors the parser that built the packet (research/union_training/*.py) and
# keeps the reader key that the parser dropped.
# ---------------------------------------------------------------------------------------------------------

def kerwer(raw):
    base = 'kerwer-2021/holdout'
    text = {row['id']: row['text'] for row in raw.jsonl(f'{base}/model_input/stimuli.jsonl')}
    for row in raw.jsonl(f'{base}/scoring/public-study-ratings.jsonl'):
        for name in ('comprehensibility', 'confusion', 'frustration'):
            raw.add(f'kerwer_{name}', point(text[row['id']]), row['reader'], row[name] - 1)
    for name in ('comprehensibility', 'confusion', 'frustration'):
        raw.design[f'kerwer_{name}', None] = ('Each reader rated one version of each of twelve abstracts. The sets '
                                             'of versions differ from reader to reader, so there are no lists '
                                             'and readers are split at random.')


def plaba(raw):
    from research.union_training.sources import observation, question_text

    materials = indexed(raw.jsonl('stage2/plaba/stimuli.jsonl'))
    trials = raw.jsonl('stage2/plaba/trials.jsonl')
    stops = {segment['id']: segment['end'] for row in materials.values() for segment in row['segments']}
    tags = sorted({tag for trial in trials if trial['target_segment_id'] is not None
                   for tag in (observation(trial, 'issue_tags') or [])})
    documents = defaultdict(set)
    for trial in trials:
        documents[trial['participant_id']].add(trial['stimulus_id'])
    group = {reader: '+'.join(sorted(items)) for reader, items in documents.items()}
    for trial in trials:
        reader, text = trial['participant_id'], materials[trial['stimulus_id']]['text']
        if trial['target_segment_id'] is not None:
            unit = point(text, stops[trial['target_segment_id']])
            for name in ('processing_ease', 'perceived_understanding'):
                value = observation(trial, name)
                if value is not None:
                    raw.add(f'plaba_{name}', unit, reader, value - 1, group[reader])
            issues = observation(trial, 'issue_tags')
            if issues is not None:
                chosen = np.zeros(1 << len(tags))
                chosen[sum(1 << tags.index(tag) for tag in set(issues))] = 1.0
                raw.add('plaba_issue_set', unit, reader, chosen, group[reader])
        elif trial['exposure']['task'] == 'document_rating':
            unit = point(text, trial['exposure']['visible_end'])
            for name in ('overall_processing_ease', 'overall_perceived_understanding'):
                value = observation(trial, name)
                if value is not None:
                    raw.add(f'plaba_{name}', unit, reader, value - 1, group[reader])
        else:
            unit = point(question_text(text, trial['task_context'], preserve_order=False))
            raw.add('plaba_open_book_accuracy', unit, reader, float(observation(trial, 'mcq_correct')), group[reader])
            for name in ('quiz_effort', 'quiz_confidence'):
                value = observation(trial, name)
                if value is not None:
                    raw.add(f'plaba_{name}', unit, reader, value - 1, group[reader])
    for key in list(raw.rows):
        if key[0].startswith('plaba_'):
            raw.design[key] = ('Readers are nested in documents: about three readers rated every sentence and '
                               'question of one document version. Readers are split within the set of documents '
                               'they rated, so each half holds one or two readers of a unit.')


def frick(raw):
    base = 'semantic-tracking/frick-consistency/prepared'
    text = {row['id']: row['text'] for row in raw.jsonl(f'{base}/stimuli.jsonl')}
    design = indexed(raw.jsonl(f'{base}/metadata.jsonl'))
    trials = raw.jsonl(f'{base}/outcomes.jsonl')
    seen = defaultdict(set)
    for trial in trials:
        seen[trial['reader_id']].add(trial['id'])
    group = lists(seen)
    for trial in trials:
        reader, document = trial['reader_id'], digest(text[trial['id']])
        stops = [segment['stop'] for segment in design[trial['id']]['sentences']]
        reported = False
        # The instructions prescribe K on the first sentence, so the path starts at the second.
        for stop, key, seconds in list(zip(stops, trial['keys'], trial['rt_seconds'], strict=True))[1:]:
            unit = document, stop
            if seconds > 0:
                raw.add('frick_log_keypress_seconds', unit, reader, math.log(seconds), group[reader])
            raw.add('frick_after_first_report' if reported else 'frick_first_report', unit, reader,
                    float(key == 'd'), group[reader])
            reported = reported or key == 'd'
    for name in ('frick_first_report', 'frick_after_first_report', 'frick_log_keypress_seconds'):
        raw.design[name, None] = ('Four lists; each reader read ten stories, one version each. Readers are '
                                  'split within lists.')


def yadav(raw):
    from ast import literal_eval

    base = 'yadav/raw'
    levels = {'a': ('Level 2', 'No'), 'b': ('Level 2', 'Yes'), 'c': ('Level 3', 'No'), 'd': ('Level 3', 'Yes')}
    for experiment, trials, stimuli, paced in (
            ('full_sentence', 'experiment1-slider.rda', 'experiment1-stimuli.txt', False),
            ('paced_words', 'experiment2-all-slider.rda', 'experiment2-stimuli.txt', True)):
        lookup = {}
        with raw.path(f'{base}/{stimuli}').open(encoding='utf-8-sig', newline='') as source:
            for row in csv.DictReader(source, delimiter='\t'):
                for language in ('Dutch', 'German'):
                    version = int(row['Item']), f"Level {row['Level']}", row['Paraphrase'].title()
                    lookup[language, *version] = row[language]
        table = RWorkspace.frames(raw.path(f'{base}/{trials}'))['dat.slider']
        part = table.get('Experiment', [''] * len(table['subj']))
        for i, condition in enumerate(table['condition']):
            if condition == 'F':
                continue
            language, level, paraphrase = table['Language'][i], table['Level'][i], table['Paraphrase'][i]
            original = lookup[language, int(table['item'][i]), level, paraphrase]
            shown = ' '.join(literal_eval(table['stimulus'][i])) if paced else table['stimulus'][i]
            if levels[condition] != (level, paraphrase) or shown.rstrip() != original.rstrip():
                raise ValueError('Yadav trial differs from the published stimulus')
            text = original.replace('_', ' ').rstrip() if paced else original.rstrip()
            reader = f"{language}|{part[i]}|{table['subj'][i]}"
            raw.add(f'yadav_{experiment}_difficulty', point(text), reader, (float(table['response'][i]) - 1) * 12.5,
                    f"{language}|{part[i]}|{table['list'][i]}")
        raw.design[f'yadav_{experiment}_difficulty', None] = (
            'Four lists within each language' + (' and sub-experiment' if paced else '') +
            '; each reader rated one version of each item. Readers are split within the released list number.')


def blott_2021(raw):
    base = 'reading-trace-source-audit/blott-holdout'
    text = {row['id']: row['text'] for row in raw.jsonl(f'{base}/model_input/stimuli.jsonl')}
    trials = raw.jsonl(f'{base}/scoring/human_trials.jsonl')
    seen = defaultdict(set)
    for trial in trials:
        seen[trial['reader_id']].add(trial['id'])
    group = lists(seen)
    for trial in trials:
        raw.add('blott_2021_sentence_end_sense', point(text[trial['id']]), trial['reader_id'],
                float(trial['coherent']), group[trial['reader_id']])
    raw.design['blott_2021_sentence_end_sense', None] = ('Four lists of 24 readers; each reader judged one version '
                                                        'of each sentence frame. Readers are split within lists.')


def blott_2023(raw):
    base = 'semantic-tracking/blott-ambiguity/prepared'
    text = {row['id']: row['text'] for row in raw.jsonl(f'{base}/stimuli.jsonl')}
    trials = raw.jsonl(f'{base}/outcomes.jsonl')
    seen = defaultdict(set)
    for trial in trials:
        seen[trial['reader_id']].add(trial['id'])
    group = lists(seen)
    for trial in trials:
        reader, unit = trial['reader_id'], point(text[trial['id']])
        raw.add('blott_2023_sentence_end_sense', unit, reader, float(trial['sense']), group[reader])
        if trial.get('rt_ms', 0) > 0:
            raw.add('blott_2023_sense_response_log_milliseconds', unit, reader, math.log(trial['rt_ms']), group[reader])
    for name in ('blott_2023_sentence_end_sense', 'blott_2023_sense_response_log_milliseconds'):
        raw.design[name, None] = ('Three groups of readers judged three separate sets of sentences, both versions '
                                  'of each frame. Readers are split within the set they judged.')


def rodger(raw):
    base = 'semantic-tracking/rodger-belief/prepared'
    text = {row['id']: row['text'] for row in raw.jsonl(f'{base}/stimuli.jsonl')}
    design = indexed(raw.jsonl(f'{base}/stimulus_metadata.jsonl'))
    before = {row['policy']: text[key] for key, row in design.items() if row['condition'] is None}
    for row in raw.jsonl(f'{base}/outcomes.jsonl'):
        unit = point(text[row['id']], len(before[row['policy']]))
        for endpoint in ('effectiveness', 'support'):
            prior, posterior = row[f'prior_{endpoint}'], row[f'posterior_{endpoint}']
            raw.add(f'rodger_paired_{endpoint}', unit, row['reader_id'], posterior, label=AFTER)
            raw.add(f'rodger_paired_{endpoint}', unit, row['reader_id'], posterior - prior, label=CHANGE)
    for endpoint in ('effectiveness', 'support'):
        for label in (AFTER, CHANGE):
            raw.design[f'rodger_paired_{endpoint}', label] = ('Each reader rated all six policies, each with one '
                                                              'evidence text. The sets of texts differ from '
                                                              'reader to reader, so there are no lists and '
                                                              'readers are split at random.')


def race(raw):
    base = 'stage6/race'
    run = 'stage6/race-runs/cogllm-stage6-race-20261120T181401Z-d6e92f78/local-outcomes/outcomes.jsonl'
    text = {row['id']: row['text'] for row in raw.jsonl(f'{base}/inputs.jsonl')}
    design = indexed(raw.jsonl(f'{base}/design.jsonl'))
    with raw.path('raw/onestop/qa.tsv').open(encoding='utf-8', newline='') as stream:
        table = csv.reader(stream, delimiter='\t', strict=True)
        header = next(table)
        released = {number: dict(zip(header, row)) for number, row in enumerate(table, start=1)}
    answers = []
    for row in raw.jsonl(run):
        source = released[int(row['id'].rsplit('-', 1)[1])]
        article, _, level = source['item_id'].split('_')
        if (source['source'] != 'RACE' or f'prolific-{source["submission_ind"]}' != row['reader_id']
                or f'{level.lower()}-{article}' != row['article_id']):
            raise ValueError('RACE answer does not match its released survey row')
        answers.append((source['item_id'], row['reader_id'], float(row['selected'] == row['correct']),
                        point(text[design[row['id']]['full_id']])))
    seen = defaultdict(set)
    for item, reader, _, _ in answers:
        seen[reader].add(item)
    for item, reader, correct, coordinate in answers:
        raw.add('race_answer_choice', item, reader, correct, '+'.join(sorted(seen[reader])), coordinate=coordinate)
    raw.regrouped['race_answer_choice', None] = (
        'Answers are grouped by the released item (article, question number and level), which ignores the random '
        'order of the four options. A packet row is one displayed order and mostly holds one answer.')
    raw.design['race_answer_choice', None] = ('About three readers answered the same two RACE items. Readers are '
                                              'split within the pair of items they answered.')


def onestop(raw):
    from research.union_training.sources import observation, question_text

    materials = indexed(raw.jsonl('stage2/onestop/stimuli.jsonl'))
    trials = raw.jsonl('stage2/onestop/trials.jsonl')
    seen = defaultdict(set)
    for trial in trials:
        seen[trial['participant_id']].add(trial['metadata']['item_id'])
    for trial in trials:
        reader = trial['participant_id']
        shown = question_text(materials[trial['stimulus_id']]['text'], trial['task_context'], preserve_order=True)
        raw.add('onestop_answer_choice', trial['metadata']['item_id'], reader, float(observation(trial, 'mcq_correct')),
                '+'.join(sorted(seen[reader])), coordinate=point(shown))
    raw.regrouped['onestop_answer_choice', None] = (
        'Answers are grouped by the released item (article, paragraph, question and level), which ignores the '
        'random order of the four options. A packet row is one displayed order and mostly holds one answer.')
    raw.design['onestop_answer_choice', None] = ('About three readers answered the same two OneStopQA items. '
                                                 'Readers are split within the pair of items they answered.')


def turkish_comparison(raw):
    base = 'turkish-v5/assay-v1'
    text = {row['id']: row['text'] for row in raw.jsonl(f'{base}/model_input/stimuli.jsonl')}
    for part in ('fit', 'test'):
        design = indexed(raw.jsonl(f'{base}/{part}.jsonl'))
        for row in raw.jsonl(f'{base}/{part}-truth.jsonl'):
            if not row['quality_retained']:
                continue
            first = text[design[row['id']]['earlier_id']]
            shown = first + '\n\n' + text[design[row['id']]['later_id']]
            raw.add('turkish_sentence_comparison', point(shown, len(first)), row['reader_id'],
                    float(row['earlier_easier']))
    raw.regrouped['turkish_sentence_comparison', None] = (
        'Judgments are grouped by sentence pair. Every repeat of a pair shows the two sentences in the same '
        'order, so the score (first sentence judged easier) keeps its meaning. A packet row is one judgment.')
    raw.design['turkish_sentence_comparison', None] = ('Each reader compared one or two pairs; no lists, so readers '
                                                       'are split at random.')


def turkish_comprehension(raw):
    with raw.path('turkish-v5/source/2_soru_yanitlari-11.csv').open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            shown = row['Cumle_Metni'] + '\n\n' + row['Soru_Metni']
            raw.add('turkish_comprehension_correct', point(shown), row['Katilimci_ID'],
                    float(row['Dogru_Sik_Mi'] == 'Doğru'))
    raw.design['turkish_comprehension_correct', None] = ('Each reader answered questions on a few sentences of their '
                                                         'own task; no lists, so readers are split at random.')


def student_annotations(raw):
    base = 'studentannotations/guide-v1'
    text = {row['id']: row['text'] for row in raw.jsonl(f'{base}/model_input/stimuli.jsonl')}
    grade = {row['trial']: row['grade'] for row in raw.jsonl(f'{base}/local/outcomes.jsonl')}
    for row in raw.jsonl(f'{base}/local/trial-design.jsonl'):
        raw.add('studentannotations_comprehension_difficulty', point(text[row['id']]), row['reader'],
                grade[row['trial']] - 1)
    raw.design['studentannotations_comprehension_difficulty', None] = (
        'Each student rated their own set of sentences and most sentences have one or two ratings; no lists, '
        'so readers are split at random.')


def oliver(raw):
    base = 'semantic-tracking/oliver-retrieval/prepared'
    text = {row['id']: row['text'] for row in raw.jsonl(f'{base}/stimuli.jsonl')}
    layout = indexed(raw.jsonl(f'{base}/layout.jsonl'))
    states = ('know', 'dont_know', 'tot')
    paths = [(state, delay, confirmed) for state in states
             for delay in ((None,) if state == 'know' else (False, True)) for confirmed in (False, True)]
    trials = [trial for trial in raw.jsonl(f'{base}/outcomes.jsonl')
              if trial['first']['id'] is not None and trial['second']['id'] is not None]
    seen = defaultdict(set)
    for trial in trials:
        seen[trial['reader_id']].add(trial['first']['id'])
    group = lists(seen)

    def one_hot(index, size):
        out = np.zeros(size)
        out[index] = 1.0
        return out

    for trial in trials:
        reader, first = trial['reader_id'], trial['first']
        unit = point(text[first['id']], layout[first['id']]['definition_stop'])
        path = paths.index((first['state'], first['recall_signaled_before_reveal'], first['same_target_confirmed']))
        raw.add('oliver_retrieval_protocol_path', unit, reader, one_hot(path, len(paths)), group[reader])
        for phase in ('first', 'second'):
            row = trial[phase]
            unit = point(text[row['id']], layout[row['id']]['definition_stop'])
            if phase == 'second':
                raw.add('oliver_retest_initial_state', unit, reader, one_hot(states.index(row['state']), 3),
                        group[reader])
                raw.add('oliver_retest_target_confirmation', unit, reader, float(row['same_target_confirmed']),
                        group[reader])
            for field in ('definition_rt', 'confirmation_rt', 'delay_rt'):
                time = row.get(field)
                if time is not None and time > 0:
                    raw.add(f'oliver_{phase}_{field}_log_milliseconds', unit, reader, math.log(time), group[reader])
    for key in list(raw.rows):
        if key[0].startswith('oliver_'):
            raw.design[key] = ('Four lists of 13 readers; every reader saw all 43 words, in one of two definition '
                               'versions. Readers are split within lists.')


def czech(raw):
    base = 'semantic-tracking/czech-garden-path/prepared'
    text = {row['id']: row['text'] for row in raw.jsonl(f'{base}/stimuli.jsonl')}
    trials = raw.jsonl(f'{base}/outcomes.jsonl')
    labels = ('no', 'yes', 'unsure')
    seen = defaultdict(set)
    for trial in trials:
        seen[trial['reader']].add(trial['id'])
    group = lists(seen)
    for trial in trials:
        if trial['response'] == 'missing':
            continue
        answer = np.zeros(3)
        answer[labels.index(trial['response'])] = 1.0
        raw.add(f"czech_exp{trial['experiment']}_{trial['question']}", point(text[trial['id']]), trial['reader'],
                answer, group[trial['reader']])
    for key in list(raw.rows):
        if key[0].startswith('czech_'):
            raw.design[key] = ('Four lists per experiment; each reader read one version of each sentence and '
                               'got one of three question types per sentence. Readers are split within lists.')


def currie(raw):
    base = 'semantic-tracking/larrc-consistency/prepared'
    text = {row['id']: row['text'] for row in raw.jsonl(f'{base}/stimuli.jsonl')}
    trials = raw.jsonl(f'{base}/outcomes.jsonl')
    seen = defaultdict(set)
    for trial in trials:
        seen[trial['reader']].add(trial['id'])
    group = lists(seen)
    for trial in trials:
        raw.add('currie_end_coherence_report', point(text[trial['id']]), trial['reader'], float(trial['report']),
                group[trial['reader']])
    raw.design['currie_end_coherence_report', None] = ('Two lists; each reader read one version of each of 24 '
                                                      'texts. Readers are split within lists.')


def zhan(raw):
    from research.union_training.sources import observation

    text = {row['id']: row['text'] for row in raw.jsonl('stage2/zhan/stimuli.jsonl')}
    trials = raw.jsonl('stage2/zhan/trials.jsonl')
    forms = ('name', 'overtPro', 'nullPro')
    seen = defaultdict(set)
    for trial in trials:
        seen[trial['participant_id']].add(trial['stimulus_id'])
    group = lists(seen)
    for trial in trials:
        reader = trial['participant_id']
        unit = point(text[trial['stimulus_id']], trial['exposure']['visible_end'])
        raw.add('zhan_remention', unit, reader, float(observation(trial, 'reMention') == 'np2'), group[reader])
        form = observation(trial, 'referenceForm')
        if form is not None:
            chosen = np.zeros(3)
            chosen[forms.index(form)] = 1.0
            raw.add('zhan_reference_form', unit, reader, chosen, group[reader])
    for name in ('zhan_remention', 'zhan_reference_form'):
        raw.design[name, None] = ('Two lists; each reader continued one prompt type of each of 36 items. Readers '
                                  'are split within lists.')


def context_readback(raw):
    from urllib.parse import unquote

    from research.semantic_tracking.context_readback_prepare import design, first_backward, read_regions

    base = 'semantic-tracking/context-6uv37-source'
    regions = read_regions(raw.path(f'{base}/alt_stim.txt'))
    texts, targets = design(regions)
    table = RWorkspace.frames(raw.path(f'{base}/fixations.Rda'))['rl']
    trials = defaultdict(list)
    for i in range(len(table['subj'])):
        trials[table['subj'][i], int(table['item'][i])].append(i)
    seen = defaultdict(set)
    for (reader, item), members in trials.items():
        seen[reader].add((item, table['condition'][members[0]]))
    group = lists(seen)
    for (reader, item), members in trials.items():
        members.sort(key=lambda i: table['fixno'][i])
        condition = table['condition'][members[0]]
        displays, stimulus = regions[item, condition], texts[item, condition]
        positions = [int(table['no'][i]) for i in members]
        directions = [int(table['dir'][i]) for i in members]
        for i, position in zip(members, positions):
            wording = unquote(table['text'][i], errors='strict')
            if item == 24 and position == 1:
                wording = wording.replace('cafÃ©', 'café')
            if wording != displays[position - 1]:
                raise ValueError('A context readback event differs from its stimulus')
        for position, backward in first_backward(positions, directions):
            stop = stimulus['stops'][position - 1]
            if (stimulus['id'], stop) in targets:
                raw.add('context_first_readback', point(stimulus['text'], stop), reader, float(backward), group[reader])
    raw.design['context_first_readback', None] = ('Six lists; each reader read one version of each of 36 items. '
                                                  'Readers are split within lists.')


def first_readback(raw):
    text = {row['id']: row['text'] for row in raw.jsonl('semantic-tracking/first-readback-v1/stimuli.jsonl')}
    english = raw.jsonl('core-features/readback/outcomes.jsonl')
    german = [row for row in raw.jsonl('semantic-tracking/reanalysis/outcomes.jsonl') if row['initial_risk'] is True]
    judged = raw.jsonl('core-features/readback/trials.jsonl')
    seen = defaultdict(set)
    for row in (*english, *german, *judged):
        seen[row['reader_id']].add(row['id'])
    group = lists(seen)
    # English: a trial stays at risk until, and including, its first backward keypress.
    closed = set()
    for row in english:
        if row['trial_id'] in closed:
            continue
        raw.add('first_readback_risk', point(text[row['id']], row['stop']), row['reader_id'], float(row['readback']),
                group[row['reader_id']])
        if row['readback']:
            closed.add(row['trial_id'])
    for row in german:
        raw.add('first_readback_risk', point(text[row['id']], row['stop']), row['reader_id'], float(row['readback']),
                group[row['reader_id']])
    for row in judged:
        if row['acceptable'] is not None:
            raw.add('first_readback_end_acceptability', point(text[row['id']]), row['reader_id'],
                    float(row['acceptable']), group[row['reader_id']])
    stimuli, events = 'semantic-tracking/first-readback-v1/stimuli.jsonl', 'core-features/readback/outcomes.jsonl'
    raw.files['first_readback_risk', None] = [stimuli, events, 'semantic-tracking/reanalysis/outcomes.jsonl']
    raw.files['first_readback_end_acceptability', None] = [stimuli, 'core-features/readback/trials.jsonl']
    raw.design['first_readback_risk', None] = ('An English study with two lists and a German study with four; '
                                               'each reader read one version of each item. Readers are split '
                                               'within lists.')
    raw.design['first_readback_end_acceptability', None] = ('English study only, two lists; each reader read one '
                                                            'version of each item. Readers are split within lists.')


def qiao(raw):
    base = 'semantic-tracking/qiao-evidence/prepared-v2'
    text = {row['id']: row['text'] for row in raw.jsonl(f'{base}/stimuli.jsonl')}
    accepted = {'verified_published_evidence_tag', 'inferred_from_published_design'}
    fields = ('guilt_rating', 'confidence', 'evidence_likelihood_if_not_guilty', 'evidence_likelihood_if_guilty')
    for row in raw.jsonl(f'{base}/outcomes.jsonl'):
        if row['alignment'] not in accepted:
            continue
        unit = point(text[row['id']], row['stop'])
        for field in fields:
            raw.add(f'qiao_{field}', unit, row['reader_id'], row[field], row['id'])
        if row['final_stage']:
            raw.add('qiao_final_verdict', unit, row['reader_id'], float(row['verdict'] == 'guilty'), row['id'])
    for field in fields:
        raw.design[f'qiao_{field}', None] = ('Each reader saw one of six presentations of the same case and rated at '
                                             'its stops, so units of one presentation share all their readers. '
                                             'Readers are split within presentations.')
    raw.design['qiao_final_verdict', None] = ('Only two units (one per study) carry a final verdict, so no '
                                              'correlation across units can be computed.')


def onestop_rereading(raw):
    """Stream the two released eye-tracking archives (about 2.5 GB each when unpacked) to recover reader keys."""
    from research.stage6 import onestop_rereading_audit as audit
    from research.stage6.onestop_rereading_prepare import article_source, article_text, by_instance, expected_paragraphs

    base = 'onestop-rereading/raw'
    first = audit.trials(raw.path(f'{base}/ia_Paragraph_ordinary.csv.zip'), False)
    repeated = audit.trials(raw.path(f'{base}/ia_Paragraph_repeated.csv.zip'), True)
    beginning, reread = by_instance(first), by_instance(repeated)
    expected = expected_paragraphs(first, repeated)
    complete = {}
    for key, paragraphs in reread.items():
        before = article_source(beginning.get(key, {}), expected[key[1:]])
        if before is not None and before == article_source(paragraphs, expected[key[1:]]):
            complete[key] = article_text(before)
    matched, _ = audit.pairs(first, repeated)
    for before, after in matched:
        key = before.reader, before.batch, before.article
        if key not in complete:
            continue
        text, stops = complete[key]
        unit = point(text, stops[before.paragraph])
        raw.add('onestop_rereading_first_read_correct', unit, before.reader, float(before.correct))
        raw.add('onestop_rereading_reread_correct', unit, before.reader, float(after.correct))
    for name in ('onestop_rereading_first_read_correct', 'onestop_rereading_reread_correct'):
        raw.design[name, None] = ('Each reader reread two articles and answered one question per paragraph. A '
                                  'unit is one paragraph of one released article text. No lists, so readers are '
                                  'split at random.')


LOADERS = (kerwer, plaba, frick, yadav, blott_2021, blott_2023, rodger, race, onestop, turkish_comparison,
           turkish_comprehension, student_annotations, oliver, czech, currie, zhan, context_readback,
           first_readback, qiao)


# ---------------------------------------------------------------------------------------------------------
# Estimation
# ---------------------------------------------------------------------------------------------------------

def encode(values):
    lookup = {}
    return np.asarray([lookup.setdefault(value, len(lookup)) for value in values]), len(lookup)


def split_half(unit, reader, group, score, splits, rng):
    """Split readers within groups `splits` times; return the reliability of the full-sample unit means.

    `unit` and `reader` index each response; `group` holds one group index per reader; `score` is
    responses x dimensions.  With several dimensions (unordered categories) each is centred on its own and
    the products are summed, as in the scoring rule of protocol.md.

    Three estimates come from the same splits.
      split_half_reliability      2r/(1+r) with r the plain correlation over units.  It assumes that both
                                  halves hold the same number of readers of a unit.
      covariance_reliability      covariance between the halves' unit means over the variance of the
                                  full-sample unit means.  Equal to the first for even halves, and close to
                                  the truth when the halves are uneven.
      reader_weighted_split_half  2r/(1+r) with units weighted by their number of readers, which is the
                                  weighting inside the packet formula.  Reported as a diagnostic.
    """
    units, readers, groups = int(unit.max()) + 1, len(group), int(group.max()) + 1
    start = np.concatenate(([0], np.cumsum(np.bincount(group, minlength=groups))[:-1]))
    dims = range(score.shape[1])
    total = np.bincount(unit, minlength=units)
    full = [np.bincount(unit, weights=score[:, d], minlength=units) / np.maximum(total, 1) for d in dims]
    values, ratios, weighted, used, halves = [], [], [], [], []
    for _ in range(splits):
        # Random order within each group, then alternate halves from a random start.
        order = np.lexsort((rng.random(readers), group))
        rank = np.arange(readers) - start[group[order]]
        half = np.empty(readers, dtype=int)
        half[order] = (rank + rng.integers(0, 2, groups)[group[order]]) % 2
        side = half[reader] == 1
        count = np.bincount(unit[side], minlength=units)
        both = (count > 0) & (count < total)
        if both.sum() < 3:
            continue
        weight = total[both] / total[both].sum()
        plain, heavy, whole = np.zeros(3), np.zeros(3), 0.0      # cross product and the two sums of squares
        for d in dims:
            b = np.bincount(unit[side], weights=score[side, d], minlength=units)
            a = (full[d] * total - b)[both] / (total - count)[both]
            b = b[both] / count[both]
            f = full[d][both] - full[d][both].mean()
            whole += f @ f
            x, y = a - a.mean(), b - b.mean()
            plain += x @ y, x @ x, y @ y
            x, y = a - weight @ a, b - weight @ b
            heavy += weight @ (x * y), weight @ (x * x), weight @ (y * y)
        if min(plain[1], plain[2], heavy[1], heavy[2]) <= 0:
            continue
        r, r_heavy = plain[0] / math.sqrt(plain[1] * plain[2]), heavy[0] / math.sqrt(heavy[1] * heavy[2])
        if min(r, r_heavy) <= -1:
            continue
        halves.append(r)
        values.append(2 * r / (1 + r))
        ratios.append(plain[0] / whole)
        weighted.append(2 * r_heavy / (1 + r_heavy))
        used.append(int(both.sum()))
    if len(values) < splits // 2:
        return None
    return {'split_half_reliability': float(np.mean(values)),
            'split_half_interval': [float(x) for x in np.percentile(values, [2.5, 97.5])],
            'covariance_reliability': float(np.mean(ratios)),
            'covariance_reliability_interval': [float(x) for x in np.percentile(ratios, [2.5, 97.5])],
            'reader_weighted_split_half': float(np.mean(weighted)),
            'half_correlation': float(np.mean(halves)), 'units_in_both_halves': float(np.mean(used)),
            'valid_splits': len(values)}


def reader_offset_share(unit, reader, score):
    """Share of the spread between readers of the same unit that is a stable offset of the reader.

    The responses are centred on their unit mean, then split by a one-way layout over readers.  A high
    share means that a reader who is above the others on one unit tends to be above them on every unit.
    """
    units, readers = int(unit.max()) + 1, int(reader.max()) + 1
    n_unit, n_reader = np.bincount(unit, minlength=units), np.bincount(reader, minlength=readers)
    total = len(unit)
    if total <= readers or readers < 2:
        return None
    between = within = 0.0
    for d in range(score.shape[1]):
        residual = score[:, d] - (np.bincount(unit, weights=score[:, d], minlength=units) / n_unit)[unit]
        mean = np.bincount(reader, weights=residual, minlength=readers) / n_reader
        between += float(n_reader @ mean ** 2)
        within += float(((residual - mean[reader]) ** 2).sum())
    noise = within / (total - readers)
    offset = (between / (readers - 1) - noise) / ((total - (n_reader ** 2).sum() / total) / (readers - 1))
    offset = max(offset, 0.0)
    return float(offset / (offset + noise)) if offset + noise > 0 else None


def packet_units(task, rows):
    """Coordinate of every unit of `build_units`, in the same order, together with the units themselves."""
    kind = task['likelihood']
    if kind == 'paired_gaussian':
        keys, seen = [], set()
        for row in rows:
            mark = row['family'], json.dumps(row['coordinates'])
            if mark not in seen:
                seen.add(mark)
                keys.append(tuple(row['coordinates'][0]))
    elif kind == 'first_event':
        keys = []
        for row in rows:
            counts = np.asarray(row['outcome'], float)
            at_risk = counts[::-1].cumsum()[::-1]
            keys += [tuple(row['coordinates'][stop]) for stop in range(len(counts) - 1) if at_risk[stop] > 0]
    else:
        keys = [tuple(row['coordinates'][0]) for row in rows]
    return keys, build_units(task, rows)


def equal_weight(units):
    """Reader-blind reliability with every unit weighted equally.

    `agreement.py` measures the spread between units with each unit weighted by its number of readers and
    then averages the noise of the unit means over units equally.  Here both use equal weights: the plain
    variance of the unit means, minus the pooled spread between readers times mean(1/n).  This is the
    weighting of a correlation over units, which is how a forecast is scored and what a split-half measures.
    """
    n, mean, var = units.n, units.mean, units.var
    if len(n) < 3 or (n - 1).sum() <= 0:
        return None
    spread = float(mean.var(axis=0, ddof=1).sum())
    noise = float((n[:, None] * var).sum() / (n - 1).sum() * np.mean(1 / n))
    return max(spread - noise, 0.0) / spread if spread > 0 else None


def measure(raw, tasks, agreement, splits, seed):
    records = []
    for task in tasks:
        name = task['name']
        rows = read_jsonl(PACKET / task['file'])
        keys, built = packet_units(task, rows)
        family_of = {tuple(coordinate): row['family'] for row in rows for coordinate in row['coordinates']}
        for label, units in built.items():
            published = agreement[name, label]
            keyed = (name, label if (name, label) in raw.rows else None)
            record = {'endpoint': name, 'source': task['source'], 'score': label, 'primary': published['primary']}
            if keyed not in raw.rows:
                records.append({**record, 'status': 'not covered', 'raw_files': [], 'units': None, 'readers': None,
                                'split_half_reliability': None, 'split_half_interval': None,
                                'packet_reliability': published['reliability'], 'difference': None, 'flag': False,
                                'note': NO_READER_KEY.get(name, 'Not covered in this run.')})
                continue
            regrouped = keyed in raw.regrouped
            packet = dict(zip(keys, zip(units.n.tolist(), units.mean.tolist())))
            # Keep the responses whose unit is in the packet; the packet leaves out a few materials.
            kept = [row for row in raw.rows[keyed] if (row[4] in family_of if regrouped else row[0] in packet)]
            names = list(dict.fromkeys(row[0] for row in kept))
            unit, n_units = encode([row[0] for row in kept])
            reader, n_readers = encode([row[1] for row in kept])
            group_of = {}
            for row in kept:
                group_of.setdefault(row[1], row[2])
            group, n_groups = encode(list(group_of.values()))
            score = np.asarray([np.atleast_1d(np.asarray(row[3], float)) for row in kept])
            dims = range(score.shape[1])
            count = np.bincount(unit, minlength=n_units).astype(float)
            mean = np.stack([np.bincount(unit, weights=score[:, d], minlength=n_units) / count for d in dims], axis=1)
            square = np.stack([np.bincount(unit, weights=score[:, d] ** 2, minlength=n_units) / count for d in dims],
                              axis=1)
            coordinate = {}
            for row in kept:
                coordinate.setdefault(row[0], row[4])
            rebuilt = Units(np.asarray([family_of[coordinate[key]] for key in names]), count, mean,
                            np.maximum(square - mean ** 2, 0.0))
            record.update(
                status='regrouped units' if regrouped else 'same units as the packet',
                raw_files=[f'.cache/cogllm/{path}' for path in raw.files[keyed]],
                units=n_units, readers=n_readers, responses=len(kept),
                readers_per_unit=float(np.median(count)), readers_per_unit_range=[int(count.min()), int(count.max())],
                units_with_several_readers=int((count >= 2).sum()),
                raw_responses_outside_packet=len(raw.rows[keyed]) - len(kept),
                packet_units=published['units'],
                units_matching_packet=None if regrouped else int(sum(
                    packet[key][0] == n and np.allclose(packet[key][1], m, atol=1e-9)
                    for key, n, m in zip(names, count.tolist(), mean.tolist()))),
                design=raw.design.get(keyed, ''), split_groups=n_groups if n_groups > 1 else 0, splits=splits)
            halves = split_half(unit, reader, group, score, splits, np.random.default_rng([seed, len(records)]))
            record.update(halves or {'split_half_reliability': None, 'split_half_interval': None,
                                     'covariance_reliability': None, 'reader_weighted_split_half': None})
            # Reader-blind estimates from the count, mean and variance of the same units.
            several = (count >= 2).sum() >= 3
            formula = analyse(rebuilt, seed=seed) if several else {}
            record.update(
                packet_reliability=published['reliability'], packet_agreement=published['agreement'],
                packet_formula_reliability=formula.get('reliability'),
                packet_formula_interval=formula.get('reliability_interval'),
                packet_formula_agreement=formula.get('agreement'),
                equal_weight_reliability=equal_weight(rebuilt) if several else None,
                reader_offset_share=reader_offset_share(unit, reader, score),
                count_mean_correlation=(float(np.corrcoef(count, mean[:, 0])[0, 1]) if score.shape[1] == 1
                                        and n_units >= 3 and count.std() > 0 and mean[:, 0].std() > 0 else None))
            if halves and published['reliability'] is not None:
                record['difference'] = halves['split_half_reliability'] - published['reliability']
                record['flag'] = bool(abs(record['difference']) > FLAG)
            else:
                record['difference'], record['flag'] = None, False
            record['note'] = explain(record, raw.regrouped.get(keyed))
            records.append(record)
    return records


def explain(record, regrouping):
    """A short note on what was measured and why the two estimates agree or differ."""
    parts = [regrouping] if regrouping else []
    if record['raw_responses_outside_packet']:
        parts.append(f"{record['raw_responses_outside_packet']} raw responses belong to materials that the packet "
                     f"leaves out and are not used.")
    split, packet = record['split_half_reliability'], record['packet_reliability']
    equal = record['equal_weight_reliability']
    share, formula, units = record['reader_offset_share'], record['packet_formula_reliability'], record['units']
    if split is None:
        parts.append(f'Only {units} units, so no correlation across units can be computed.' if units < 3 else
                     'Too few units have a reader in both halves, so there is no split-half estimate.')
        return ' '.join(parts)
    if record['units_in_both_halves'] < 0.9 * units:
        parts.append(f"Only units with a reader in each half enter a split: on average "
                     f"{record['units_in_both_halves']:.0f} of {units}, so the split-half value describes the units "
                     f"with several readers.")
    if abs(record['covariance_reliability'] - split) > 0.03:
        parts.append((f"Units have few readers, so the two halves of a unit are often uneven, which pulls the "
                      f"Spearman-Brown value down; the covariance form" if record['readers_per_unit'] < 10 else
                      'The covariance form, which does not assume even halves,')
                     + f" gives {record['covariance_reliability']:.2f}.")
    if packet is None:
        parts.append('The packet has no estimate for this endpoint.' if formula is None else
                     f'The packet has no estimate for this endpoint. Over all {units} regrouped units the '
                     f'reader-blind packet formula gives {formula:.2f}.')
        return ' '.join(parts)
    weighting = equal is not None and abs(split - equal) <= 0.05 < abs(equal - packet)
    inside = record['split_half_interval'][0] <= packet <= record['split_half_interval'][1]
    if not record['flag']:
        parts.append('Split-half and the packet value agree within 0.10.')
    elif inside:
        parts.append('The packet value lies inside the range of the random splits, so the gap is within the '
                     'noise of the split.')
    if weighting and not inside:
        low, high = record['readers_per_unit_range']
        link = record['count_mean_correlation']
        parts.append(
            ('The gap comes' if record['flag'] else f"The remaining gap of {record['difference']:+.2f} comes") +
            f' from unequal readers per unit, not from reader identity. Readers per unit range from {low} to {high}'
            + (f' and correlate {link:.2f} with the unit mean' if link is not None else '') +
            f'. The packet formula weights units by their readers when it measures the spread between units, '
            f'which shrinks that spread here. With every unit weighted equally, as in a correlation over '
            f"units, the reader-blind estimate is {equal:.2f}; a split-half that weights units by their readers "
            f"gives {record['reader_weighted_split_half']:.2f}. Stable reader offsets are "
            + (f'{share:.0%}' if share is not None else 'not measurable') + ' of the spread between readers.')
    elif record['flag'] and not inside:
        parts.append(f'Split-half is higher. The same readers respond to many units and {share:.0%} of the spread '
                     f'between readers of a unit is a stable offset of the reader, which the packet formula '
                     f'counts as noise in every unit mean.'
                     if record['difference'] > 0 and share is not None and share >= 0.05 else
                     'The gap is not explained by reader offsets or by unequal readers per unit.')
    return ' '.join(parts)


def run(splits=SPLITS, seed=SEED, rereading=True, out=OUT):
    raw = Raw(CACHE)
    for loader in LOADERS + ((onestop_rereading,) if rereading else ()):
        raw.load(loader)
    tasks = json.loads((PACKET / 'index.json').read_text(encoding='utf-8'))['tasks']
    agreement = {(row['endpoint'], row['score']): row
                 for row in json.loads(AGREEMENT.read_text(encoding='utf-8'))}
    records = measure(raw, tasks, agreement, splits, seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(clean(records), indent=1, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    return records


def show(value, digits=2):
    return '–' if value is None or value != value else f'{value:.{digits}f}'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--splits', type=int, default=SPLITS)
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--skip-rereading', action='store_true',
                        help='skip the two OneStop rereading archives (about 2.5 GB each when unpacked)')
    options = parser.parse_args()
    for record in run(options.splits, options.seed, not options.skip_rereading, options.out):
        if record['status'] == 'not covered':
            print(f"{record['endpoint'][:46]:46s} not covered")
            continue
        interval = record['split_half_interval'] or (None, None)
        print(f"{record['endpoint'][:46]:46s} {record['score'][:12]:12s} units {record['units']:5d} "
              f"readers {record['readers']:5d} split-half {show(record['split_half_reliability'])} "
              f"[{show(interval[0])}, {show(interval[1])}] covariance form {show(record['covariance_reliability'])} "
              f"packet {show(record['packet_reliability'])} equal weight {show(record['equal_weight_reliability'])} "
              f"difference {show(record['difference'])}{' FLAG' if record['flag'] else ''}")
