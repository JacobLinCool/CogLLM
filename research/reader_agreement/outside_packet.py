"""Measure reader agreement for catalogued sources that the training packet does not hold.

`agreement.py` reads the prepared packet.  This script reads the local files of nine other sources listed in
`research/union_training/source-catalog.json`, forms the same kind of units, applies the score rules of
protocol.md and calls the same estimator, so the values can be read beside those of the packet.

    unit     a text position, item or text version together with the readers who responded to it
    family   the material that is resampled as a whole: a text, an item, or a set of texts
    score    0/1 for a correct or chosen answer, the level index of an ordered rating, the value of a
             continuous response, and the natural log of a positive time (the packet also stores log times)

Every response type estimated here comes with reader keys, so each record also carries the split-half
reliability of `reader_keyed.py`: readers are split into two random halves, within lists where the design
has lists.  A record marked `primary: false` repeats a response type with other units or fewer readers, to
show how much that choice matters.

A response type is not estimated when its units hold one response, when a count is released without the
number of readers behind it, or when the files do not say what a column covers.  Such a record carries
`estimated: false` and the reason.  Two more records of that kind list eye-movement measures that this run
leaves out because they repeat measures already estimated.

    python3 -m research.reader_agreement.outside_packet
"""

import argparse
from collections import Counter, defaultdict
import csv
import io
import json
import math
from pathlib import Path
import re
from xml.etree import ElementTree
import zipfile

import numpy as np

from research.reader_agreement.agreement import Units, analyse, clean, estimable, read_jsonl, tier
from research.reader_agreement.reader_keyed import encode, lists, reader_offset_share, split_half


DRAWS = 2000
SPLITS = 1000
SEED = 20261127
FLAG = 0.10
CACHE = Path('.cache/cogllm')
CATALOG = Path('research/union_training/source-catalog.json')
AGREEMENT = Path('research/results/reader-agreement/agreement.json')
OUT = Path('research/results/reader-agreement/outside-packet.json')

CORRECT = '1 when the answer is correct, otherwise 0'
FIRST = '1 when a reader who has not yet answered correctly gives the first correct answer here, otherwise 0'
LOG_TIME = ('natural log of the time in milliseconds; a time of zero is left out. The packet stores times the '
            'same way, and a change of time unit only shifts the log, which leaves both quantities unchanged')
RANDOM = 'no lists, so readers are split at random.'


class Raw:
    """Collect one row per raw response: unit, material family, reader, the reader's group, and the score."""

    def __init__(self, cache):
        self.cache, self.source = cache, None
        self.rows = defaultdict(list)       # response type -> responses
        self.about = {}                     # response type -> description, or the reason it is not estimated
        self.files = defaultdict(list)

    def path(self, relative):
        if relative not in self.files[self.source]:
            self.files[self.source].append(relative)
        return self.cache / relative

    def jsonl(self, relative):
        return read_jsonl(self.path(relative))

    def table(self, relative, delimiter=','):
        with self.path(relative).open(encoding='utf-8-sig', newline='') as stream:
            return list(csv.DictReader(stream, delimiter=delimiter))

    def add(self, name, unit, family, reader, score, group=''):
        self.rows[name].append((unit, family, reader, group, float(score)))

    def describe(self, name, description, score, unit, family, design, note='', variant_of=None, packet=None):
        self.about[name] = {'source': self.source, 'description': description, 'score_rule': score, 'unit': unit,
                            'family': family, 'design': design, 'note': note, 'variant_of': variant_of,
                            'packet': packet}

    def skip(self, name, description, reason):
        self.about[name] = {'source': self.source, 'description': description, 'reason': reason}


# ---------------------------------------------------------------------------------------------------------
# One loader per source.  Each follows the source note named in the catalog and keeps the reader key.
# ---------------------------------------------------------------------------------------------------------

def beukers(raw):
    """Beukers et al. 2024: readers learn two cafe stories, then choose which of two events comes next."""
    opening = ' wants to go out today.'
    text = {row['id']: row['text'] for row in raw.jsonl('beukers/assay-v1/model_input/stimuli.jsonl')}

    def wording(key):
        """The story so far with the invented name taken out; stories with the same wording form a family."""
        first = text[key].split('\n')[0]
        if not first.endswith(opening):
            raise ValueError('A Beukers story does not start with the opening sentence')
        return text[key].replace(first[:-len(opening)], '{name}')

    answers, label = [], {}
    for part in ('fit', 'test'):
        design = {row['id']: row for row in raw.jsonl(f'beukers/assay-v1/{part}.jsonl')}
        for row in raw.jsonl(f'beukers/assay-v1/{part}-truth.jsonl'):
            shown = design[row['id']]
            if label.setdefault(wording(shown['article_id']), row['family']) != row['family']:
                raise ValueError('One Beukers wording carries two template names')
            answers.append((shown, row['reader_id'], row['curriculum'], row['response_node'] == row['correct_node']))
    truth = {row['id']: row for row in raw.jsonl('beukers/inserted-assay-v1/test-truth.jsonl')}
    for shown in raw.jsonl('beukers/inserted-assay-v1/test.jsonl'):
        chosen = truth[shown['id']]
        answers.append((shown, shown['reader_id'], f"inserted {shown['arm']}",
                        chosen['response_side'] == chosen['correct_side']))
    repeats = Counter()
    for shown, reader, schedule, correct in answers:
        family = label[wording(shown['article_id'])]
        version = shown['article_id'], *sorted((shown['left_id'], shown['right_id']))
        repeats[reader, version] += 1
        raw.add('beukers_next_event_correct', version, family, reader, correct, schedule)
        raw.add('beukers_next_event_correct_by_schedule', (*version, schedule), family, reader, correct, schedule)
        raw.add('beukers_next_event_correct_by_wording_and_schedule', (family, schedule), family, reader, correct,
                schedule)
    again = sum(count - 1 for count in repeats.values())
    description = 'Chose the correct next event of a short cafe story from two offered sentences'
    family = 'The shared wording of the story so far (cafe and earlier events), with the invented name taken out'
    design = ('Five groups of readers practised the two cafe stories in different orders (blocked, interleaved, '
              'and three schedules that mix the two) before the probes. Readers are split within their practice '
              'schedule.')
    raw.describe(
        'beukers_next_event_correct', description, CORRECT,
        'One displayed version: the story so far with its invented name, and the two offered sentences in '
        'either left-right order. Readers of all practice schedules are pooled', family, design,
        f'The invented name differs from probe to probe, so one exact text was seen by few readers. {again} '
        f'responses are a second or third answer of the same reader to the same text and count as separate '
        f'responses. The reader\'s practice schedule strongly changes the answer and is ignored here.')
    raw.describe(
        'beukers_next_event_correct_by_schedule', description, CORRECT,
        'One displayed version together with the practice schedule of its readers', family, design,
        'The reading for a model that is told the reader\'s practice schedule.',
        variant_of='beukers_next_event_correct')
    raw.describe(
        'beukers_next_event_correct_by_wording_and_schedule', description, CORRECT,
        'All texts with the same wording, whatever the invented name, together with the practice schedule of '
        'their readers', family, design,
        'A coarser unit than one text: a forecast would have to be averaged over the invented names. It shows '
        'how reliable the group means are once the names are pooled.', variant_of='beukers_next_event_correct')


def core_vocabulary(raw):
    """Wang et al.: readers guess a masked word from sentences; the sentence shown to a reader is not released."""
    base = 'semantic-tracking/core-vocabulary/raw'
    wrong = 0
    for row in raw.table(f'{base}/data_trials.csv'):
        reader, target = row['subject'], row['target']
        wrong += row['exp'] == '2' and row['correct'] == '0'
        if row['exp'] == '1' and row['stim_set'] == 'Original':
            last, correct = int(row['guesses']), row['correct'] == '1'
            for exposure in range(1, last + 1):
                raw.add('core_vocabulary_first_correct', (target, exposure), target, f'e1-{reader}',
                        correct and exposure == last)
        elif row['exp'] == '2':
            raw.add('core_vocabulary_single_guess_correct', (target, row['stim_set']), target, f'e2-{reader}',
                    row['correct'] == '1')
    pooled = ('The file does not say which sentence a reader saw, so readers of one unit read different '
              'sentences and the spread between them includes the spread between sentences. A forecast of the '
              'unit mean has to be averaged over the sentences that could be drawn.')
    raw.describe(
        'core_vocabulary_first_correct',
        'First correct guess of a masked word as sentences that contain it are added one at a time (experiment 1)',
        FIRST, 'A target word at one of six sentence exposures, with the readers who had not yet guessed it',
        'The target word',
        'Each reader got 24 of the 96 target words in a set of their own; ' + RANDOM, pooled)
    raw.describe(
        'core_vocabulary_single_guess_correct',
        'Guessed a masked word correctly from one sentence and one guess (experiment 2)', CORRECT,
        'A target word within one of the two sentence sets (original, matched predictability)',
        'The target word',
        'Every reader guessed all 96 target words once, each from one of the two sentence sets; ' + RANDOM,
        pooled + ' The source note covers experiment 1 only; the columns of experiment 2 are read from the '
        'trial file and the authors\' analysis script.')
    listed = raw.table(f'{base}/data_BERT_modelling.csv')
    right = sum(row['response'].lower() == row['target'].lower() for row in listed)
    raw.skip('core_vocabulary_single_guess_correct_by_sentence',
             'Guessed a masked word correctly from one identified sentence (experiment 2)',
             f'data_BERT_modelling.csv is the only file that names the sentence. {right} of its {len(listed)} rows '
             f'hold the target word, so it lists wrong guesses only, and it holds '
             f"{sum(int(row['n']) for row in listed)} of the {wrong} wrong guesses of experiment 2. The number of "
             f'correct guesses per sentence can therefore not be recovered by subtraction.')


def kangoo(raw):
    """Kangoo et al.: students marked difficult words on textbook pages; only pooled counts are released."""
    pages = raw.jsonl('core-features/kangoo-v4/local-audit/outcomes.jsonl')
    counts = [word['selections'] for page in pages for word in page['words']]
    empty = sum(not any(word['selections'] for word in page['words']) for page in pages)
    raw.skip('kangoo_word_marked', 'A student marked the word as difficult on a textbook page',
             f'The release gives only the number of students who marked each word ({len(counts)} aligned words '
             f'on {len(pages)} pages). The number of students who answered a page is not released; the cohort '
             f'size is only an upper limit. The lowest count above zero is {min(c for c in counts if c)}, which '
             f'suggests that smaller counts were cut off, and on {empty} pages none of the aligned words has a '
             f'mark. A count without the number of readers behind it gives no spread between readers.')


def larrc(raw):
    """Currie et al. 2021: sixth graders read eight-sentence texts and say whether the text made sense."""
    base = 'semantic-tracking/larrc-consistency/prepared'
    family = {row['id']: row['family'] for row in raw.jsonl(f'{base}/layout.jsonl')}
    trials = raw.jsonl(f'{base}/outcomes.jsonl')
    seen = defaultdict(set)
    for trial in trials:
        seen[trial['reader']].add(trial['id'])
    group = lists(seen)
    for trial in trials:
        raw.add('larrc_end_coherence_report', trial['id'], family[trial['id']], trial['reader'], trial['report'],
                group[trial['reader']])
    raw.describe(
        'larrc_end_coherence_report', 'Reported after the last sentence that the text did not make sense',
        '1 when the reader reports that the text does not make sense, otherwise 0',
        'One version of a text (the two conflicting sentences near to or far from each other)',
        'The text, which has two versions',
        'Two lists; each reader read one version of each of 24 texts. Readers are split within lists.',
        'These units are already in the training packet as currie_end_coherence_report, so this record repeats '
        'a packet value and adds no new data. The prepared folder holds the 48 versions with a contradiction; '
        'the 12 consistent texts of the study are not in it.', packet='currie_end_coherence_report')


def ncloze(raw):
    """Ondov et al. 2024: crowd workers fill the blanks of a passage from four options per blank."""
    base = 'semantic-tracking/ncloze/raw'
    suffix = {'cloth': '', 'cdgp-m': '-cdgp-m', 't5multi-m': '-t5multi-m', 'ncloze-m': '-ncloze-m', 'ncloze': '-ncloze'}
    key = re.compile(r'(\w+)-(cloth|cdgp-m|t5multi-m|ncloze-m|ncloze)-(\d+)')
    passages = json.loads(raw.path(f'{base}/exp-data.json').read_text(encoding='utf-8'))
    answers, careless, changed = [], set(), 0
    for number, submission in enumerate(json.loads(raw.path(f'{base}/results.json').read_text(encoding='utf-8'))):
        fields = [node.text for node in ElementTree.fromstring(submission['Answer']).iter()
                  if node.tag.endswith('FreeText')]
        if len(fields) != 1:
            raise ValueError('An nCloze submission does not hold exactly one answer field')
        for name, letter in json.loads(fields[0])[0].items():
            passage, condition, blank = key.fullmatch(name).groups()
            options = passages[passage]['options' + suffix[condition]][int(blank)]
            keyed = passages[passage]['answers' + suffix[condition]][int(blank)]
            # Two options of a generated blank can hold the same word; the same word counts as the same answer.
            correct = options['ABCD'.index(letter)] == options['ABCD'.index(keyed)]
            if blank == '9':                # the tenth blank of every passage is an attention check
                if not correct:
                    careless.add(number)
                continue
            changed += correct != (letter == keyed)
            answers.append((number, 'teacher' if condition == 'cloth' else 'generated', (passage, condition, blank),
                            passage, submission['WorkerId'], correct))
    for number, kind, unit, passage, reader, correct in answers:
        raw.add(f'ncloze_{kind}_blank_correct', unit, passage, reader, correct)
        if number not in careless:
            raw.add(f'ncloze_{kind}_blank_correct_attentive', unit, passage, reader, correct)
    family = 'The displayed passage unit (one article, or two short articles shown together)'
    design = ('Each worker filled one passage with teacher-made options and one with generated options, in a '
              'pairing of their own; ' + RANDOM)
    for kind, unit, note in (
            ('teacher', 'One blank of a passage with the options written by a teacher',
             'All released submissions are used; no attention filter has been fixed for this source.'),
            ('generated', 'One blank of a passage with one of four machine-made sets of options',
             f'All released submissions are used. Answers are scored by the option word, which differs from '
             f'the authors\' letter key for {changed} answers where two options hold the same word. Each '
             f'set of options was seen by about a quarter of the workers.')):
        description = f'Chose the correct word for a blank from four options ({kind} options)'
        raw.describe(f'ncloze_{kind}_blank_correct', description, CORRECT, unit, family, design, note)
        raw.describe(f'ncloze_{kind}_blank_correct_attentive', description, CORRECT, unit, family, design,
                     f'Leaves out the {len(careless)} submissions that missed the attention-check blank of '
                     f'either passage.', variant_of=f'ncloze_{kind}_blank_correct')


def act(raw):
    """Loeffler and Topolinski: readers see fifteen clue words one by one and try to name what they point to."""
    base, clues = 'semantic-tracking/act-german', 15
    number = {row['family']: row['list_number'] for row in raw.jsonl(f'{base}/material-v1/full-cues.jsonl')}
    unknown = 0
    for row in raw.jsonl(f'{base}/assessment-v1/outcomes.jsonl'):
        if row['status'] == 'unknown':      # marked as solved, but the clue of the first correct answer is missing
            unknown += 1
            continue
        solved = row['original_first_correct'] or clues + 1
        family = f"list-{number[row['family']]:02d}"
        for clue in range(1, min(solved, clues) + 1):
            raw.add('act_first_correct', (family, clue), family, row['reader_id'], clue == solved)
            if clue <= 6:
                raw.add('act_first_correct_six_clues', (family, clue), family, row['reader_id'], clue == solved)
    description = 'First correct answer to a list of clue words shown one at a time'
    design = 'Every reader worked on all twenty lists; ' + RANDOM
    note = f'{unknown} trial is marked as solved without the clue of the first correct answer and is left out.'
    raw.describe('act_first_correct', description, FIRST,
                 'One clue position of a list, with the readers who had not yet answered correctly',
                 'The list of fifteen clue words', design, note)
    raw.describe('act_first_correct_six_clues', description, FIRST,
                 'One of the first six clue positions of a list, with the readers who had not yet answered correctly',
                 'The list of fifteen clue words', design,
                 'The first six clues are the range of the project\'s main analysis of this source.',
                 variant_of='act_first_correct')


def nahatame(raw):
    """Nahatame et al. 2026: learners of English read thirty passages and rate and answer each one."""
    base = 'nahatame-t75nh'
    book = {row['subjectid']: row['book'] for row in raw.table(f'{base}/raw/teco_participant_info.csv')}

    def passage(key):
        return f'passage-{int(key):02d}'

    for row in raw.jsonl(f'{base}/prepared-v2/local/outcomes.jsonl'):
        reader = str(row['reader_id'])
        raw.add('nahatame_passage_difficulty', row['id'], passage(row['id']), reader, row['rating'] - 1, book[reader])
    for row in raw.table(f'{base}/raw/df_individual.csv'):
        reader, unit = row['subject'], row['text']
        if row['acc'] != 'NA':
            raw.add('nahatame_passage_comprehension', unit, passage(unit), reader, float(row['acc']), book[reader])
        if row['sum_duration'] != 'NA':
            raw.add('nahatame_passage_log_fixation_time', unit, passage(unit), reader,
                    math.log(float(row['sum_duration'])), book[reader])
    unit, family = 'One passage', 'The passage; every family holds one unit, so nothing is measured within families'
    design = ('Two material sets that differ in the order of the passages; every reader read all thirty. Readers '
              'are split within their material set.')
    raw.describe('nahatame_passage_difficulty', 'Difficulty rating of a whole passage after reading it',
                 'level index of the rating (rating minus 1) on nine ordered levels, 0 easiest', unit, family, design)
    raw.describe('nahatame_passage_comprehension',
                 'Share of the true-or-false questions of a passage that the reader answered correctly',
                 'the reported share, from 0 to 1', unit, family, design,
                 'A passage has three to six questions and only the share per reader is released, not each answer.')
    raw.describe('nahatame_passage_log_fixation_time', 'Total time the eyes rested on the passage', LOG_TIME, unit,
                 family, design,
                 'Passages differ in length, and a longer passage takes longer, so much of the difference between '
                 'units is length. The source note does not cover this column; its meaning is taken from the '
                 'index workbook of the release.')
    raw.skip('nahatame_other_eye_movement_summaries',
             'Number of fixations, mean fixation time, mean saccade length, skipped words and regressions per passage',
             'Left out of this run: they are further summaries of the same eye movements in df_individual.csv, and '
             'the source note names none of them as a response to forecast. The index workbook also describes '
             'eye movements per word and reader, but no such file is in the local cache.')


def potec(raw):
    """PoTeC: students of physics and biology read twelve textbook passages while their eyes are tracked."""
    base = 'potec-terms-audit'
    volume = {'b0': 'b0', 'b1': 'b1', 'b2': 'b2', 'b3': 'b3-b5', 'b4': 'b3-b5', 'b5': 'b3-b5',
              'p0': 'p0+p3', 'p3': 'p0+p3', 'p1': 'p1+p5', 'p5': 'p1+p5', 'p2': 'p2+p4', 'p4': 'p2+p4'}
    for row in raw.table(f'{base}/responses.tsv', '\t'):
        for kind, name in (('tq', 'potec_text_question_correct'), ('bq', 'potec_background_question_correct')):
            for number in '123':
                if row[f'acc_{kind}_{number}']:
                    raw.add(name, (row['text_id'], number), volume[row['text_id']], row['reader_id'],
                            float(row[f'acc_{kind}_{number}']))
    for row in raw.table(f'{base}/survey-accuracy.csv'):
        for number in '123':
            raw.add('potec_text_question_correct_without_text', (row['text_id'], number), volume[row['text_id']],
                    row['participant_id'], float(row[f'acc_tq{number}']))
    with zipfile.ZipFile(raw.path(f'{base}/reading-measures.zip')) as archive:
        for member in sorted(archive.namelist()):
            if not (member.startswith('reading_measures/') and member.endswith('_rm.tsv')):
                continue
            with archive.open(member) as stream:
                for row in csv.DictReader(io.TextIOWrapper(stream, encoding='utf-8', newline=''), delimiter='\t'):
                    text, reader = row['text_id'], row['reader_id']
                    unit = text, int(row['sent_index_in_text']), int(row['word_index_in_sent'])
                    first, later = float(row['FPRT']), float(row['RRT'])
                    raw.add('potec_first_pass_regression', unit, volume[text], reader, float(row['FPReg']))
                    raw.add('potec_word_reread', unit, volume[text], reader, float(row['RR']))
                    if first > 0:
                        raw.add('potec_first_pass_log_ms', unit, volume[text], reader, math.log(first))
                    if later > 0:
                        raw.add('potec_rereading_log_ms', unit, volume[text], reader, math.log(later))
    family = ('The textbook volume a passage comes from (seven volumes for twelve passages), as the source note '
              'groups them')
    design = 'Every reader read all twelve passages; ' + RANDOM
    study = ('Readers study physics or biology at two levels of study, which changes how well they answer. '
             'That background is ignored here.')
    question = 'One question of a passage (three per passage)'
    word = 'One word of a passage'
    raw.describe('potec_text_question_correct', 'Answered a question about the passage correctly after reading it',
                 CORRECT, question, family, design, study)
    raw.describe('potec_background_question_correct',
                 'Answered a question on background knowledge of the passage topic correctly', CORRECT, question,
                 family, design, study)
    raw.describe('potec_text_question_correct_without_text',
                 'Answered a question about the passage correctly without seeing the passage (separate online group)',
                 CORRECT, question, family, 'A separate group answered all questions; ' + RANDOM,
                 'It shows how far the questions can be guessed. These readers did not read the passages.')
    raw.describe('potec_first_pass_regression', 'The eyes moved back from the word during its first reading',
                 '1 when the reader moved back from the word during the first pass (FPReg), otherwise 0, also 0 '
                 'when the word was skipped', word, family, design)
    raw.describe('potec_first_pass_log_ms', 'Time on the word during its first reading (FPRT)', LOG_TIME, word,
                 family, design, 'A unit holds only the readers who looked at the word in the first pass.')
    raw.describe('potec_word_reread', 'The reader looked at the word again after its first reading',
                 '1 when the word was looked at after the first pass (RR), otherwise 0', word, family, design)
    raw.describe('potec_rereading_log_ms', 'Time on the word after its first reading (RRT)', LOG_TIME, word, family,
                 design, 'A unit holds only the readers who looked at the word again.')
    raw.skip('potec_other_word_measures',
             'The other word measures of the release (first fixation, total time, regression path, counts, landing '
             'position, saccade lengths)',
             'Left out of this run: the codebook says several of them are linear combinations of each other, and '
             'the source note names first-pass regression, first-pass time and rereading time.')


def salt_discourse(raw):
    """Duff, Sasaki and Altshuler: short texts that say early, late or never which of two events came first."""
    base = 'salt-discourse-audit'

    def item(row):
        return f"item-{int(row['Item']):02d}"

    for row in raw.table(f'{base}/e1-ratings.csv'):
        unit, reader, form = (row['Item'], row['Condition']), f"e1-{row['Subject']}", row['Form']
        raw.add('salt_e1_later_event_first', unit, item(row), reader, float(row['BackshiftResponse']), form)
        raw.add('salt_e1_other_order_likelihood', unit, item(row), reader, int(row['AlternativeLikelihood']) - 1, form)
        raw.add('salt_e1_order_scale', unit, item(row), reader, int(row['CompoundResponse']) - 1, form)
    for row in raw.table(f'{base}/e2-all-critical.csv'):
        unit, reader, form = (row['Item'], row['Condition']), f"e2-{row['Subject']}", row['Form']
        raw.add('salt_e2_region_log_ms', (*unit, int(row['Region'])), item(row), reader, math.log(float(row['RT'])),
                form)
        if row['Region'] == '1':            # the answer after the text is repeated on every region row
            if row['isCorrect'] != 'NA':
                raw.add('salt_e2_question_correct', unit, item(row), reader, row['isCorrect'] == 'TRUE', form)
            if row['Q.RT'] != 'NA':
                raw.add('salt_e2_question_log_ms', unit, item(row), reader, math.log(float(row['Q.RT'])), form)
    family = 'The item: one short text in all its versions. The two experiments share items'
    version = 'One version of an item'
    first = ('Six lists of five readers; each reader read one of six versions of each of 48 items, so the readers '
             'of a unit are the five readers of one list. Readers are split within lists.')
    second = ('Six lists of fifteen readers; each reader read one of three versions of each of 24 items. Readers '
              'are split within lists.')
    raw.describe('salt_e1_later_event_first',
                 'Judged that the event mentioned later had happened first (experiment 1)',
                 '1 when the reader chose the later-mentioned event as the earlier one, otherwise 0', version, family,
                 first)
    raw.describe('salt_e1_other_order_likelihood',
                 'Rated how likely the order that the reader did not choose is (experiment 1)',
                 'level index of the rating (rating minus 1) on four ordered levels', version, family, first,
                 'The rating is about the order the reader rejected, so its meaning depends on the choice.')
    raw.describe('salt_e1_order_scale',
                 'The authors\' eight-level scale that joins the choice of order and the rating (experiment 1)',
                 'level index (level minus 1) on eight ordered levels, from sure that the events are told in order '
                 'to sure that the later-mentioned event came first', version, family, first,
                 'Not a separate response: it is computed from the two responses above by the authors\' rule.')
    raw.describe('salt_e2_region_log_ms', 'Reading time of one region of the text, read region by region '
                 '(experiment 2)', LOG_TIME, 'One of the twelve regions of one version of an item', family, second,
                 'All released trials are used, also those with a wrong answer after the text. Regions differ '
                 'in length, and a longer region takes longer, so part of the difference between units is length.')
    raw.describe('salt_e2_question_correct', 'Answered the question after the text correctly (experiment 2)',
                 CORRECT, 'One version of an item with its one question', family, second,
                 'Each item has one question, the same in its three versions, so most of the difference between '
                 'units is a difference between questions. A quarter of the items ask which event came first; '
                 'the others ask about one sentence.')
    raw.describe('salt_e2_question_log_ms', 'Time taken to answer the question after the text (experiment 2)',
                 LOG_TIME, 'One version of an item with its one question', family, second,
                 'Each item has one question, the same in its three versions.')
    raw.skip('salt_e1_sentence_log_ms', 'Reading time of each sentence (experiment 1, columns S1 to S3)',
             'e1-ratings.csv keeps three sentence times per trial. The versions with a late cue show four lines, '
             'and the authors\' cleaning script keeps the first three times only, so the time on the cue line is '
             'not released. The source note does not describe these columns, and the first sentences are the same '
             'text in several versions of an item, so the units would need a rule that the note does not give.')


LOADERS = {'beukers': beukers, 'core-vocabulary': core_vocabulary, 'kangoo': kangoo, 'larrc': larrc, 'ncloze': ncloze,
           'act': act, 'nahatame': nahatame, 'potec': potec, 'salt-discourse': salt_discourse}


# ---------------------------------------------------------------------------------------------------------
# Estimation
# ---------------------------------------------------------------------------------------------------------

def compare(record):
    """A short note on how the split-half value sits beside the reader-blind formula."""
    split, units = record['split_half_reliability'], record['units']
    if split is None:
        return 'Too few units have a reader in both halves, so there is no split-half estimate.'
    parts = []
    single = units - record['units_with_several_readers']
    if single:
        parts.append(f"{single} of {units} units hold one response and cannot enter a split. Over the other units "
                     f"the formula gives {record['reliability_units_with_several_readers']:.2f}, which is the "
                     f"value to set beside the split-half.")
    if abs(record['covariance_reliability'] - split) > 0.03:
        parts.append(f"The two halves of a unit are often uneven, which pulls the split-half value down; the "
                     f"covariance form, which does not assume even halves, gives "
                     f"{record['covariance_reliability']:.2f}.")
    share = record['reader_offset_share']
    parts.append('Split-half and the formula agree within 0.10.' if not record['flag'] else
                 f"Split-half differs from the formula by {record['difference']:+.2f}. Stable reader offsets are "
                 + (f'{share:.0%}' if share is not None else 'not measurable')
                 + ' of the spread between readers of a unit.')
    return ' '.join(parts)


def measure(raw, status, packet, draws, splits, seed):
    records = []
    for name, about in raw.about.items():
        source = about['source']
        files = [f'.cache/cogllm/{path}' for path in raw.files[source]]
        base = {'source': source, 'catalog_status': status[source], 'response_type': name,
                'description': about['description']}
        if 'reason' in about:
            records.append({**base, 'estimated': False, 'reason': about['reason'], 'tier': 'unknown',
                            'raw_files': files})
            continue
        rows = raw.rows[name]
        unit, n_units = encode([row[0] for row in rows])
        reader, n_readers = encode([row[2] for row in rows])
        family, group = {}, {}
        for code, row in zip(unit.tolist(), rows):
            if family.setdefault(code, str(row[1])) != str(row[1]):
                raise ValueError(f'A unit of {name} lies in two families')
            group.setdefault(row[2], row[3])
        group, n_groups = encode(list(group.values()))
        score = np.asarray([row[4] for row in rows])[:, None]
        count = np.bincount(unit, minlength=n_units).astype(float)
        mean = np.bincount(unit, weights=score[:, 0], minlength=n_units) / count
        square = np.bincount(unit, weights=score[:, 0] ** 2, minlength=n_units) / count
        units = Units(np.asarray([family[code] for code in range(n_units)]), count, mean[:, None],
                      np.maximum(square - mean ** 2, 0.0)[:, None])
        record = {**base, 'primary': about['variant_of'] is None, 'variant_of': about['variant_of'],
                  'estimated': True, 'score_rule': about['score_rule'], 'unit': about['unit'],
                  'family': about['family'], 'units': n_units, 'families': len(set(family.values())),
                  'readers_per_unit': float(np.median(count)),
                  'readers_per_unit_range': [int(count.min()), int(count.max())],
                  'units_with_several_readers': int((count >= 2).sum()), 'readers': n_readers, 'responses': len(rows)}
        if not estimable(units):
            records.append({**record, 'estimated': False, 'reason': 'Most units hold one response.',
                            'tier': 'unknown', 'raw_files': files})
            continue
        formula = analyse(units, draws=draws, seed=seed)
        if (formula['units'], formula['families']) != (record['units'], record['families']):
            raise ValueError(f'The estimator saw other units than were built for {name}')
        for key in ('agreement', 'reliability'):
            for suffix in ('', '_within'):
                record[key + suffix] = formula[key + suffix]
                record[key + suffix + '_interval'] = formula.get(key + suffix + '_interval')
        record['families_with_several_units'] = formula['families_with_several_units']
        record['tier'] = tier(record)
        halves = split_half(unit, reader, group, score, splits, np.random.default_rng([seed, len(records)]))
        record.update(halves or {'split_half_reliability': None, 'split_half_interval': None,
                                 'covariance_reliability': None})
        record.update(split_design=about['design'], split_groups=n_groups if n_groups > 1 else 0, splits=splits,
                      reader_offset_share=reader_offset_share(unit, reader, score))
        # A unit with one response cannot be split, so the split-half is set beside the formula without them.
        several, beside = count >= 2, record['reliability']
        if not several.all():
            beside = analyse(Units(units.family[several], count[several], units.mean[several], units.var[several]),
                             draws=0)['reliability']
            record['reliability_units_with_several_readers'] = beside
        record['difference'] = halves['split_half_reliability'] - beside if halves else None
        record['flag'] = bool(halves and abs(record['difference']) > FLAG)
        record['split_half_note'] = compare(record)
        if about['packet']:
            record.update(packet_endpoint=about['packet'], packet_units=packet[about['packet']]['units'],
                          packet_agreement=packet[about['packet']]['agreement'],
                          packet_reliability=packet[about['packet']]['reliability'])
        record.update(note=about['note'], raw_files=files)
        records.append(record)
    return records


def run(draws=DRAWS, splits=SPLITS, seed=SEED, out=OUT):
    catalog = {row['id']: row for row in json.loads(CATALOG.read_text(encoding='utf-8'))['datasets']}
    packet = {row['endpoint']: row for row in json.loads(AGREEMENT.read_text(encoding='utf-8')) if row['primary']}
    raw = Raw(CACHE)
    for source, loader in LOADERS.items():
        raw.source = source
        loader(raw)
    records = measure(raw, {source: catalog[source]['status'] for source in LOADERS}, packet, draws, splits, seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(clean(records), indent=1, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    return records


def show(value, interval=None):
    if value is None or value != value:
        return '–'
    return f'{value:.2f}' if not interval else f'{value:.2f} [{interval[0]:.2f}, {interval[1]:.2f}]'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--draws', type=int, default=DRAWS)
    parser.add_argument('--splits', type=int, default=SPLITS)
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--out', type=Path, default=OUT)
    options = parser.parse_args()
    for record in run(options.draws, options.splits, options.seed, options.out):
        label = f"{record['source'][:15]:15s} {record['response_type'][:50]:50s}"
        if not record['estimated']:
            print(f'{label} not estimated')
            continue
        print(f"{label} units {record['units']:5d} families {record['families']:3d} "
              f"readers {record['readers_per_unit']:5.1f} agreement {show(record['agreement'])} "
              f"reliability {show(record['reliability'], record['reliability_interval'])} "
              f"{record['tier']:12s} split-half {show(record['split_half_reliability'])}"
              f"{' FLAG' if record['flag'] else ''}{'' if record['primary'] else ' (variant)'}")
