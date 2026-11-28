"""Show how groups of readers would respond to an English passage, from the released CogLLM reader."""

import argparse
from html import escape
import json
from pathlib import Path

import gradio as gr
from huggingface_hub import hf_hub_download, snapshot_download

from release.reader import SCHEMA, ReaderModel


MAX_TOKENS = 512
MAX_CHARACTERS = 32_768

WORD_MARKS = {
    'Native English readers would mark the word as hard': 'cwi_native_marked',
    'Non-native readers would mark the word as hard': 'cwi_nonnative_marked',
}
SENTENCE_MARKS = {
    'A reader first reports that the sentence does not fit': 'frick_first_report.hazard',
    'Time to read the sentence and judge whether it fits': 'frick_log_keypress_seconds.seconds',
    'No sentence shading': None,
}
SHORT = {
    'cwi_native_marked': 'Hard for native readers',
    'cwi_nonnative_marked': 'Hard for non-native readers',
    'frick_first_report.hazard': 'First reports a misfit',
    'frick_log_keypress_seconds.seconds': 'Seconds to read and judge',
}
# Fixed colour ranges, so that a passage without likely trouble stays pale: no mark at or below the first
# value, the darkest mark at or above the second.  Common words have marking shares near 5%.
RANGE = {
    'cwi_native_marked': (0.05, 0.5), 'cwi_nonnative_marked': (0.05, 0.5), 'frick_first_report.hazard': (0.0, 0.5),
}

EXAMPLES = [
    ("On the first cold morning of the year, Leo found the bakery on his street closed. A handwritten note "
     "on the door said that the owner had gone to visit her sister. Leo walked on to the market instead, "
     "where a man was selling bread from the back of a van. The loaf was still warm, and Leo ate half of "
     "it before he reached home."),
    ("Glaciers form where more snow falls in winter than melts in summer. Over many years the snow is "
     "pressed into dense ice, which slowly flows downhill under its own weight. As a glacier moves, it "
     "scrapes the rock beneath it and carries the debris along. When the climate warms, the front of the "
     "glacier retreats and leaves ridges of gravel known as moraines."),
]

INTRO = """
# CogLLM Reader

Paste an English passage and select **Analyze**. CogLLM estimates how groups of readers in published reading studies would respond to it: which words they would mark as hard, at which sentence they would first say that something does not fit, how long they would take on each sentence, and how easy the whole passage is. Each estimate comes from one pass of the passage through the frozen Qwen3.5-2B text model.
"""

GUIDE = """
Each mark repeats one measurement from a published study, on that study's scale. Hover over a word or sentence to see all of its values.

| Mark | What the readers did | How closely the model followed them |
| --- | --- | --- |
| Hard for native or non-native readers | Ten native and ten non-native speakers marked the words they found hard in English news and Wikipedia paragraphs. The value is the share who would mark the word. | Correlation 0.70 with the observed shares on held-out words, where the readers' own sampling noise allows at most 0.93 |
| First reports a misfit | Readers saw a short story one sentence at a time and pressed one key when a sentence fit what came before and another when it did not. The value is the chance that a reader who has not yet reported a misfit does so at this sentence. The first sentence is not scored, as in the study. | 0.61, where 0.97 is possible. See the warning below. |
| Seconds to read and judge | The time those readers took to read each sentence and press a key. Longer sentences take longer. | 0.74, where 0.95 is possible |
| Passage ease | Teachers compared pairs of school texts and judged which was easier. The value is on that study's scale, where higher is easier, and the percentile places it among the training excerpts. | 0.71, where 0.85 is possible |

The correlations come from texts and readers the model did not see in training. A passage unlike these studies' materials, such as a technical manual, lies outside what they cover.

**The misfit estimate misses many contradictions.** In the study, each story had a version in which a changed early sentence made a later one contradict it. In three of four held-out stories, 44% to 57% of the readers who had not yet reported anything reported that later sentence. The model raised its estimate there to 12% and 28% in two of the three and stayed near 2% in the third. Treat a raised value as a reason to reread the sentence, and a low value as no assurance that the passage is consistent.

The model card describes the training data, the evidence and the limits.
"""

# Source Sans 3 replaces the theme's Montserrat, whose wide geometric letters are hard to read in running text.
# Gradio ships the font, so the page loads none from outside.
FONT = [gr.themes.LocalFont('Source Sans 3'), 'ui-sans-serif', 'system-ui', 'sans-serif']
THEME = gr.themes.Soft(primary_hue='teal', neutral_hue='slate', text_size=gr.themes.sizes.text_lg, font=FONT).set(
    # The theme puts white text on teal 500 (contrast 2.5:1) and teal 500 text on teal 100.  Teal 700 behind
    # white text reaches 5.5:1, and teal 800 text on teal 100 reaches 6.7:1.
    button_primary_background_fill='*primary_700', button_primary_background_fill_hover='*primary_800',
    button_primary_background_fill_dark='*primary_700', button_primary_background_fill_hover_dark='*primary_600',
    checkbox_label_background_fill_selected='*primary_700', checkbox_label_background_fill_selected_dark='*primary_700',
    block_label_text_color='*primary_800', block_title_text_color='*primary_800',
    block_label_background_fill_dark='*primary_700', block_title_background_fill_dark='*primary_700',
)

CSS = """
.gradio-container { max-width: 1080px !important; margin-left: auto !important; margin-right: auto !important; }
.cogllm-surface { --ink:#1d2a26; --muted:#4d5f58; --line:#d3ddd7; color-scheme: light; color: var(--ink) !important;
  background:#fbfcf9; border:1px solid var(--line); border-radius:.7rem; padding:1rem 1.2rem; }
.cogllm-surface :where(*) { color: var(--ink) !important; }
.cogllm-text { white-space: pre-wrap; overflow-wrap: anywhere; line-height: 2; font-size: 1.15rem; }
.cogllm-sentence { border-radius: .3rem; padding: .12rem 0; box-decoration-break: clone; -webkit-box-decoration-break: clone; }
.cogllm-word { border-bottom: 3px solid transparent; }
.cogllm-legend { display:flex; flex-wrap:wrap; gap:.4rem 1.4rem; font-size:.95rem; margin-top:.8rem; }
.cogllm-legend .cogllm-muted, .cogllm-surface .cogllm-muted { color: var(--muted) !important; }
.cogllm-scale { display:inline-block; width:5.5rem; height:.7rem; border-radius:.2rem; vertical-align:middle; margin:0 .35rem; }
.cogllm-cards { display:grid; grid-template-columns: repeat(auto-fit, minmax(14rem, 1fr)); gap:.8rem; }
.cogllm-card { border:1px solid var(--line); border-radius:.6rem; padding:.7rem .9rem; background:#ffffff; }
.cogllm-card b { font-size:1.5rem; display:block; margin:.15rem 0; font-variant-numeric: tabular-nums; }
.cogllm-card span { font-size:.95rem; }
"""

WORD_COLOR = (178, 74, 36)        # underline: a warm brown
SENTENCE_COLOR = (64, 112, 160)   # background: a muted blue


def load_reader(model_id, model_revision):
    manifest_path = hf_hub_download(model_id, 'manifest.json', revision=model_revision, token=False)
    manifest = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    if manifest['schema'] != SCHEMA or manifest['model_id'] != model_id:
        raise ValueError('The release manifest does not identify the CogLLM reader.')
    snapshot = Path(snapshot_download(model_id, revision=model_revision, token=False,
                                      allow_patterns=['manifest.json', *manifest['files']]))
    base = manifest['base_model']
    backbone = Path(snapshot_download(base['repo_id'], revision=base['revision'], token=False,
                                      allow_patterns=list(base['files'])))
    return ReaderModel.load(snapshot, backbone, max_tokens=MAX_TOKENS)


def shade(value, bounds, color, *, alpha=0.75):
    low, high = bounds
    level = 0.0 if value is None else max(0.0, min(1.0, (value - low) / (high - low)))
    return f'rgba({color[0]},{color[1]},{color[2]},{alpha * level:.3f})'


def percent(value):
    return f'{100 * value:.0f}%' if value >= 0.005 else '<1%'


def describe_word(word):
    return '; '.join(f'{SHORT[name]}: {percent(word[name])}' for name in WORD_MARKS.values())


def describe_sentence(sentence):
    if 'frick_first_report.hazard' not in sentence:
        return 'First sentence: not scored, as in the study'
    return (f"{SHORT['frick_first_report.hazard']}: {percent(sentence['frick_first_report.hazard'])}; "
            f"{SHORT['frick_log_keypress_seconds.seconds']}: {sentence['frick_log_keypress_seconds.seconds']:.1f} s")


def sentence_range(result, key):
    """Times are shaded from the fastest to the slowest sentence of this passage; chances on a fixed range."""
    if key == 'frick_log_keypress_seconds.seconds':
        values = [s[key] for s in result['sentences'] if key in s]
        if not values:
            return (0.0, 1.0)
        return (min(values), max(values)) if max(values) > min(values) else (0.0, max(values))
    return RANGE[key]


def range_text(key, bounds):
    if key.endswith('seconds'):
        return f'palest {bounds[0]:.1f} s, darkest {bounds[1]:.1f} s'
    low = f'none at {percent(bounds[0])} or less' if bounds[0] else 'none at 0%'
    return f'{low}, darkest at {percent(bounds[1])} or more'


def marked_text(text, result, word_key, sentence_key):
    """The passage with a background per sentence and an underline per word; tooltips carry every value."""
    pieces, cursor = [], 0
    bounds = sentence_range(result, sentence_key) if sentence_key else None
    words = iter(result['words'])
    word = next(words, None)
    for sentence in result['sentences']:
        start, end = sentence['start'], sentence['end']
        pieces.append(escape(text[cursor:start]))
        background = shade(sentence.get(sentence_key), bounds, SENTENCE_COLOR, alpha=0.45) if sentence_key else 'transparent'
        inner, at = [], start
        while word is not None and word['end'] <= end:
            if word['start'] >= at:
                inner.append(escape(text[at:word['start']]))
                underline = shade(word[word_key], RANGE[word_key], WORD_COLOR, alpha=1.0)
                inner.append(f'<span class="cogllm-word" style="border-bottom-color:{underline}" '
                             f'title="{escape(describe_word(word))}">{escape(word["text"])}</span>')
                at = word['end']
            word = next(words, None)
        inner.append(escape(text[at:end]))
        pieces.append(f'<span class="cogllm-sentence" style="background:{background}" '
                      f'title="{escape(describe_sentence(sentence))}">{"".join(inner)}</span>')
        cursor = end
    pieces.append(escape(text[cursor:]))
    word_label = next(label for label, key in WORD_MARKS.items() if key == word_key)
    legend = [f'<span>Underline: {escape(word_label)}'
              f'<span class="cogllm-scale" style="background:linear-gradient(90deg,{shade(0, (0, 1), WORD_COLOR)},{shade(1, (0, 1), WORD_COLOR, alpha=1)})"></span>'
              f'<span class="cogllm-muted">{range_text(word_key, RANGE[word_key])}</span></span>']
    if sentence_key:
        sentence_label = next(label for label, key in SENTENCE_MARKS.items() if key == sentence_key)
        legend.append(f'<span>Shading: {escape(sentence_label)}'
                      f'<span class="cogllm-scale" style="background:linear-gradient(90deg,{shade(0, (0, 1), SENTENCE_COLOR)},{shade(1, (0, 1), SENTENCE_COLOR, alpha=0.45)})"></span>'
                      f'<span class="cogllm-muted">{range_text(sentence_key, bounds)}</span></span>')
    return (f'<div class="cogllm-surface"><div class="cogllm-text">{"".join(pieces)}</div>'
            f'<div class="cogllm-legend">{"".join(legend)}</div></div>')


def summary(result):
    passage = result['passage']
    ease = passage['clear_excerpt_easiness']
    cards = [
        f'<div class="cogllm-card"><span>Passage ease (higher is easier)</span><b>{ease:+.2f}</b>'
        f'<span class="cogllm-muted">Easier than {passage["clear_excerpt_easiness.percentile"]:.0f}% of the school texts in training</span></div>'
    ]
    hardest, seen = [], set()
    for word in sorted(result['words'], key=lambda word: -word['cwi_nonnative_marked']):
        if word['cwi_nonnative_marked'] >= 0.1 and word['text'].lower() not in seen and len(hardest) < 3:
            hardest.append(word)
            seen.add(word['text'].lower())
    names = ', '.join(f"{escape(word['text'])} ({percent(word['cwi_nonnative_marked'])})" for word in hardest) or 'None at 10% or more'
    cards.append(f'<div class="cogllm-card"><span>Words that non-native readers would mark as hard most often</span>'
                 f'<b style="font-size:1.1rem">{names}</b><span class="cogllm-muted">{result["tokens"]} model tokens</span></div>')
    return f'<div class="cogllm-surface"><div class="cogllm-cards">{"".join(cards)}</div></div>'


def tables(text, result):
    sentences = [[k + 1, text[s['start']:s['end']],
                  None if 'frick_first_report.hazard' not in s else round(s['frick_first_report.hazard'], 3),
                  None if 'frick_log_keypress_seconds.seconds' not in s else round(s['frick_log_keypress_seconds.seconds'], 2)]
                 for k, s in enumerate(result['sentences'])]
    words = [[w['text'], w['start'], round(w['cwi_native_marked'], 3), round(w['cwi_nonnative_marked'], 3)]
             for w in result['words']]
    return sentences, words


def build_app(model):
    def analyze(text, word_label, sentence_label):
        if not isinstance(text, str) or not text.strip():
            raise gr.Error('Paste a passage or choose an example.')
        if len(text) > MAX_CHARACTERS:
            raise gr.Error(f'Please shorten the passage to {MAX_TOKENS} model tokens or fewer.')
        try:
            result = model.analyze(text)
        except ValueError as error:
            raise gr.Error(str(error)) from None
        state = {'text': text, 'result': result}
        sentences, words = tables(text, result)
        return (state, summary(result), marked_text(text, result, WORD_MARKS[word_label], SENTENCE_MARKS[sentence_label]),
                sentences, words, result)

    def redraw(state, word_label, sentence_label):
        if not state:
            return gr.skip()
        return marked_text(state['text'], state['result'], WORD_MARKS[word_label], SENTENCE_MARKS[sentence_label])

    with gr.Blocks(title='CogLLM Reader', analytics_enabled=False) as ui:
        gr.Markdown(INTRO)
        passage = gr.Textbox(label='English passage', lines=8, max_lines=24, value=EXAMPLES[0],
                             placeholder='Paste up to about 350 words of English text.')
        with gr.Row():
            run = gr.Button('Analyze', variant='primary', scale=2)
            gr.Button('Story example', scale=1).click(lambda: EXAMPLES[0], outputs=passage, api_name=False)
            gr.Button('Explanation example', scale=1).click(lambda: EXAMPLES[1], outputs=passage, api_name=False)
        state = gr.State(None)
        overview = gr.HTML()
        with gr.Row():
            # A minimum width stacks the two choices on a phone instead of squeezing each option into a narrow column.
            word_mark = gr.Radio(list(WORD_MARKS), value=next(iter(WORD_MARKS)), label='Underline words by', min_width=320)
            sentence_mark = gr.Radio(list(SENTENCE_MARKS), value=next(iter(SENTENCE_MARKS)), label='Shade sentences by',
                                     min_width=320)
        marked = gr.HTML()
        with gr.Accordion('All values', open=False):
            sentence_table = gr.Dataframe(headers=['Sentence', 'Text', 'First reports a misfit', 'Seconds to read and judge'],
                                          interactive=False, wrap=True)
            word_table = gr.Dataframe(headers=['Word', 'Character offset', 'Hard for native readers',
                                               'Hard for non-native readers'], interactive=False)
            raw = gr.JSON(label='Raw output')
        with gr.Accordion('What the marks mean and how closely they follow readers', open=False):
            gr.Markdown(GUIDE)
        run.click(analyze, inputs=[passage, word_mark, sentence_mark],
                  outputs=[state, overview, marked, sentence_table, word_table, raw], api_name='analyze')
        for control in (word_mark, sentence_mark):
            control.change(redraw, inputs=[state, word_mark, sentence_mark], outputs=marked, api_name=False)
    return ui


def launch(model, **options):
    ui = build_app(model)
    ui.queue(default_concurrency_limit=1, max_size=12).launch(
        css=CSS, theme=THEME, **options)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local-release', type=Path, help='a staged release folder, for testing before publication')
    parser.add_argument('--local-backbone', type=Path, help='the Qwen3.5-2B snapshot folder named by its revision')
    parser.add_argument('--port', type=int, default=7860)
    options = parser.parse_args()
    if options.local_release:
        reader = ReaderModel.load(options.local_release, options.local_backbone, max_tokens=MAX_TOKENS)
        launch(reader, server_name='127.0.0.1', server_port=options.port, share=False)
    else:
        release = json.loads(Path(__file__).with_name('release.json').read_text(encoding='utf-8'))
        launch(load_reader(release['model_id'], release['model_revision']),
               server_name='0.0.0.0', server_port=7860, share=False)
