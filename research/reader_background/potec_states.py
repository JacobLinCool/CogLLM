"""Four-depth states at the end of every PoTeC word, read on this machine.  See protocol.md.

PoTeC's texts are licensed to UZH for display only, so they and their states stay in the local cache.

    python -m research.reader_background.potec_states --backbone QWEN_SNAPSHOT
"""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
import torch

from research.backbone_transfer.extract import load_language_model
from research.reader_background.differences import CACHE, potec_rows


DEPTHS = (6, 12, 18, 24)
OUT = CACHE / 'potec/states.npz'


def words_by_position():
    """For each text, its words in reading order with (sentence, word) indices of the reading measures."""
    texts = {r['text_id']: r['text'] for r in csv.DictReader(open(CACHE / 'potec/raw/stimuli_with_texts.tsv',
                                                                  encoding='utf-8'), delimiter='\t')}
    longest = defaultdict(lambda: defaultdict(int))
    for row in potec_rows():
        sentence, word = int(row['sent_index_in_text']), int(row['word_index_in_sent'])
        longest[row['text_id']][sentence] = max(longest[row['text_id']][sentence], word)
    layout = {}
    for text_id, text in sorted(texts.items()):
        keys = [(s, w) for s in sorted(longest[text_id]) for w in range(1, longest[text_id][s] + 1)]
        ends, position = [], 0
        for token in text.split():
            position = text.index(token, position) + len(token)
            ends.append(position)
        if len(ends) != len(keys):
            raise ValueError(f'{text_id}: {len(ends)} words in the text, {len(keys)} in the reading measures')
        layout[text_id] = (text, keys, ends)
    return layout


def states_at(model, tokenizer, text, ends, torch_device):
    encoded = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
    token_end = {end: i for i, (start, end) in enumerate(encoded['offset_mapping']) if start < end}
    index = [token_end[end] for end in ends]
    ids = torch.tensor([encoded['input_ids']], device=torch_device)
    with torch.no_grad():
        answer = model(input_ids=ids, use_cache=False, output_hidden_states=True)
    count = model.config.num_hidden_layers
    shift = len(answer.hidden_states) - count
    layers = [answer.last_hidden_state if d == count else answer.hidden_states[d - 1 + shift] for d in DEPTHS]
    return torch.stack([layer[0, index] for layer in layers], dim=1).cpu().numpy(), encoded, index


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backbone', type=Path, required=True)
    options = parser.parse_args()
    import transformers
    model, _ = load_language_model(options.backbone, 'qwen', torch, transformers, serving_device='cpu')
    torch.set_num_threads(8)
    model.eval()
    tokenizer = transformers.AutoTokenizer.from_pretrained(options.backbone, local_files_only=True)
    arrays, check = {}, {}
    for text_id, (text, keys, ends) in words_by_position().items():
        states, encoded, index = states_at(model, tokenizer, text, ends, 'cpu')
        arrays[f'{text_id}.states'] = states.astype(np.float32)
        arrays[f'{text_id}.keys'] = np.asarray(keys, dtype=np.int64)
        # Prefix check: cut the text after its middle word; the states up to that word must not move.
        middle = len(ends) // 2
        cut, _, _ = states_at(model, tokenizer, text[:ends[middle]], ends[:middle + 1], 'cpu')
        full = states[:middle + 1]
        check[text_id] = float(np.sqrt(((cut - full) ** 2).mean(axis=-1) / (full ** 2).mean(axis=-1)).max())
        print(text_id, states.shape, f'prefix check {check[text_id]:.2e}', flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT, **arrays)
    (OUT.parent / 'states-check.json').write_text(json.dumps({'depths': DEPTHS, 'max_relative_rms': check}, indent=1))
