"""On one L4: read the backbone at every registered stop, fit the joint arms, then adapt the backbone.

The frozen arms train on states extracted once.  The adapted arm starts from a fitted frozen arm and
also trains low-rank updates inside the backbone, recomputing the states of each batch of documents.
"""

import argparse
from dataclasses import dataclass
import math
import os
from pathlib import Path
from time import perf_counter
import traceback

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from research.backbone_transfer.extract import digest, load_language_model, read_json, stream_rows, write_json
from research.reader_agreement.agreement import clean
from research.reader_agreement.joint import SETTINGS, Reader, endpoint_multipliers, fit, split_rows, write_forecasts
from research.reader_agreement.window import WindowReader, window_plan, word_ends
from research.union_training.fit_observations import load_tasks, row_nll, weights


PACKET = Path('observations')
TARGETS = ('self_attn.q_proj', 'self_attn.v_proj', 'self_attn.o_proj', 'linear_attn.in_proj_qkv', 'linear_attn.out_proj')
PREFIX_TOLERANCE = 0.02   # relative RMS between states of the same prefix under different continuations
PADDING_TOLERANCE = 0.02  # the same document alone and beside a longer one
DEVICE = 'cuda'
SCALARS = 5               # word surprisal, last-token surprisal, next-token entropy, word length, tokens in the word
MAX_WORD_TOKENS = 8
LOGIT_ROWS = 256


@dataclass(frozen=True)
class Document:
    key: str
    ids: tuple
    index: tuple     # token position of each registered stop
    first: int       # row of the first stop in the packet's state order
    word: tuple = ()   # token position where the word that ends at each stop begins
    chars: tuple = ()  # length of that word in characters
    ends: tuple = ()   # token positions where a word ends (window.word_ends)


def load_backbone(model, candidate):
    """The registered FP32 backbone.  A BF16 run failed the prefix check: states of an unchanged prefix moved
    by up to 0.11 in relative RMS when later text changed, against 0.001 for the registered FP32 extraction."""
    import transformers

    return load_language_model(model, candidate, torch, transformers)


def tokenize(model, stimuli, packet):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(Path(model) / 'tokenizer.json'))
    texts = {row['id']: row['text'] for row in stream_rows(Path(stimuli))}
    wanted = [(row['id'], row['stops']) for row in stream_rows(packet / 'coordinates.jsonl')]
    encoded = tokenizer.encode_batch([texts[key] for key, _ in wanted], add_special_tokens=False)
    documents, first = [], 0
    for (key, stops), item in zip(wanted, encoded, strict=True):
        ends = {right: i for i, (left, right) in enumerate(item.offsets) if left < right}
        if any(stop not in ends for stop in stops) or not item.ids:
            raise ValueError(f'A registered stop is not a token end in {key}')
        index = tuple(ends[stop] for stop in stops)
        text, word, chars = texts[key], [], []
        for stop, token in zip(stops, index):
            begin = stop
            while begin > 0 and not text[begin - 1].isspace():
                begin -= 1
            start = token
            while start > 0 and token - start + 1 < MAX_WORD_TOKENS and item.offsets[start - 1][1] > begin:
                start -= 1
            word.append(start)
            chars.append(stop - begin)
        documents.append(Document(key, tuple(item.ids), index, first, tuple(word), tuple(chars),
                                  tuple(word_ends(text, item.offsets))))
        first += len(stops)
    return documents, first


def group(documents, token_budget, max_documents, rng=None):
    """Batches of similar length under a padded-token budget; shuffled when `rng` is given."""
    order = list(range(len(documents))) if rng is None else list(rng.permutation(len(documents)))
    chunk = len(order) if rng is None else 2048
    batches = []
    for start in range(0, len(order), chunk):
        part = sorted(order[start:start + chunk], key=lambda i: -len(documents[i].ids))
        while part:
            size = max(1, min(max_documents, token_budget // len(documents[part[0]].ids)))
            batches.append([documents[i] for i in part[:size]])
            part = part[size:]
    if rng is not None:
        batches = [batches[i] for i in rng.permutation(len(batches))]
    return batches


def forward(encoder, batch, pad_id):
    length = max(len(doc.ids) for doc in batch)
    ids = torch.tensor([list(doc.ids) + [pad_id] * (length - len(doc.ids)) for doc in batch], device=DEVICE)
    mask = torch.tensor([[1] * len(doc.ids) + [0] * (length - len(doc.ids)) for doc in batch], device=DEVICE)
    answer = encoder(input_ids=ids, attention_mask=mask, use_cache=False, output_hidden_states=True,
                     output_attentions=False)
    return answer, ids, mask


def encode(encoder, batch, depths, pad_id, answer=None):
    """States at every registered stop of the batch: [stops, depths, hidden]."""
    if answer is None:
        answer, _, _ = forward(encoder, batch, pad_id)
    count = len(encoder.layers)
    if len(answer.hidden_states) not in (count, count + 1):
        raise RuntimeError('Expected one state per layer, with or without the embedding output')
    shift = len(answer.hidden_states) - count      # 1 when the embedding output comes first
    rows = torch.tensor([i for i, doc in enumerate(batch) for _ in doc.index], device=DEVICE)
    columns = torch.tensor([token for doc in batch for token in doc.index], device=DEVICE)
    layers = [answer.last_hidden_state if depth == count else answer.hidden_states[depth - 1 + shift]
              for depth in depths]
    return torch.stack([layer[rows, columns] for layer in layers], dim=1)


def next_token_statistics(states, embedding, following, known):
    """For each token state: surprisal of the token that follows (0 when none) and entropy of the forecast."""
    surprisal, entropy = [], []
    for part, target, present in zip(states.split(LOGIT_ROWS), following.split(LOGIT_ROWS), known.split(LOGIT_ROWS)):
        log_probability = F.log_softmax(F.linear(part, embedding).float(), dim=-1)
        entropy.append(-(log_probability.exp() * log_probability).sum(-1))
        chosen = -log_probability.gather(1, target[:, None]).squeeze(1)
        surprisal.append(torch.where(present, chosen, torch.zeros_like(chosen)))
    return torch.cat(surprisal), torch.cat(entropy)


def token_features(encoder, batch, answer, ids, mask):
    """Mean final state over the word that ends at each stop, and scalar features of that word."""
    final = answer.last_hidden_state
    valid = mask.bool()
    known = torch.zeros_like(valid)
    known[:, :-1] = valid[:, 1:]
    following = torch.roll(ids, -1, dims=1)
    ahead, uncertainty = next_token_statistics(final[valid], encoder.embed_tokens.weight, following[valid], known[valid])
    surprisal = torch.zeros(ids.shape, dtype=torch.float32, device=DEVICE)   # of the token at this position
    entropy = torch.zeros_like(surprisal)
    step = torch.zeros_like(surprisal)
    step[valid], entropy[valid] = ahead, uncertainty
    surprisal[:, 1:] = step[:, :-1]
    rows = torch.tensor([i for i, doc in enumerate(batch) for _ in doc.index], device=DEVICE)
    ends = torch.tensor([token for doc in batch for token in doc.index], device=DEVICE)
    starts = torch.tensor([token for doc in batch for token in doc.word], device=DEVICE)
    chars = torch.tensor([value for doc in batch for value in doc.chars], device=DEVICE, dtype=torch.float32)
    before = (starts - 1).clamp_min(0)
    opened = (starts > 0)

    def span(values):       # sum of `values` over the tokens of each word
        running = values.cumsum(1)
        earlier = running[rows, before]
        return running[rows, ends] - torch.where(opened if earlier.ndim == 1 else opened[:, None], earlier,
                                                 torch.zeros_like(earlier))

    size = (ends - starts + 1).float()
    word_state = span(final.float()) / size[:, None]
    scalars = torch.stack((span(surprisal), surprisal[rows, ends], entropy[rows, ends], torch.log1p(chars), size), dim=1)
    return word_state, scalars


def run_batches(batches, work):
    """Apply `work` to every batch, halving any batch that does not fit in GPU memory.  Returns the splits."""
    queue, splits = list(reversed(batches)), 0
    while queue:
        batch = queue.pop()
        try:
            work(batch)
            continue
        except torch.cuda.OutOfMemoryError:
            if len(batch) == 1:
                raise
        if DEVICE == 'cuda':
            torch.cuda.empty_cache()
        queue.extend((batch[len(batch) // 2:], batch[:len(batch) // 2]))
        splits += 1
    return splits


def stop_rows(batch):
    return torch.tensor([doc.first + j for doc in batch for j in range(len(doc.index))], device=DEVICE)


@torch.no_grad()
def extract(encoder, documents, total, depths, pad_id, settings, tokens_too=False):
    """States at every stop.  With `tokens_too`, two more slots: the word-mean final state and scalar features."""
    slots = len(depths) + (2 if tokens_too else 0)
    cache = torch.zeros((total, slots, encoder.config.hidden_size), dtype=torch.bfloat16, device=DEVICE)
    numbers = torch.zeros((total, SCALARS), dtype=torch.float32, device=DEVICE)
    start, state = perf_counter(), {'tokens': 0, 'failure': None, 'said': perf_counter()}

    def read(batch):
        answer, ids, mask = forward(encoder, batch, pad_id)
        where = stop_rows(batch)
        cache[where, :len(depths)] = encode(encoder, batch, depths, pad_id, answer).to(cache.dtype)
        if tokens_too and state['failure'] is None:
            try:
                word_state, scalars = token_features(encoder, batch, answer, ids, mask)
                cache[where, len(depths)] = word_state.to(cache.dtype)
                numbers[where] = scalars
            except torch.cuda.OutOfMemoryError:
                raise               # a smaller batch may fit
            except Exception:       # keep the depth states; the arms that need token features are skipped
                state['failure'] = traceback.format_exc()
        state['tokens'] += sum(len(doc.ids) for doc in batch)
        if perf_counter() - state['said'] > 60:      # progress for whoever watches the log
            state['said'] = perf_counter()
            print(f"  read {state['tokens']} tokens, {state['tokens'] / (perf_counter() - start):.0f} tokens/s", flush=True)

    splits = run_batches(group(documents, settings['read_tokens'], settings['read_documents']), read)
    tokens, failure = state['tokens'], state['failure']
    record = {'documents': len(documents), 'tokens': tokens}
    if failure is not None:
        record['token_features_error'] = failure
    elif tokens_too:    # scalar features as z-scores over all stops, which uses no response
        centre, spread = numbers.mean(0), numbers.std(0).clamp_min(1e-6)
        cache[:, len(depths) + 1, :SCALARS] = ((numbers - centre) / spread).clamp(-8, 8).to(cache.dtype)
        record['scalar_mean'], record['scalar_sd'] = centre.tolist(), spread.tolist()
    if not all(bool(part.float().isfinite().all()) for part in cache.split(16384)):
        raise ArithmeticError('Nonfinite backbone states')
    seconds = perf_counter() - start
    return cache, {**record, 'seconds': seconds, 'tokens_per_second': tokens / seconds, 'batches_halved': splits}


@torch.no_grad()
def extract_places(encoder, documents, positions, depths, pad_id, settings):
    """States at the given token positions of each document, concatenated in document order: [places, depths, hidden]."""
    starts = np.cumsum([0] + [len(p) for p in positions])
    slot = {doc.key: (int(starts[i]), positions[i]) for i, doc in enumerate(documents)}
    cache = torch.zeros((int(starts[-1]), len(depths), encoder.config.hidden_size), dtype=torch.bfloat16, device=DEVICE)
    start, state = perf_counter(), {'tokens': 0, 'said': perf_counter()}
    count = len(encoder.layers)

    def read(batch):
        answer, _, _ = forward(encoder, batch, pad_id)
        shift = len(answer.hidden_states) - count
        rows = torch.tensor([i for i, doc in enumerate(batch) for _ in slot[doc.key][1]], device=DEVICE)
        columns = torch.tensor([t for doc in batch for t in slot[doc.key][1]], device=DEVICE)
        where = torch.tensor([slot[doc.key][0] + j for doc in batch for j in range(len(slot[doc.key][1]))], device=DEVICE)
        layers = [answer.last_hidden_state if depth == count else answer.hidden_states[depth - 1 + shift] for depth in depths]
        cache[where] = torch.stack([layer[rows, columns] for layer in layers], dim=1).to(cache.dtype)
        state['tokens'] += sum(len(doc.ids) for doc in batch)
        if perf_counter() - state['said'] > 60:
            state['said'] = perf_counter()
            print(f"  read {state['tokens']} tokens, {state['tokens'] / (perf_counter() - start):.0f} tokens/s", flush=True)

    splits = run_batches(group(documents, settings['read_tokens'], settings['read_documents']), read)
    if not all(bool(part.float().isfinite().all()) for part in cache.split(16384)):
        raise ArithmeticError('Nonfinite backbone states')
    seconds = perf_counter() - start
    return cache, {'documents': len(documents), 'tokens': state['tokens'], 'places': int(starts[-1]), 'seconds': seconds,
                   'batches_halved': splits}


@torch.no_grad()
def prefix_check(encoder, documents, depths, pad_id):
    """A state may depend only on the text up to its position: change or drop what follows and compare."""
    ordered = sorted((doc for doc in documents if len(doc.ids) >= 12), key=lambda doc: (len(doc.ids), doc.key))
    checks = []
    for position in np.linspace(0, len(ordered) - 1, 8).astype(int):
        doc = ordered[position]
        cut = len(doc.ids) // 2
        probe = tuple(range(cut))
        other = tuple(doc.ids[(cut + 3 + i) % len(doc.ids)] for i in range(len(doc.ids) - cut))
        variants = {'original': doc.ids, 'removed': doc.ids[:cut], 'replaced': doc.ids[:cut] + other}
        states = {name: encode(encoder, [Document(doc.key, ids, probe, 0)], depths, pad_id).float()
                  for name, ids in variants.items()}
        scale = states['original'].square().mean(-1).sqrt().clamp_min(1e-8)
        if ordered[-1].key != doc.key:   # the same document beside a longer one, padded on the right
            partner = Document(ordered[-1].key, ordered[-1].ids, (0,), 0)
            states['padded'] = encode(encoder, [partner, Document(doc.key, doc.ids, probe, 0)], depths, pad_id).float()[1:]
        for name in sorted(set(states) - {'original'}):
            error = (states[name] - states['original']).square().mean(-1).sqrt() / scale
            checks.append({'document': doc.key, 'tokens': len(doc.ids), 'prefix_tokens': cut, 'variant': name,
                           'max_relative_rms': float(error.max())})
    worst = max(check['max_relative_rms'] for check in checks if check['variant'] != 'padded')
    padded = max((check['max_relative_rms'] for check in checks if check['variant'] == 'padded'), default=0.0)
    if not (math.isfinite(worst) and math.isfinite(padded)) or worst > PREFIX_TOLERANCE or padded > PADDING_TOLERANCE:
        raise RuntimeError(f'A state changed when only later text or padding changed: {worst}, {padded}')
    return {'checks': checks, 'max_relative_rms': worst, 'tolerance': PREFIX_TOLERANCE,
            'max_relative_rms_padded': padded, 'padding_tolerance': PADDING_TOLERANCE}


class LowRank(nn.Module):
    """A frozen linear map plus a trainable low-rank update kept in FP32."""

    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)
        self.scale = alpha / rank

    def forward(self, values):
        out = self.base(values)
        return out + (self.up(self.down(values.float())) * self.scale).to(out.dtype)


def add_low_rank(encoder, rank, alpha):
    added = []
    for number, layer in enumerate(encoder.layers):
        for target in TARGETS:
            owner, name = target.split('.')
            parent = getattr(layer, owner, None)
            if parent is not None:
                setattr(parent, name, LowRank(getattr(parent, name), rank, alpha).to(DEVICE))
                added.append(f'{number}.{target}')
    wrapped = [module for module in encoder.modules() if isinstance(module, LowRank)]
    if not added or len(wrapped) != len(added):
        raise RuntimeError('Low-rank updates were not attached to the expected projections')
    return added, [p for module in wrapped for p in (module.down.weight, module.up.weight)]


def low_rank_state(encoder):
    return {name: value.detach().cpu().clone() for name, value in encoder.state_dict().items()
            if '.down.weight' in name or '.up.weight' in name}


def adapt(encoder, reader, tasks, documents, total, depths, pad_id, packet, settings, log):
    """Train low-rank updates in the backbone together with the fitted reader."""
    options = settings['adapt']
    rng = np.random.default_rng(options['seed'])
    torch.manual_seed(options['seed'])
    owner = np.empty(total, dtype=np.int64)
    for number, doc in enumerate(documents):
        owner[doc.first:doc.first + len(doc.index)] = number
    multiplier = endpoint_multipliers(packet, tasks, 'reliability', settings['fit']['floor'])
    per_source = {}
    for task in tasks:
        per_source[task.source] = per_source.get(task.source, 0) + 1
    coefficient = {task.name: multiplier[task.name] / (len(per_source) * per_source[task.source]) for task in tasks}
    rows, scale, row_doc, mass = {}, {}, {}, {}
    for task in tasks:
        fitting, held = split_rows(task, settings['fit'])
        everything = np.flatnonzero(task.role == 0)
        weight = dict(zip(everything.tolist(), weights(task, everything)))
        coordinates = task.coordinates.cpu().numpy()
        for part, chosen in (('fit', fitting), ('held', held)):
            where = owner[np.maximum(coordinates[chosen], 0)]
            if len(chosen) and not (np.where(coordinates[chosen] >= 0, where, where[:, :1]) == where[:, :1]).all():
                raise ValueError(f'A row of {task.name} spans several documents')
            w = np.asarray([weight[int(r)] for r in chosen], dtype=np.float64)
            rows[task.name, part], row_doc[task.name, part] = chosen, (where[:, 0] if len(chosen) else chosen)
            mass[task.name, part] = float(np.dot(task.trials[chosen], w)) if len(chosen) else 0.0
            scale[task.name, part] = torch.as_tensor(w, dtype=torch.float32, device=DEVICE)
    slot = torch.zeros(total, dtype=torch.long, device=DEVICE)

    def batch_terms(batch, part, train):
        """Sum over the batch's rows of weight x loss, per endpoint."""
        encoder.train(train)        # train mode only switches on the layer-by-layer recomputation set up below
        states = encode(encoder, batch, depths, pad_id)
        slot[stop_rows(batch)] = torch.arange(len(states), device=DEVICE)
        numbers = np.asarray([doc.first for doc in batch])
        present = np.isin(owner_first, numbers)
        terms = {}
        for task in tasks:
            chosen = np.flatnonzero(present[row_doc[task.name, part]]) if len(rows[task.name, part]) else ()
            if len(chosen):
                index = torch.as_tensor(rows[task.name, part][chosen], device=DEVICE)
                positions = task.coordinates[index]
                forecast = reader.read(task, states[slot[positions.clamp_min(0)]], positions >= 0)
                terms[task.name] = row_nll(task, forecast, task.response[index]).dot(
                    scale[task.name, part][torch.as_tensor(chosen, device=DEVICE)])
        return terms

    owner_first = np.asarray([doc.first for doc in documents])   # document number -> its first stop row
    used = {part: sorted({int(d) for task in tasks for d in row_doc[task.name, part]}) for part in ('fit', 'held')}
    fit_docs, held_docs = ([documents[i] for i in used[part]] for part in ('fit', 'held'))

    @torch.no_grad()
    def validation():
        reader.eval()
        totals = {}

        def add(batch):
            terms = {name: float(value) for name, value in batch_terms(batch, 'held', False).items()}
            for name, value in terms.items():
                totals[name] = totals.get(name, 0.0) + value

        run_batches(group(held_docs, settings['read_tokens'], settings['read_documents']), add)
        reader.train()
        return sum(coefficient[name] * value / mass[name, 'held'] for name, value in totals.items())

    added, low_rank = add_low_rank(encoder, options['rank'], options['alpha'])
    # Keeping every layer's activations for the backward pass did not fit on the L4, even for one document.
    # Each layer is therefore recomputed during the backward pass.  Transformers does this only in train mode,
    # which leaves the states unchanged as long as the backbone has no dropout; both are checked here.
    if getattr(encoder.config, 'attention_dropout', 0.0) or any(
            module.p > 0 for module in encoder.modules() if isinstance(module, nn.Dropout)):
        raise RuntimeError('The backbone has dropout, so train mode would change its states')
    encoder.gradient_checkpointing_enable()
    probe = sorted(fit_docs, key=lambda doc: len(doc.ids))[len(fit_docs) // 2:][:2]     # two documents of median length
    with torch.no_grad():
        encoder.eval()
        plain = encode(encoder, probe, depths, pad_id)
    encoder.train()
    recomputed = encode(encoder, probe, depths, pad_id)
    drift = float((recomputed.detach() - plain).norm() / plain.norm())
    encoder.eval()
    if not recomputed.requires_grad or not drift <= 1e-4:
        raise RuntimeError(f'Train mode changed the backbone states by {drift:.1e}, or no gradient reaches the updates')
    del plain, recomputed
    log(f'adapt: states in train mode with recomputed layers differ by {drift:.1e} from the plain forward', flush=True)
    head = [p for name, p in reader.named_parameters() if name.endswith('linear.weight')]
    projection = [p for name, p in reader.named_parameters() if name.startswith('projections') and name.endswith('weight')]
    rest = [p for name, p in reader.named_parameters()
            if not name.endswith('linear.weight') and not (name.startswith('projections') and name.endswith('weight'))]
    optimizer = torch.optim.AdamW([
        {'params': low_rank, 'lr': options['lr'], 'weight_decay': options['weight_decay']},
        {'params': projection, 'lr': options['reader_lr'], 'weight_decay': settings['fit']['weight_decay']},
        {'params': head, 'lr': options['reader_lr'], 'weight_decay': settings['fit']['head_weight_decay']},
        {'params': rest, 'lr': options['reader_lr'], 'weight_decay': 0.0}])
    rates = [group_['lr'] for group_ in optimizer.param_groups]
    trainable = low_rank + [p for p in reader.parameters()]

    def snapshot():
        return {'low_rank': low_rank_state(encoder),
                'reader': {name: value.detach().cpu().clone() for name, value in reader.state_dict().items()}}

    start = perf_counter()
    before = validation()
    best, kept, history = before, snapshot(), [{'step': 0, 'epoch': 0.0, 'validation': before, 'seconds': 0.0}]
    log(f'adapt: validation before {before:.4f}; {len(fit_docs)} fitting documents, {len(added)} adapted projections', flush=True)
    step, tokens, reason = 0, 0, 'epochs'
    reader.train()
    if DEVICE == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(options['epochs']):
        batches = group(fit_docs, options['tokens'], options['documents'], rng)
        checks = {len(batches) // 2, len(batches)}
        optimizer.zero_grad(set_to_none=True)
        for number, batch in enumerate(batches, 1):
            pending = [batch]
            while pending:
                part = pending.pop()
                try:
                    terms = batch_terms(part, 'fit', True)
                    if terms:
                        loss = sum(coefficient[name] * value / mass[name, 'fit'] for name, value in terms.items())
                        (loss * len(batches) / options['accumulate']).backward()
                except torch.cuda.OutOfMemoryError:
                    if len(part) == 1:
                        raise
                    optimizer.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    pending.extend((part[:len(part) // 2], part[len(part) // 2:]))
            tokens += sum(len(doc.ids) for doc in batch)
            if number % options['accumulate'] == 0 or number == len(batches):
                step += 1
                warm = min(1.0, step / options['warmup'])
                for group_, rate in zip(optimizer.param_groups, rates):
                    group_['lr'] = rate * warm
                nn.utils.clip_grad_norm_(trainable, options['clip'], error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if perf_counter() - start > options['seconds']:
                    reason, checks = 'time', {number}
            if number in checks:
                value, elapsed = validation(), perf_counter() - start
                history.append({'step': step, 'epoch': epoch + number / len(batches), 'validation': value,
                                'seconds': elapsed, 'tokens_per_second': tokens / elapsed})
                log(f'adapt: epoch {epoch + number / len(batches):.2f} step {step} validation {value:.4f} '
                    f'{tokens / elapsed:.0f} tokens/s {elapsed:.0f} s', flush=True)
                if value < best - 1e-5:
                    best, kept = value, snapshot()
                if reason == 'time':
                    break
        if reason == 'time':
            break
    encoder.eval()
    encoder.gradient_checkpointing_disable()
    encoder.load_state_dict(kept['low_rank'], strict=False)
    reader.load_state_dict(kept['reader'])
    reader.eval()
    record = {'validation_before': before, 'validation': best, 'history': history, 'steps': step, 'stop_reason': reason,
              'seconds': perf_counter() - start, 'adapted_projections': added, 'options': options,
              'low_rank_parameters': int(sum(p.numel() for p in low_rank)), 'recomputed_layers_state_drift': drift,
              'peak_cuda_reserved_bytes': torch.cuda.max_memory_reserved() if DEVICE == 'cuda' else None,
              'fitting_documents': len(fit_docs), 'validation_documents': len(held_docs)}
    return kept, record


def run(candidate, model, stimuli, output, protocol_sha256, settings):
    settings = read_json(settings)
    settings['fit'] = {**SETTINGS, **settings.get('fit', {})}
    output.mkdir(exist_ok=False)
    log = print
    started = perf_counter()
    documents, total = tokenize(model, stimuli, PACKET)
    lookup = {(doc.key, stop): doc.first + j for doc, row in zip(documents, stream_rows(PACKET / 'coordinates.jsonl'), strict=True)
              for j, stop in enumerate(row['stops'])}
    encoder, spec = load_backbone(model, candidate)
    depths = settings['depths']
    if depths[-1] != len(encoder.layers) or depths != sorted(set(depths)):
        raise ValueError('Depths must increase and end at the final layer')
    causality = {'frozen': prefix_check(encoder, documents, depths, spec['pad_id'])}
    log(f"prefix check: {causality['frozen']['max_relative_rms']:.2e} after later text changed, "
        f"{causality['frozen']['max_relative_rms_padded']:.2e} after padding", flush=True)
    tasks = load_tasks(PACKET, lookup, torch.device(DEVICE))
    if len(tasks) != 62:
        raise ValueError('Expected all 62 registered endpoints')
    phases = settings.get('phases', ['frozen', 'adapt'])
    starting, reading = None, {}
    if 'states' in phases:      # only the states at every stop, for fits elsewhere (protocol.md, "Four depths")
        cache, reading = extract(encoder, documents, total, depths, spec['pad_id'], settings)
        log(f"read {reading['tokens']} tokens in {reading['seconds']:.0f} s", flush=True)
        folder = output / 'states'
        folder.mkdir()
        rows = settings.get('state_rows', 8192)
        for part, start in enumerate(range(0, total, rows)):   # bfloat16 bits kept exactly as int16
            np.save(folder / f'part-{part:03}.npy', cache[start:start + rows].view(torch.int16).cpu().numpy())
        write_json(folder / 'index.json', {'positions': total, 'depths': depths, 'rows_per_part': rows,
                                           'dtype': 'bfloat16 bits as int16', 'order': 'coordinates.jsonl'})
        del cache
    if 'frozen' in phases:
        cache, reading = extract(encoder, documents, total, depths, spec['pad_id'], settings, tokens_too=True)
        log(f"read {reading['tokens']} tokens in {reading['seconds']:.0f} s ({reading['tokens_per_second']:.0f} tokens/s), "
            f"{reading['batches_halved']} batches halved", flush=True)
        count = len(depths)
        views = {'final': (slice(count - 1, count), 0), 'all': (slice(0, count), 0),
                 'final+tokens': (slice(count - 1, count + 2), SCALARS), 'all+tokens': (slice(0, count + 2), SCALARS)}
        # Required arms first; an optional arm is skipped when the job's time budget is nearly used.
        for name, arm in sorted(settings['arms'].items(), key=lambda item: bool(item[1].get('optional'))):
            if arm['depths'].endswith('+tokens') and 'token_features_error' in reading:
                log(f'{name} skipped: token features failed', flush=True)
                continue
            if arm.get('optional') and perf_counter() - started > settings['budget_seconds'] - 600:
                log(f'{name} skipped: no time left', flush=True)
                continue
            slots, scalars = views[arm['depths']]
            view = cache[:, slots, :]
            for seed in arm['seeds']:
                log(f'{name} seed {seed}', flush=True)
                reader, record = fit(tasks, view, PACKET, weighting=arm['weighting'],
                                     separate_sources=arm['separate_sources'], seed=seed,
                                     settings={**settings['fit'], 'scalars': scalars}, log=lambda *a, **k: None)
                target = output / f'{name}-{seed}'
                target.mkdir()
                write_forecasts(reader, view, tasks, target / 'predictions.npz')
                torch.save({key: value.cpu() for key, value in reader.state_dict().items()}, target / 'reader.pt')
                write_json(target / 'fitting.json', clean(record))
                log(f"  {record['steps']} steps, selected {record['selected_step']}, validation {record['validation']:.4f}, "
                    f"{record['seconds']:.0f} s", flush=True)
                if (name, seed) == (settings['adapt']['start_arm'], settings['adapt']['start_seed']):
                    starting = reader
        view = None             # the arm's view shares storage with the cache
        del cache
        if DEVICE == 'cuda':
            torch.cuda.empty_cache()
    if 'sharing' in phases:     # the sharing fits of one seed on four depths (protocol.md, "Four depths")
        from research.reader_agreement import shared_space
        cache, reading = extract(encoder, documents, total, depths, spec['pad_id'], settings)
        log(f"read {reading['tokens']} tokens in {reading['seconds']:.0f} s", flush=True)
        cache = cache.float()
        plan = settings['sharing']
        until = lambda: perf_counter() - started > settings['budget_seconds'] - settings['closing_seconds']
        for name, share in plan['fits']:
            shared_space.run(output / 'sharing', name, share, plan['seed'], shared_space.TARGETS, torch.device(DEVICE),
                             cache=cache, lookup=lookup, packet=PACKET, until=until)
            log(f'sharing {name} {share} finished or stopped', flush=True)
        del cache
    if 'window' in phases:      # protocol.md, "Reading a short window of recent words"
        plan = settings['window']
        widest = max(width for _, width in plan['arms'])
        positions, table = window_plan([doc.index for doc in documents], [doc.ends for doc in documents], widest)
        firsts = np.cumsum([0] + [len(doc.index) for doc in documents])[:-1]
        if len(table) != total or any(doc.first != int(first) for doc, first in zip(documents, firsts)):
            raise ValueError('The window table does not follow the packet order')
        cache, reading = extract_places(encoder, documents, positions, depths, spec['pad_id'], settings)
        reading['stops_with_full_window'] = int((table[:, 1:] >= 0).all(1).sum())
        log(f"read {reading['tokens']} tokens, {reading['places']} places in {reading['seconds']:.0f} s", flush=True)
        encoder.to('cpu')       # room on the GPU; the projection reads bfloat16 states as float32
        torch.cuda.empty_cache()
        window = torch.as_tensor(table, device=DEVICE)
        stops = cache[window[:, 0]]             # the layers reader reads the stop alone
        rng = np.random.default_rng(0)
        sample = torch.as_tensor(rng.choice(total, size=min(total, 4000), replace=False), device=DEVICE)
        for name, width in plan['arms']:
            for seed in plan['seeds']:
                if perf_counter() - started > settings['budget_seconds'] - settings['closing_seconds']:
                    log(f'{name} seed {seed} not run: no time left', flush=True)
                    continue
                log(f'{name} seed {seed}', flush=True)
                if width == 0:
                    reader, record = fit(tasks, stops, PACKET, weighting='reliability', seed=seed,
                                         settings=settings['fit'], log=lambda *a, **k: None)
                    view = stops
                else:
                    build = lambda tasks, cache, fit_settings, width=width: WindowReader(
                        tasks, window, len(depths), cache.shape[-1], fit_settings, width)
                    reader, record = fit(tasks, cache, PACKET, weighting='reliability', seed=seed,
                                         settings=settings['fit'], log=lambda *a, **k: None, build=build)
                    view = cache
                    record['window'] = reader.summary(cache, sample)
                target = output / f'{name}-{seed}'
                target.mkdir()
                write_forecasts(reader, view, tasks, target / 'predictions.npz')
                torch.save({key: value.cpu() for key, value in reader.state_dict().items()}, target / 'reader.pt')
                write_json(target / 'fitting.json', clean(record))
                log(f"  {record['steps']} steps, selected {record['selected_step']}, validation {record['validation']:.4f}, "
                    f"{record['seconds']:.0f} s", flush=True)
        del cache, stops
        if 'adapt' in phases:
            encoder.to(DEVICE)
    if 'adapt' in phases:
        try:
            if starting is None:    # a separate job: the fitted reader of the starting arm comes with the payload
                starting = Reader(tasks, len(depths), encoder.config.hidden_size, settings['fit']).to(DEVICE)
                starting.load_state_dict(torch.load(settings['adapt']['reader'], map_location=DEVICE, weights_only=True))
            # Leave room for the final read, the forecasts and the transfer inside the job's time budget.
            closing = max(settings['closing_seconds'], 1.3 * reading.get('seconds', 0.0) + 300)
            room = settings['budget_seconds'] - (perf_counter() - started) - closing
            settings['adapt']['seconds'] = min(settings['adapt']['seconds'], room)
            if settings['adapt']['seconds'] < settings['adapt'].get('minimum_seconds', 600):
                raise TimeoutError('No time left to adapt the backbone')
            kept, record = adapt(encoder, starting, tasks, documents, total, depths, spec['pad_id'], PACKET, settings, log)
            causality['adapted'] = prefix_check(encoder, documents, depths, spec['pad_id'])
            log(f"prefix check after adaptation: {causality['adapted']['max_relative_rms']:.2e}", flush=True)
            cache, record['reading'] = extract(encoder, documents, total, depths, spec['pad_id'], settings)
            target = output / 'adapted'
            target.mkdir()
            write_forecasts(starting, cache, tasks, target / 'predictions.npz')
            torch.save({**kept, 'rank': settings['adapt']['rank'], 'alpha': settings['adapt']['alpha'], 'depths': depths,
                        'targets': list(TARGETS), 'revision': spec['revision']}, target / 'adapted.pt')
            write_json(target / 'fitting.json', clean(record))
        except Exception:
            if 'frozen' not in phases:      # nothing else to return from this job
                raise
            (output / 'adapted-error.txt').write_text(traceback.format_exc(), encoding='utf-8')
            log(traceback.format_exc(), flush=True)
    write_json(output / 'causality.json', clean({**causality, 'reading': reading}))
    import transformers
    write_json(output / 'seal.json', {
        'protocol_sha256': protocol_sha256, 'revision': spec['revision'],
        'gpu': torch.cuda.get_device_name(0) if DEVICE == 'cuda' else DEVICE,
        'torch': torch.__version__, 'transformers': transformers.__version__, 'precision': 'float32 backbone and readers; cached states stored as bfloat16',
        'documents': len(documents), 'positions': total, 'depths': depths, 'settings': settings,
        'stimuli_sha256': digest(Path(stimuli)), 'index_sha256': digest(PACKET / 'index.json'),
        'development_rows_used_for_fitting_or_selection': False, 'seconds': perf_counter() - started,
        'files_sha256': {path.relative_to(output).as_posix(): digest(path)
                         for path in sorted(output.rglob('*')) if path.is_file()}})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate', choices=('qwen',), required=True)
    for name in ('model', 'stimuli', 'output', 'settings'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--protocol-sha256', required=True)
    run(**vars(parser.parse_args()))
