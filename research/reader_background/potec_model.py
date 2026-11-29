"""An optional background input, tested on PoTeC by leaving one textbook volume out.  See protocol.md.

Three readers share the released reader's input (layer norm, one map per depth into 64 values, tanh):
text only; plus a learned offset per reader group; plus a group-specific linear term on the 64 values.
Without background the offset and interaction terms are left out, so one reader serves both uses.

    python -m research.reader_background.potec_model
"""

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from research.reader_background.differences import CACHE, POTEC_VOLUME, potec_rows


STATES = CACHE / 'potec/states.npz'
OUT = Path('research/results/reader-background/potec-model.json')
GROUPS = [(m, l) for m in (False, True) for l in ('undergraduate', 'graduate')]   # (discipline matches, level)
VARIANTS = ('text', 'offset', 'interaction')
SEEDS = (1729, 2718)
SETTINGS = {'width': 64, 'input_dropout': 0.5, 'lr': 1e-3, 'weight_decay': 1.0, 'head_weight_decay': 4.0,
            'steps': 4000, 'check_every': 25, 'patience': 40}
DRAWS = 2000


def load():
    archive = np.load(STATES)
    texts = sorted({key.split('.')[0] for key in archive.files})
    index, states, volume = {}, [], []
    for text in texts:
        for k, (s, w) in enumerate(archive[f'{text}.keys']):
            index[(text, int(s), int(w))] = len(states)
            states.append(archive[f'{text}.states'][k])
            volume.append(POTEC_VOLUME[text])
    # Per word and group: log FPRT sum, sum of squares, count; regressions and readers.
    stats = np.zeros((len(states), len(GROUPS), 5))
    for row in potec_rows():
        unit = index[(row['text_id'], int(row['sent_index_in_text']), int(row['word_index_in_sent']))]
        group = GROUPS.index((row['reader_discipline_numeric'] == row['text_domain_numeric'],
                              'graduate' if row['level_of_studies_numeric'] == '1' else 'undergraduate'))
        fprt = float(row['FPRT'])
        if fprt > 0:
            y = math.log(fprt)
            stats[unit, group, :3] += (y, y * y, 1)
        stats[unit, group, 3:] += (float(row['FPReg']), 1)
    return np.stack(states), np.asarray(volume), stats


class Reader(nn.Module):
    def __init__(self, variant, settings):
        super().__init__()
        width = settings['width']
        self.variant = variant
        self.maps = nn.ModuleList(nn.Linear(2048, width, bias=False) for _ in range(4))
        for layer in self.maps:
            nn.init.normal_(layer.weight, std=2048 ** -0.5)
        self.bias = nn.Parameter(torch.zeros(width))
        self.drop = nn.Dropout(settings['input_dropout'])
        self.head = nn.Linear(width, 2)                       # mean log FPRT, regression logit
        self.log_sigma = nn.Parameter(torch.zeros(()))
        self.offset = nn.Parameter(torch.zeros(len(GROUPS), 2))
        self.interaction = nn.Parameter(torch.zeros(len(GROUPS), width, 2))

    def forward(self, states):
        """Returns [words, 1 + groups, 2]: without background first, then each group."""
        x = self.drop(F.layer_norm(states, states.shape[-1:]))
        z = torch.tanh((sum(layer(x[:, d]) for d, layer in enumerate(self.maps)) + self.bias) / 2)
        base = self.head(z)
        out = [base]
        for g in range(len(GROUPS)):
            value = base
            if self.variant in ('offset', 'interaction'):
                value = value + self.offset[g]
            if self.variant == 'interaction':
                value = value + z @ self.interaction[g]
            out.append(value)
        return torch.stack(out, dim=1)


def losses(prediction, stats, sigma):
    """Per-reader negative log likelihood of log FPRT (Gaussian) and of first-pass regression (binomial),
    summed over the rows given; `prediction` [words, groups, 2], `stats` [words, groups, 5]."""
    s, ss, n, k, m = (stats[..., i] for i in range(5))
    mu, logit = prediction[..., 0], prediction[..., 1]
    squared = ss - 2 * mu * s + n * mu * mu
    gaussian = 0.5 * n * math.log(2 * math.pi) + n * torch.log(sigma) + squared / (2 * sigma * sigma)
    binomial = -(k * F.logsigmoid(logit) + (m - k) * F.logsigmoid(-logit))
    return gaussian.sum(), n.sum(), binomial.sum(), m.sum()


def objective(model, prediction, stats):
    pooled = stats.sum(1, keepdim=True)
    sigma = model.log_sigma.exp()
    g1, n1, b1, m1 = losses(prediction[:, 1:], stats, sigma)
    g0, n0, b0, m0 = losses(prediction[:, :1], pooled, sigma)
    # Half the weight on the forecasts with background, half on those without.
    return 0.5 * (g1 / n1 + b1 / m1) + 0.5 * (g0 / n0 + b0 / m0)


def fit(variant, seed, states, stats, train, valid, settings=SETTINGS):
    torch.manual_seed(seed)
    model = Reader(variant, settings)
    decay = {'maps': settings['weight_decay'], 'bias': 0.0, 'head': settings['head_weight_decay'],
             'log_sigma': 0.0, 'offset': settings['head_weight_decay'], 'interaction': settings['head_weight_decay']}
    groups = defaultdict(list)
    for name, p in model.named_parameters():
        groups[decay[name.split('.')[0]]].append(p)
    optimizer = torch.optim.AdamW([{'params': p, 'weight_decay': w} for w, p in groups.items()], lr=settings['lr'])
    xs, ys = torch.from_numpy(states[train]), torch.from_numpy(stats[train])
    xv, yv = torch.from_numpy(states[valid]), torch.from_numpy(stats[valid])
    best, best_state, since, step = float('inf'), None, 0, 0
    for step in range(1, settings['steps'] + 1):
        model.train()
        loss = objective(model, model(xs), ys)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % settings['check_every'] == 0:
            model.eval()
            with torch.no_grad():
                value = float(objective(model, model(xv), yv))
            if value < best:
                best, best_state, since = value, {k: v.clone() for k, v in model.state_dict().items()}, 0
            else:
                since += 1
                if since >= settings['patience']:
                    break
    model.load_state_dict(best_state)
    model.eval()
    return model, {'steps': step, 'validation': best}


def evaluate(forecasts, states, stats, volume, sigma_of):
    """Held-out measures, overall and per volume, for paired resampling of volumes."""
    volumes = sorted(set(volume))
    per = {}
    for v in volumes + ['all']:
        rows = np.flatnonzero(volume == v) if v != 'all' else np.arange(len(volume))
        st, pr = torch.from_numpy(stats[rows]), torch.from_numpy(forecasts[rows])
        g, n, b, m = losses(pr[:, 1:], st, torch.from_numpy(sigma_of[rows])[:, None])
        per[v] = {'gaussian': float(g), 'n': float(n), 'binomial': float(b), 'm': float(m)}
    return per


def difference_correlation(forecasts, stats, rows):
    """Observed and forecast (discipline match − no match) per word, readers pooled over level of study."""
    out = {}
    for measure, (num, den) in {'log_fprt': (0, 2), 'regression': (3, 4)}.items():
        obs, pred = [], []
        for w in rows:
            match, other = stats[w, 2:], stats[w, :2]
            if match[:, den].sum() < 2 or other[:, den].sum() < 2:
                continue
            obs.append(match[:, num].sum() / match[:, den].sum() - other[:, num].sum() / other[:, den].sum())
            f = forecasts[w, 1:, 0] if measure == 'log_fprt' else 1 / (1 + np.exp(-forecasts[w, 1:, 1]))
            weights = stats[w, :, den]
            pred.append((f[2:] * weights[2:]).sum() / weights[2:].sum() - (f[:2] * weights[:2]).sum() / weights[:2].sum())
        out[measure] = (np.asarray(obs), np.asarray(pred))
    return out


def group_mean_correlation(forecasts, stats, rows):
    out = {}
    for measure, (num, den) in {'log_fprt': (0, 2), 'regression': (3, 4)}.items():
        keep = stats[rows, :, den] >= 2
        obs = (stats[rows, :, num] / np.maximum(stats[rows, :, den], 1))[keep]
        f = forecasts[rows, 1:, 0] if measure == 'log_fprt' else 1 / (1 + np.exp(-forecasts[rows, 1:, 1]))
        out[measure] = float(np.corrcoef(obs, f[keep])[0, 1])
    return out


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and a.std() > 0 and b.std() > 0 else float('nan')


if __name__ == '__main__':
    torch.set_num_threads(8)
    states, volume, stats = load()
    volumes = sorted(set(volume))
    results, cross = {}, {}
    for variant in VARIANTS:
        for seed in SEEDS:
            forecasts = np.zeros((len(states), 1 + len(GROUPS), 2))
            sigma_of = np.zeros(len(states))
            runs = []
            for i, held in enumerate(volumes):
                check = volumes[(i + 1) % len(volumes)]
                train = np.flatnonzero((volume != held) & (volume != check))
                valid = np.flatnonzero(volume == check)
                model, record = fit(variant, seed, states, stats, train, valid)
                rows = np.flatnonzero(volume == held)
                with torch.no_grad():
                    forecasts[rows] = model(torch.from_numpy(states[rows])).numpy()
                sigma_of[rows] = float(model.log_sigma.exp().detach())
                runs.append({'held_out': held, 'stopping_volume': check, **record})
            cross[(variant, seed)] = (forecasts, sigma_of)
            per = evaluate(forecasts, states, stats, volume, sigma_of)
            diffs = difference_correlation(forecasts, stats, np.arange(len(states)))
            results[f'{variant}-{seed}'] = {
                'runs': runs,
                'loss_per_reader': {'log_fprt': per['all']['gaussian'] / per['all']['n'],
                                    'regression': per['all']['binomial'] / per['all']['m']},
                'group_mean_correlation': group_mean_correlation(forecasts, stats, np.arange(len(states))),
                'difference_correlation': {k: corr(*v) for k, v in diffs.items()},
                'per_volume': {k: v for k, v in per.items() if k != 'all'}}
            print(variant, seed, json.dumps({k: results[f'{variant}-{seed}'][k] for k in
                                             ('loss_per_reader', 'group_mean_correlation', 'difference_correlation')}),
                  flush=True)
    # Paired differences of the per-reader loss, resampling volumes.
    rng = np.random.default_rng(1729)
    draws = [rng.integers(0, len(volumes), len(volumes)) for _ in range(DRAWS)]
    paired = {}
    for a, b in (('offset', 'text'), ('interaction', 'offset'), ('interaction', 'text')):
        for seed in SEEDS:
            pa, pb = results[f'{a}-{seed}']['per_volume'], results[f'{b}-{seed}']['per_volume']
            for measure, (num, den) in {'log_fprt': ('gaussian', 'n'), 'regression': ('binomial', 'm')}.items():
                def value(take):
                    vs = [volumes[t] for t in take]
                    return (sum(pa[v][num] for v in vs) - sum(pb[v][num] for v in vs)) / sum(pa[v][den] for v in vs)
                point = value(range(len(volumes)))
                sample = [value(t) for t in draws]
                paired[f'{a} − {b}, {measure}, seed {seed}'] = {
                    'difference': point, 'interval': np.percentile(sample, [2.5, 97.5]).tolist()}
            # Correlation of forecast and observed group differences, with a volume-resampled interval.
            forecasts = cross[(a, seed)][0]
            for measure in ('log_fprt', 'regression'):
                samples = []
                for take in draws[:500]:
                    rows = np.concatenate([np.flatnonzero(volume == volumes[t]) for t in take])
                    o, p = difference_correlation(forecasts, stats, rows)[measure]
                    samples.append(corr(o, p))
                paired[f'{a}: difference correlation interval, {measure}, seed {seed}'] = \
                    np.nanpercentile(samples, [2.5, 97.5]).tolist()
    results['paired'] = paired
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=1) + '\n', encoding='utf-8')
    for key, value in paired.items():
        print(key, value)
