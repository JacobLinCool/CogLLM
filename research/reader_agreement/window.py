"""A reader that also looks at the states of the few words before each stop (protocol.md, "Reading a short window").

Each place of the window, the stop and its earlier word ends, passes through the shared projection.  The earlier
places are pooled by a softmax over a learned score plus a learned value per distance, mapped by a matrix that
starts at zero, and added to the stop's projected vector.  Nothing after the stop is read.
"""

import re

import numpy as np
import torch
from torch import nn

from research.reader_agreement.joint import Projection, head


EAST_ASIAN = re.compile('[぀-ヿ㐀-鿿豈-﫿]')


def word_ends(text, offsets):
    """Token positions where a word ends: followed by whitespace or the end, or ending in a Chinese or Japanese character."""
    ends = []
    for i, (left, right) in enumerate(offsets):
        if left >= right:
            continue
        if right >= len(text) or text[right].isspace() or EAST_ASIAN.match(text[right - 1]):
            ends.append(i)
    return ends


def window_plan(stops_by_document, ends_by_document, width):
    """For each document, the token positions to read, and for each stop the places of its window.

    Returns `positions` (per document, sorted token positions) and `window` ([stops, 1 + width] of indices into
    the concatenated positions, −1 where a stop has fewer earlier words).  Column 0 is the stop itself; column j
    is the j-th word end before it.
    """
    positions, rows, base = [], [], 0
    for stops, ends in zip(stops_by_document, ends_by_document, strict=True):
        ends = np.asarray(ends, dtype=np.int64)
        places = []
        for token in stops:
            earlier = ends[ends < token][::-1][:width]
            places.append([token, *earlier.tolist()])
        wanted = sorted({p for place in places for p in place})
        where = {p: base + i for i, p in enumerate(wanted)}
        for place in places:
            rows.append([where[p] for p in place] + [-1] * (1 + width - len(place)))
        positions.append(wanted)
        base += len(wanted)
    return positions, np.asarray(rows, dtype=np.int64)


class WindowReader(nn.Module):
    """The layers reader with a pooled window of earlier word ends.  `window`: [stops, 1 + width] into the cache."""

    def __init__(self, tasks, window, depths, hidden, settings, width=None):
        super().__init__()
        size = settings['width']
        self.register_buffer('window', window if width is None else window[:, :1 + width], persistent=False)
        places = self.window.shape[1] - 1
        self.projections = nn.ModuleDict({'p_shared': Projection(depths, hidden, settings)})
        self.heads = nn.ModuleDict({task.name: head(task, size) for task in tasks})
        # Names end in "linear" so the trainer gives them the weight decay of the heads.
        self.score_linear = nn.Linear(size, 1, bias=False)
        self.distance_linear = nn.Linear(places, 1, bias=False)
        self.mix_linear = nn.Linear(size, size, bias=False)
        nn.init.zeros_(self.score_linear.weight)
        nn.init.zeros_(self.distance_linear.weight)
        nn.init.zeros_(self.mix_linear.weight)

    def vectors(self, cache, stops):
        """[..., width] for stops given as rows of the window table."""
        places = self.window[stops]                                    # [..., 1 + k]
        flat = places.reshape(-1)
        present = flat >= 0
        unique, inverse = torch.unique(flat.clamp_min(0), return_inverse=True)
        projected = self.projections['p_shared'](cache[unique])[inverse]   # each place projected once per call
        projected = projected.reshape(*places.shape, -1)
        current, earlier = projected[..., 0, :], projected[..., 1:, :]
        valid = present.reshape(places.shape)[..., 1:]
        score = self.score_linear(earlier).squeeze(-1) + self.distance_linear.weight[0]
        score = score.masked_fill(~valid, float('-inf'))
        weight = torch.softmax(score, dim=-1).nan_to_num(0.0)           # a stop with no earlier word pools nothing
        pooled = (weight[..., None] * earlier).sum(-2)
        return current + self.mix_linear(pooled)

    def by_observation(self, task, cache, rows):
        positions = task.coordinates[rows]
        return self.heads[task.name](self.vectors(cache, positions.clamp_min(0)), positions >= 0)

    @torch.no_grad()
    def summary(self, cache, sample):
        """How the fitted window behaves: size of the map and distance values, and the spread of the pooling."""
        places = self.window[sample]
        valid = places[:, 1:] >= 0
        projected = self.projections['p_shared'](cache[places.clamp_min(0)])
        score = self.score_linear(projected[:, 1:]).squeeze(-1) + self.distance_linear.weight[0]
        weight = torch.softmax(score.masked_fill(~valid, float('-inf')), dim=-1).nan_to_num(0.0)
        full = valid.all(-1)
        entropy = -(weight[full] * weight[full].clamp_min(1e-12).log()).sum(-1)
        return {'distance_values': self.distance_linear.weight[0].tolist(),
                'mix_frobenius': float(self.mix_linear.weight.norm()),
                'pooling_entropy_over_even': float(entropy.mean() / np.log(places.shape[1] - 1)) if full.any() else None,
                'mean_weight_by_distance': weight[full].mean(0).tolist() if full.any() else None,
                'stops_sampled': int(len(sample))}
