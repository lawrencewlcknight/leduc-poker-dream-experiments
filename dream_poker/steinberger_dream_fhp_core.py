"""Released DREAM Flop3Holdem networks without a PokerRL dependency.

Adapted from Eric Steinberger's DREAM revision
d2c5e31da09b26103051c58f5040399987668bbd and its vendored PokerRL.
The actor takes [own range index, public79]; the privileged baseline takes
[seat-0 range index, seat-1 range index, public79]. Both return three masked
dueling action values. Card IDs are rank * 4 + suit; two-card range indices
enumerate increasing card pairs in lexicographic order. Public indices 22:31
contain three board cards, each represented by rank, suit, and card ID.

Copyright (c) 2019--2020 Eric Steinberger. MIT licensed.
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
"""
from __future__ import annotations

from itertools import combinations

import torch
from torch import Tensor, nn

from .steinberger_dream_core import (
    DreamLayerNorm, _CardGroupEmb, _DuelingNet,
    make_adam, regret_matching, weighted_regret_loss,
)

AUTHOR_COMMIT = "d2c5e31da09b26103051c58f5040399987668bbd"
PUBLIC_FEATURE_SIZE = 79
ACTOR_FEATURE_SIZE = 80
BASELINE_FEATURE_SIZE = 81
RANGE_SIZE = 1326
BOARD_START = 22
BOARD_STOP = 31


class DreamFHPCardEmbedding(nn.Module):
    """Separate native private/flop rank, suit, and card embedding groups."""

    def __init__(self, dim=64):
        super().__init__()
        self.card_embs = nn.ModuleList([
            _CardGroupEmb(dim, n_ranks=13, n_suits=4, suits_matter=True)
            for _ in range(2)
        ])
        self.out_size = 2 * dim
        # Native LUT data are not parameters or state_dict entries. A
        # nonpersistent buffer keeps that contract and follows device moves.
        self.register_buffer(
            "_range_idx_to_cards",
            torch.tensor(list(combinations(range(52), 2)), dtype=torch.long),
            persistent=False,
        )

    def forward(self, public: Tensor, ranges: Tensor) -> Tensor:
        cards = self._range_idx_to_cards[ranges.long()]
        private = self.card_embs[0](cards // 4, cards % 4, cards)
        board = public[:, BOARD_START:BOARD_STOP].round().long()
        flop = self.card_embs[1](board[:, 0::3], board[:, 1::3], board[:, 2::3])
        return torch.cat([private, flop], dim=1)


class _DreamFHPBody(nn.Module):
    def __init__(self, dim=64, *, baseline=False, deep=True, normalize=True, dropout=0.):
        super().__init__()
        self.baseline, self.deep, self.normalize = baseline, deep, normalize
        self.dropout = nn.Dropout(p=dropout)
        self.card_emb = DreamFHPCardEmbedding(dim)
        card_size = self.card_emb.out_size * (2 if baseline else 1)
        history_size = PUBLIC_FEATURE_SIZE - (BOARD_STOP - BOARD_START)
        if deep:
            self.cards_fc_1 = nn.Linear(card_size, dim * 3)
            self.cards_fc_2 = nn.Linear(dim * 3, dim * 3)
            self.cards_fc_3 = nn.Linear(dim * 3, dim)
            self.history_1 = nn.Linear(history_size, dim)
            self.history_2 = nn.Linear(dim, dim)
            self.comb_1 = nn.Linear(2 * dim, dim)
            self.comb_2 = nn.Linear(dim, dim)
        else:
            self.layer_1 = nn.Linear(card_size + history_size, dim)
            self.layer_2 = nn.Linear(dim, dim)
            self.layer_3 = nn.Linear(dim, dim)
        if normalize:
            self.norm = DreamLayerNorm(dim)

    def forward(self, features: Tensor) -> Tensor:
        offset = 2 if self.baseline else 1
        if features.ndim != 2 or features.shape[1] != PUBLIC_FEATURE_SIZE + offset:
            raise ValueError("DREAM expects a batch of packed FHP features")
        public = features[:, offset:]
        history = torch.cat([public[:, :BOARD_START], public[:, BOARD_STOP:]], dim=-1)
        if self.baseline:
            embeddings = []
            for seat in (0, 1):
                ranges = features[:, seat].long()
                embedded = self.card_emb(public, torch.where(ranges == 8888, 0, ranges))
                embeddings.append(torch.where((ranges == 8888).unsqueeze(1),
                                               torch.full_like(embedded, -1), embedded))
            cards = torch.cat(embeddings, dim=-1)
        else:
            cards = self.card_emb(public, features[:, 0].long())

        def activation(value):
            return self.dropout(torch.relu(value)) if self.dropout.p > 0 else torch.relu(value)

        if self.deep:
            cards = activation(self.cards_fc_1(cards))
            cards = activation(self.cards_fc_2(cards) + cards)
            cards = activation(self.cards_fc_3(cards))
            history = activation(self.history_1(history))
            history = activation(self.history_2(history) + history)
            value = activation(self.comb_1(torch.cat([cards, history], dim=-1)))
            value = activation(self.comb_2(value) + value)
        else:
            value = activation(self.layer_1(torch.cat([history, cards], dim=-1)))
            value = activation(self.layer_2(value) + value)
            value = activation(self.layer_3(value) + value)
        return self.norm(value) if self.normalize else value


class _DreamFHPDuelingNet(_DuelingNet):
    def __init__(self, dim=64, *, baseline=False, deep=True, normalize=True, dropout=0.):
        # Construct the FHP body directly: constructing then replacing a Leduc
        # body would consume random numbers and change native initialization.
        nn.Module.__init__(self)
        self._mpm = _DreamFHPBody(dim, baseline=baseline, deep=deep,
                                  normalize=normalize, dropout=dropout)
        self._adv_layer = nn.Linear(dim, dim)
        self._state_v_layer = nn.Linear(dim, dim)
        self._adv = nn.Linear(dim, 3)
        self._v = nn.Linear(dim, 1)

    def forward(self, features: Tensor, masks: Tensor) -> Tensor:
        return super().forward(features, masks)


class DreamFHPAdvantageNet(_DreamFHPDuelingNet):
    def __init__(self, dim=64, *, deep=True, normalize=True, dropout=0.):
        super().__init__(dim, deep=deep, normalize=normalize, dropout=dropout)


class DreamFHPBaselineNet(_DreamFHPDuelingNet):
    """Player-0 action values conditioned on both players' private hands."""

    def __init__(self, dim=64, *, deep=True, normalize=True, dropout=0.):
        super().__init__(dim, baseline=True, deep=deep, normalize=normalize, dropout=dropout)


__all__ = ["DreamFHPAdvantageNet", "DreamFHPBaselineNet", "DreamFHPCardEmbedding",
           "PUBLIC_FEATURE_SIZE", "ACTOR_FEATURE_SIZE", "BASELINE_FEATURE_SIZE",
           "RANGE_SIZE", "regret_matching", "weighted_regret_loss", "make_adam"]
