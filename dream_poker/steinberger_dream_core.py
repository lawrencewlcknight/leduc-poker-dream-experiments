"""DREAM's released feedforward Leduc networks, without a PokerRL dependency.

Adapted from Eric Steinberger's DREAM, revision
d2c5e31da09b26103051c58f5040399987668bbd, including its vendored PokerRL.
The advantage and baseline both use DuelingQNet; the separately distributed
AdvantageNet class is not the network selected by the released experiment.
Actor features are [own range index, public observation]; baseline features
are [seat-0 range index, seat-1 range index, public observation].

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

import torch
from torch import Tensor, nn

AUTHOR_COMMIT = "d2c5e31da09b26103051c58f5040399987668bbd"
PUBLIC_FEATURE_SIZE = 57
ACTOR_FEATURE_SIZE = 58
BASELINE_FEATURE_SIZE = 59


class DreamLayerNorm(nn.Module):
    """Author sample-standard-deviation normalization, affine, epsilon outside."""
    def __init__(self, dim, eps=1e-7):
        super().__init__()
        self.a = nn.Parameter(torch.ones(dim))
        self.b = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, value):
        return self.a * (value - value.mean(-1, keepdim=True)) / (
            value.std(-1, keepdim=True, correction=1) + self.eps) + self.b


class _CardGroupEmb(nn.Module):
    def __init__(self, dim, *, n_ranks=3, n_suits=2, suits_matter=False):
        super().__init__()
        self._dim = dim
        self.suits_matter = suits_matter
        self.rank = nn.Embedding(n_ranks, dim)
        if suits_matter:
            self.suit = nn.Embedding(n_suits, dim)
            self.card = nn.Embedding(n_ranks * n_suits, dim)

    def forward(self, ranks, suits, cards):
        batch, count = cards.shape
        ranks = ranks.reshape(-1)
        embedded = self.rank(ranks.clamp(min=0)) * ranks.ge(0).unsqueeze(1).to(torch.float32)
        if self.suits_matter:
            suits, cards = suits.reshape(-1), cards.reshape(-1)
            embedded += (
                self.card(cards.clamp(min=0)) * cards.ge(0).unsqueeze(1).to(torch.float32)
                + self.suit(suits.clamp(min=0)) * suits.ge(0).unsqueeze(1).to(torch.float32))
        return embedded.view(batch, count, -1).sum(1)


class DreamCardEmbedding(nn.Module):
    """Native rank/suit/card embedding mechanics, configured for StandardLeduc.

Leduc has SUITS_MATTER=False: only rank embedding parameters are instantiated,
exactly as upstream. Private and public cards use separate embedding groups.
"""
    def __init__(self, dim=64):
        super().__init__()
        self.card_embs = nn.ModuleList([_CardGroupEmb(dim), _CardGroupEmb(dim)])
        self.out_size = 2 * dim

    def forward(self, public, ranges):
        cards = ranges.long().reshape(-1, 1)
        private = self.card_embs[0](cards // 2, cards % 2, cards)
        board = public[:, 22:25].round().long()
        visible = self.card_embs[1](board[:, 0:1], board[:, 1:2], board[:, 2:3])
        return torch.cat([private, visible], dim=1)


class _DreamBody(nn.Module):
    def __init__(self, dim=64, *, baseline=False, deep=True, normalize=True, dropout=0.):
        super().__init__()
        self.baseline, self.deep, self.normalize = baseline, deep, normalize
        self.dropout = nn.Dropout(p=dropout)
        self.card_emb = DreamCardEmbedding(dim)
        card_size = self.card_emb.out_size * (2 if baseline else 1)
        history_size = PUBLIC_FEATURE_SIZE - 3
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

    def forward(self, features):
        offset = 2 if self.baseline else 1
        if features.ndim != 2 or features.shape[1] != PUBLIC_FEATURE_SIZE + offset:
            raise ValueError("DREAM expects a batch of packed Leduc features")
        public = features[:, offset:]
        history = torch.cat([public[:, :22], public[:, 25:]], dim=-1)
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


class _DuelingNet(nn.Module):
    def __init__(self, dim=64, *, baseline=False, deep=True, normalize=True, dropout=0.):
        super().__init__()
        self._mpm = _DreamBody(dim, baseline=baseline, deep=deep,
                               normalize=normalize, dropout=dropout)
        self._adv_layer = nn.Linear(dim, dim)
        self._state_v_layer = nn.Linear(dim, dim)
        self._adv = nn.Linear(dim, 3)
        self._v = nn.Linear(dim, 1)

    def forward(self, features: Tensor, legal_masks: Tensor) -> Tensor:
        shared = self._mpm(features)
        advantage = self._adv(torch.relu(self._adv_layer(shared))) * legal_masks
        mean = (advantage.sum(dim=1) / legal_masks.sum(dim=1)).unsqueeze(1)
        advantage = (advantage - mean) * legal_masks
        value = self._v(torch.relu(self._state_v_layer(shared))).expand_as(advantage)
        return (value + advantage) * legal_masks


class DreamAdvantageNet(_DuelingNet):
    def __init__(self, dim=64, *, deep=True, normalize=True, dropout=0.):
        super().__init__(dim, deep=deep, normalize=normalize, dropout=dropout)


class DreamBaselineNet(_DuelingNet):
    """Player-0 action values conditioned on both players' private hands."""
    def __init__(self, dim=64, *, deep=True, normalize=True, dropout=0.):
        super().__init__(dim, baseline=True, deep=deep, normalize=normalize, dropout=dropout)


class DreamAverageNet(nn.Module):
    """Masked logits; the released wrapper applies softmax separately."""
    def __init__(self, dim=64, *, deep=True, normalize=True, dropout=0.):
        super().__init__()
        self._mpm = _DreamBody(dim, deep=deep, normalize=normalize, dropout=dropout)
        self._head = nn.Linear(dim, 3)

    def forward(self, features: Tensor, legal_masks: Tensor) -> Tensor:
        values = self._head(self._mpm(features))
        return torch.where(legal_masks == 1, values, torch.full_like(values, -10e20))


def regret_matching(predictions: Tensor, legal_masks: Tensor) -> Tensor:
    positive = torch.relu(predictions * legal_masks)
    total = positive.sum(dim=-1, keepdim=True)
    best = torch.where(legal_masks.bool(), predictions,
                       torch.full_like(predictions, -10e20)).argmax(dim=-1, keepdim=True)
    fallback = torch.zeros_like(predictions).scatter_(-1, best, 1.)
    return torch.where(total > 0, positive / total, fallback)


def weighted_regret_loss(predictions: Tensor, targets: Tensor, weights: Tensor) -> Tensor:
    return torch.mean(weights.reshape(-1, 1).expand_as(targets) * (predictions - targets) ** 2)


def make_adam(parameters, lr=.001):
    """Torch 1.5 Adam equations, retaining single-tensor operation ordering."""
    return torch.optim.Adam(parameters, lr=lr, betas=(.9, .999), eps=1e-8,
                            weight_decay=0., amsgrad=False, foreach=False, fused=False)


__all__ = ["DreamAdvantageNet", "DreamBaselineNet", "DreamAverageNet",
           "DreamCardEmbedding", "DreamLayerNorm", "regret_matching",
           "weighted_regret_loss", "make_adam"]
