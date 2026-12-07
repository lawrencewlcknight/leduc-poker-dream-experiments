"""OpenSpiel Standard Leduc in the DREAM release's observation layout.

The DREAM-vendored PokerRL uses public rank/suit/card triples and chip features
divided by 2.6. It is not the older SD-CFR 64-feature observation. Acting-player
inputs contain only their own card and public information; privileged baseline
inputs add both players' cards and are used only while training the critic.

Adapted from DREAM d2c5e31da09b26103051c58f5040399987668bbd and its PokerRL,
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

from dataclasses import dataclass
import numpy as np

AUTHOR_COMMIT = "d2c5e31da09b26103051c58f5040399987668bbd"
PUBLIC_FEATURE_SIZE, ACTOR_FEATURE_SIZE, BASELINE_FEATURE_SIZE = 57, 58, 59
LEDUC_INFORMATION_SETS = 936
AUTHOR_STARTING_STACK = 13
REWARD_SCALE = 13. / 5.
UNDEALT_CARD = -127
InfoKey = tuple[int, str]


def _validate_game(game):
    if (game.get_type().short_name != "leduc_poker" or game.num_players() != 2
            or bool(game.get_parameters().get("action_mapping", False))
            or bool(game.get_parameters().get("suit_isomorphism", False))):
        raise ValueError("DREAM requires default two-player OpenSpiel leduc_poker")


def _decision_key(state):
    if state.is_terminal() or state.is_chance_node():
        raise ValueError("DREAM Leduc observations require a player decision state")
    player = int(state.current_player())
    return player, str(state.information_state_string(player))


def encode_public_state(state):
    """57 public features, without accessing either player's private card."""
    _validate_game(state.get_game())
    player, _ = _decision_key(state)
    round_index = int(state.round()) - 1
    public = np.zeros(PUBLIC_FEATURE_SIZE, dtype=np.float32)
    public[22:25] = UNDEALT_CARD
    if round_index == 1:
        public[22] = int(state.public_card()) // 2
    stacks, bets, main_pot = [12, 12], [0, 0], 2
    last_action, last_actor, last_total = None, None, 0
    sequences = (state.round1(), state.round2())
    for number in range(round_index + 1):
        if number:
            main_pot += sum(bets)
            bets = [0, 0]
        bet_size = 2 if number == 0 else 4
        for turn, action in enumerate(sequences[number]):
            action = int(action)
            if action not in (1, 2):
                raise ValueError("A decision history cannot contain a fold")
            actor = turn % 2
            total = max(bets) + (bet_size if action == 2 else 0)
            stacks[actor] -= total - bets[actor]
            bets[actor] = total
            last_action, last_actor, last_total = action, actor, total
            public[25 + number * 16 + actor * 8 + (turn // 2) * 2 + action - 1] = 1.
    public[:7] = np.asarray(
        [1, 0, 0, 2 * max(bets) - min(bets), main_pot, max(bets), last_total],
        dtype=np.float64) / REWARD_SCALE
    if last_action is not None:
        public[7 + last_action], public[10 + last_actor] = 1., 1.
    public[12 + player], public[14 + round_index] = 1., 1.
    for seat in (0, 1):
        offset = 16 + 3 * seat
        public[offset:offset + 3] = (stacks[seat] / REWARD_SCALE,
                                    bets[seat] / REWARD_SCALE, float(stacks[seat] == 0))
    return public


def encode_actor_state(state):
    player, _ = _decision_key(state)
    return np.concatenate((np.asarray([state.private_card(player)], dtype=np.float32),
                           encode_public_state(state)))


def encode_baseline_state(state):
    _decision_key(state)
    return np.concatenate((np.asarray([state.private_card(0), state.private_card(1)],
                                     dtype=np.float32), encode_public_state(state)))


encode_leduc_state = encode_actor_state


@dataclass(frozen=True)
class InformationSetRecord:
    player: int
    key: InfoKey
    info_state: np.ndarray
    legal_actions: tuple[int, ...]
    own_action_sequence: tuple


@dataclass(frozen=True)
class DreamLeducInfoTable:
    features: np.ndarray
    legal_masks: np.ndarray
    key_to_index: dict
    baseline_features: np.ndarray
    baseline_legal_masks: np.ndarray
    baseline_key_to_index: dict
    catalog: dict

    def index(self, state):
        return self.key_to_index[_decision_key(state)]

    def baseline_index(self, state):
        _decision_key(state)
        return self.baseline_key_to_index[tuple(state.history())]

    @property
    def public_features(self):
        return self.features[:, 1:]

    @property
    def range_idxs(self):
        return self.features[:, 0].astype(np.int64)


def build_leduc_info_table(game=None):
    if game is None:
        import pyspiel
        game = pyspiel.load_game("leduc_poker")
    _validate_game(game)
    rows, baseline_rows, catalog = {}, {}, {}
    stack = [(game.new_initial_state(), ((), ()))]
    while stack:
        state, own_histories = stack.pop()
        if state.is_terminal():
            continue
        if state.is_chance_node():
            stack.extend((state.child(action), own_histories) for action, _ in state.chance_outcomes())
            continue
        key = _decision_key(state)
        player = key[0]
        features = encode_actor_state(state)
        mask = np.asarray(state.legal_actions_mask(), dtype=np.float32)
        sequence = own_histories[player]
        if key in rows:
            if (not np.array_equal(rows[key][0], features)
                    or not np.array_equal(rows[key][1], mask)
                    or catalog[key].own_action_sequence != sequence):
                raise ValueError("DREAM actor features or own history vary within an information set")
        else:
            rows[key] = features, mask
            catalog[key] = InformationSetRecord(player, key,
                np.asarray(state.information_state_tensor(player), dtype=np.float32),
                tuple(state.legal_actions()), sequence)
        baseline_rows[tuple(state.history())] = encode_baseline_state(state), mask
        for action in state.legal_actions():
            histories = list(own_histories)
            histories[player] = sequence + ((key, int(action)),)
            stack.append((state.child(action), tuple(histories)))
    if len(rows) != LEDUC_INFORMATION_SETS:
        raise ValueError(f"Expected 936 Leduc information sets, found {len(rows)}")
    keys, baseline_keys = sorted(rows), sorted(baseline_rows)
    return DreamLeducInfoTable(
        features=np.stack([rows[key][0] for key in keys]),
        legal_masks=np.stack([rows[key][1] for key in keys]),
        key_to_index={key: index for index, key in enumerate(keys)},
        baseline_features=np.stack([baseline_rows[key][0] for key in baseline_keys]),
        baseline_legal_masks=np.stack([baseline_rows[key][1] for key in baseline_keys]),
        baseline_key_to_index={key: index for index, key in enumerate(baseline_keys)},
        catalog={key: catalog[key] for key in keys})


build_dream_leduc_table = build_leduc_info_table


def build_information_set_catalog(game=None):
    return build_leduc_info_table(game).catalog


__all__ = ["DreamLeducInfoTable", "InformationSetRecord", "build_leduc_info_table",
           "build_dream_leduc_table", "build_information_set_catalog", "encode_actor_state",
           "encode_leduc_state", "encode_baseline_state", "encode_public_state", "REWARD_SCALE"]
