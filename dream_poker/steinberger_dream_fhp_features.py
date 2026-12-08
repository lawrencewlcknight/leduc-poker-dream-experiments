"""Compact FHP records in DREAM's native actor and privileged critic schema.

Adapted from DREAM d2c5e31da09b26103051c58f5040399987668bbd and its bundled
PokerRL PokerEnv, FlatHULimitPokerHistoryWrapper and card lookup conventions.
The thesis game uses fixed 100-chip increments and three BET_RAISE actions
per street. Source chip features retain its virtual 2000-chip starting stack
and divisor 400. Its 79 public fields and 48 history slots remain unchanged;
the unused extra flop slots stay zero. Boards and private pairs are sorted
by native card ID, because the OpenSpiel information state exposes card sets.

Copyright (c) 2019--2020 Eric Steinberger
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

from functools import lru_cache
import hashlib
import json
import numpy as np
import torch

from .steinberger_dream_fhp_game import FHP_GAME_PARAMETERS, load_fhp_game

AUTHOR_COMMIT = "d2c5e31da09b26103051c58f5040399987668bbd"
ENCODER_ID = "steinberger_dream_fhp_native79_thesis_v1"
PUBLIC_FEATURE_SIZE = 79
ACTOR_FEATURE_SIZE = FEATURE_SIZE = 80
BASELINE_FEATURE_SIZE = 81
VIRTUAL_STARTING_STACK = AUTHOR_STARTING_STACK = 2000
REWARD_SCALE = 400.0
RECORD_DTYPE = np.dtype("uint64")
UNDEALT_CARD = 63
UNDEALT_OBSERVATION = -127
BOARD_START, BOARD_SIZE, HISTORY_START, HISTORY_SIZE = 22, 9, 31, 48
_SUIT_OPEN_SPIEL_TO_POKERRL = (3, 1, 0, 2)  # c,d,h,s -> h,d,s,c


def _validate_game(game):
    params = game.get_parameters()
    if game.get_type().short_name != "universal_poker" or any(
        str(params.get(key)) != str(value) for key, value in FHP_GAME_PARAMETERS.items()
    ):
        raise ValueError("DREAM FHP encoding requires the canonical thesis FHP game")
    if params.get("boardCards", "") or params.get("handReaches", "") or int(params.get("potSize", 0)):
        raise ValueError("Restricted board/range or initial-pot FHP games are unsupported")


def _native_card(card):
    return (int(card) // 4) * 4 + _SUIT_OPEN_SPIEL_TO_POKERRL[int(card) % 4]


def _range_indices(pairs):
    """Native lexicographic unordered-pair LUT, without a 1326-entry search."""
    first, second = pairs[:, 0], pairs[:, 1]
    return first * (103 - first) // 2 + second - first - 1


def _public_features(preflop, flop, round_id, player):
    """Native public features, excluding the deal-dependent board triples."""
    values = np.zeros(PUBLIC_FEATURE_SIZE, dtype=np.float32)
    values[BOARD_START:HISTORY_START] = UNDEALT_OBSERVATION
    stacks, bets, main_pot = [1950, 1900], [50, 100], 0
    last_action = last_actor = None
    last_amount = 0
    for street, actions in enumerate((preflop, flop)):
        if street > round_id:
            break
        if street:
            main_pot += sum(bets)
            bets = [0, 0]
        counts = [0, 0]
        for turn, action in enumerate(actions):
            actor = (turn + street) % 2
            if action not in (1, 2):
                raise ValueError("A decision history cannot contain a fold")
            total = max(bets) + (100 if action == 2 else 0)
            stacks[actor] -= total - bets[actor]
            bets[actor] = total
            # Keep the original 12 slots/player/street, independently of the
            # thesis cap. Dropping the unused slots would change the network.
            values[HISTORY_START + street * 24 + actor * 12
                   + counts[actor] * 2 + action - 1] = 1.
            counts[actor] += 1
            last_action, last_actor, last_amount = action, actor, total
    min_raise = max(bets) + max(max(bets) - min(bets), 100)
    values[:7] = np.asarray([0, 50, 100, min_raise, main_pot, max(bets), last_amount],
                            dtype=np.float64) / REWARD_SCALE
    if last_action is not None:
        values[7 + last_action], values[10 + last_actor] = 1., 1.
    values[12 + player], values[14 + round_id] = 1., 1.
    for seat in (0, 1):
        values[16 + 3 * seat:19 + 3 * seat] = (
            stacks[seat] / REWARD_SCALE, bets[seat] / REWARD_SCALE,
            float(stacks[seat] == 0))
    return values


@lru_cache(maxsize=1)
def _betting_table():
    """Enumerate the 64 public decision histories, not private-card states."""
    initial = load_fhp_game().new_initial_state()
    while initial.is_chance_node():
        initial.apply_action(initial.chance_outcomes()[0][0])
    rows = {}

    def visit(state, preflop, flop, round_id):
        if state.is_terminal():
            return
        if state.is_chance_node():
            state = state.clone()
            while state.is_chance_node():
                state.apply_action(state.chance_outcomes()[0][0])
            round_id = 1
        player = int(state.current_player())
        key = round_id, preflop, flop
        rows[key] = (_public_features(preflop, flop, round_id, player),
                     np.asarray(state.legal_actions_mask(), dtype=np.float32), player)
        for action in state.legal_actions():
            visit(state.child(action), preflop + (action,) if round_id == 0 else preflop,
                  flop + (action,) if round_id == 1 else flop, round_id)

    visit(initial, (), (), 0)
    keys = tuple(sorted(rows))
    if len(keys) >= 2 ** 16:
        raise AssertionError("Public betting table exceeds compact record allocation")
    states = np.stack([rows[key][0] for key in keys])
    masks = np.stack([rows[key][1] for key in keys])
    players = np.asarray([rows[key][2] for key in keys], dtype=np.int8)
    rounds = np.asarray([key[0] for key in keys], dtype=np.int8)
    for array in (states, masks, players, rounds):
        array.flags.writeable = False
    return keys, states, masks, players, rounds


class DreamFHPEncoder:
    """Eight-byte actor and critic records, decoded on demand in minibatches.

    Actor: bits0:30 store own sorted pair followed by the sorted flop; the
    public betting-state ID follows at bit30. Critic: bits0:42 store seat0's
    pair, seat1's pair, then the flop; the public ID follows at bit42. Each
    card occupies six bits;63 denotes an undealt board. Higher unused bits
    must be zero. Critic records never enter the playable policy.
    """

    feature_size = input_size = ACTOR_FEATURE_SIZE
    baseline_feature_size = BASELINE_FEATURE_SIZE
    public_feature_size = PUBLIC_FEATURE_SIZE
    n_actions = 3
    record_dtype = RECORD_DTYPE
    reward_scale = REWARD_SCALE

    def __init__(self, game=None):
        if game is not None:
            _validate_game(game)
        keys, states, masks, players, rounds = _betting_table()
        self.public_keys, self.public_features = keys, states
        self.legal_masks, self.public_players, self.public_rounds = masks, players, rounds
        self.public_state_count = len(keys)
        self.key_to_public_id = {key: index for index, key in enumerate(keys)}
        self._table_digest = hashlib.sha256(json.dumps(keys, separators=(",", ":")).encode()
            + states.tobytes() + masks.tobytes()).hexdigest()

    def metadata(self):
        return dict(id=ENCODER_ID, version=1, author_commit=AUTHOR_COMMIT,
            feature_size=ACTOR_FEATURE_SIZE, actor_feature_size=ACTOR_FEATURE_SIZE,
            baseline_feature_size=BASELINE_FEATURE_SIZE, public_feature_size=PUBLIC_FEATURE_SIZE,
            history_size=HISTORY_SIZE, virtual_starting_stack=VIRTUAL_STARTING_STACK,
            reward_scale=REWARD_SCALE, record_dtype="uint64", record_bytes=8,
            actor_public_shift=30, baseline_public_shift=42,
            card_order="rank_then_pokerrl_suit_h_d_s_c_sorted_within_pairs_and_board",
            undealt_card=UNDEALT_CARD, undealt_observation=UNDEALT_OBSERVATION,
            public_state_count=self.public_state_count, public_table_sha256=self._table_digest,
            source_history_slots_retained=True)

    def _state_parts(self, state, baseline):
        if state.is_terminal() or state.is_chance_node():
            raise ValueError("DREAM FHP observations require a player decision node")
        _validate_game(state.get_game())
        player = int(state.current_player())
        history = state.full_history()
        if player not in (0, 1) or len(history) < 4 or any(item.player != -1 for item in history[:4]):
            raise ValueError("Unexpected FHP private-card dealing sequence")
        # Actor encoding does not read the opponent's private deal actions.
        seats = (0, 1) if baseline else (player,)
        cards = []
        for seat in seats:
            cards.extend(sorted(_native_card(item.action) for item in history[2 * seat:2 * seat + 2]))
        preflop, flop, board = [], [], []
        for item in history[4:]:
            if item.player == -1:
                board.append(_native_card(item.action))
            elif board:
                flop.append(int(item.action))
            else:
                preflop.append(int(item.action))
        if len(board) not in (0, 3):
            raise ValueError("Decision state has an incomplete or unsupported board")
        key = int(bool(board)), tuple(preflop), tuple(flop)
        try:
            public_id = self.key_to_public_id[key]
        except KeyError as exc:
            raise ValueError("Betting history is outside canonical FHP") from exc
        if self.public_players[public_id] != player:
            raise ValueError("Betting history and acting player disagree")
        cards.extend(sorted(board) if board else [UNDEALT_CARD] * 3)
        return cards, public_id

    def _encode(self, state, baseline):
        cards, public_id = self._state_parts(state, baseline)
        record = int(public_id) << (42 if baseline else 30)
        for position, card in enumerate(cards):
            record |= int(card) << (position * 6)
        return np.uint64(record)

    def encode(self, state):
        return self._encode(state, baseline=False)

    encode_state = encode

    def encode_baseline(self, state):
        return self._encode(state, baseline=True)

    def _unpack(self, records, baseline=False):
        if isinstance(records, torch.Tensor):
            records = records.detach().cpu().numpy()
        records = np.asarray(records)
        if records.ndim == 0:
            records = records.reshape(1)
        if records.ndim != 1 or records.dtype.kind not in "iu":
            raise ValueError("Compact DREAM FHP records require a one-dimensional integer array")
        if records.dtype.kind == "i" and np.any(records < 0):
            raise ValueError("Compact records cannot be negative")
        records = records.astype(np.uint64, copy=False)
        private_count, shift = (4, 42) if baseline else (2, 30)
        card_shifts = np.arange(private_count + 3, dtype=np.uint64) * np.uint64(6)
        cards = ((records[:, None] >> card_shifts) & np.uint64(63)).astype(np.int64)
        public_ids = records >> np.uint64(shift)
        if np.any(public_ids >= self.public_state_count):
            raise ValueError("Compact record contains an unknown public-state ID")
        public_ids = public_ids.astype(np.int64)
        private = cards[:, :private_count]
        if np.any(private >= 52) or np.any(private[:, ::2] >= private[:, 1::2]):
            raise ValueError("Private cards must be distinct sorted pairs with IDs0..51")
        if baseline and np.any(private[:, :2, None] == private[:, None, 2:]):
            raise ValueError("The players' private hands overlap")
        postflop = self.public_rounds[public_ids] == 1
        if np.any(cards[~postflop, private_count:] != UNDEALT_CARD):
            raise ValueError("Preflop records cannot expose future board cards")
        board = cards[postflop, private_count:]
        if np.any(board >= 52) or np.any(np.diff(board, axis=1) <= 0):
            raise ValueError("Flop cards must be three distinct sorted IDs0..51")
        if np.any(private[postflop, :, None] == board[:, None, :]):
            raise ValueError("Private and board cards overlap")
        return cards, public_ids

    def validate_records(self, records):
        self._unpack(records, baseline=False)

    def validate_baseline_records(self, records):
        self._unpack(records, baseline=True)

    def _decode(self, records, device, baseline):
        cards, public_ids = self._unpack(records, baseline=baseline)
        private_count = 4 if baseline else 2
        public = self.public_features[public_ids].copy()
        postflop = self.public_rounds[public_ids] == 1
        board = cards[postflop, private_count:]
        triples = np.stack((board // 4, board % 4, board), axis=-1)
        public[postflop, BOARD_START:HISTORY_START] = triples.reshape(len(board), BOARD_SIZE)
        ranges = [_range_indices(cards[:, start:start + 2]) for start in range(0, private_count, 2)]
        features = np.concatenate((np.stack(ranges, axis=1).astype(np.float32), public), axis=1)
        return (torch.from_numpy(features).to(device),
                torch.from_numpy(self.legal_masks[public_ids].copy()).to(device))

    def encode_batch(self, records, device="cpu"):
        return self._decode(records, device, baseline=False)

    decode_batch = encode_batch

    def encode_baseline_batch(self, records, device="cpu"):
        return self._decode(records, device, baseline=True)


__all__ = ["DreamFHPEncoder", "PUBLIC_FEATURE_SIZE", "ACTOR_FEATURE_SIZE",
           "BASELINE_FEATURE_SIZE", "FEATURE_SIZE", "RECORD_DTYPE", "REWARD_SCALE",
           "VIRTUAL_STARTING_STACK", "AUTHOR_STARTING_STACK", "AUTHOR_COMMIT"]
