"""Compact actor/critic observations and controlled native FHP correspondence.

The optional source oracle executes unmodified native observations, fixed-limit
transitions and history wrapper. The live game's flop increment/cap are adapted
to the thesis rules while the source's original 79-field input geometry stays
fixed. A tiny independent five-card evaluator replaces the platform-specific
C++ library only for terminal-payoff checks; it is never used by production.
"""
from __future__ import annotations

from collections import Counter
import itertools
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
import pyspiel
import torch

from dream_poker.steinberger_dream_fhp_game import load_fhp_game, serialisable_game_definition
from dream_poker.steinberger_dream_fhp_features import (
    DreamFHPEncoder, REWARD_SCALE, ACTOR_FEATURE_SIZE, BASELINE_FEATURE_SIZE,
    PUBLIC_FEATURE_SIZE, VIRTUAL_STARTING_STACK,
)

NATIVE_ROOT = os.environ.get("STEINBERGER_DREAM_ROOT")


def make_state(key=(0, (), ()), hole=(0, 9, 18, 27), board=(33, 42, 51)):
    state = load_fhp_game().new_initial_state()
    for card in hole:
        state.apply_action(card)
    round_id, preflop, flop = key
    for action in preflop:
        state.apply_action(action)
    if round_id:
        for card in board:
            state.apply_action(card)
        for action in flop:
            state.apply_action(action)
    return state


def native_card(card):
    return (int(card) // 4) * 4 + (3, 1, 0, 2)[int(card) % 4]


def _five_card_rank(hand_2d, board_2d):
    cards = np.concatenate((hand_2d, board_2d))
    ranks = sorted((int(rank) + 2 for rank in cards[:, 0]), reverse=True)
    counts = Counter(ranks)
    groups = sorted(((count, rank) for rank, count in counts.items()), reverse=True)
    unique = sorted(counts, reverse=True)
    straight = 0
    if len(unique) == 5:
        if unique[0] - unique[-1] == 4:
            straight = unique[0]
        elif unique == [14, 5, 4, 3, 2]:
            straight = 5
    flush = len(set(int(suit) for suit in cards[:, 1])) == 1
    if flush and straight:
        result = (8, straight)
    elif groups[0][0] == 4:
        result = (7, groups[0][1], groups[1][1])
    elif [count for count, _ in groups] == [3, 2]:
        result = (6, groups[0][1], groups[1][1])
    elif flush:
        result = (5, *ranks)
    elif straight:
        result = (4, straight)
    elif groups[0][0] == 3:
        result = (3, *(rank for _, rank in groups))
    elif [count for count, _ in groups[:2]] == [2, 2]:
        result = (2, *(rank for _, rank in groups))
    elif groups[0][0] == 2:
        result = (1, *(rank for _, rank in groups))
    else:
        result = (0, *ranks)
    result += (0,) * (6 - len(result))
    return sum(value * 15 ** (5 - index) for index, value in enumerate(result))


def make_native_builder():
    """Actual pinned PokerRL wrapper with thesis rules and original input slots.

    Shared by the independent sampler oracle. The returned builder exposes
    native range/card lookup tables on ``lut_holder`` and produces wrappers
    with the same rules/reward scale as the port.
    """
    if not NATIVE_ROOT:
        raise RuntimeError("Set STEINBERGER_DREAM_ROOT to the pinned DREAM checkout")
    root = str(Path(NATIVE_ROOT).resolve())
    sys.path.insert(0, root)
    try:
        from PokerRL.game.Poker import Poker
        from PokerRL.game._.rl_env.game_rules import Flop3HoldemRules
        from PokerRL.game._.rl_env.poker_types.LimitPokerEnv import LimitPokerEnv
        from PokerRL.game.poker_env_args import LimitPokerEnvArgs
        from PokerRL.game.wrappers import FlatLimitPokerEnvBuilder
    finally:
        sys.path.pop(0)

    pairs = np.asarray(list(itertools.combinations(range(52), 2)), dtype=np.int64)
    pair_to_index = {tuple(pair): index for index, pair in enumerate(pairs)}
    card_lut = np.column_stack((np.arange(52) // 4, np.arange(52) % 4)).astype(np.int8)

    def get_1d_card(card_2d):
        rank, suit = (int(value) for value in card_2d)
        return -127 if rank < 0 else rank * 4 + suit

    def get_2d_card(card_1d):
        return np.asarray([-127, -127], dtype=np.int8) if int(card_1d) < 0 else card_lut[int(card_1d)].copy()

    def get_range_idx_from_hole_cards(hole_cards_2d):
        return pair_to_index[tuple(sorted(get_1d_card(card) for card in hole_cards_2d))]

    holder = SimpleNamespace(
        LUT_IDX_2_HOLE_CARDS=pairs,
        LUT_1DCARD_2_2DCARD=card_lut,
        DICT_LUT_CARDS_DEALT_IN_TRANSITION_TO={Poker.PREFLOP: 0, Poker.FLOP: 3},
        get_1d_card=get_1d_card, get_2d_card=get_2d_card,
        get_1d_cards=lambda cards_2d: np.asarray([get_1d_card(card) for card in cards_2d], dtype=np.int8),
        get_2d_cards=lambda cards_1d: np.asarray([get_2d_card(card) for card in cards_1d], dtype=np.int8),
        get_range_idx_from_hole_cards=get_range_idx_from_hole_cards,
        get_2d_hole_cards_from_range_idx=lambda range_idx: card_lut[pairs[int(range_idx)]].copy(),
        get_1d_hole_cards_from_range_idx=lambda range_idx: pairs[int(range_idx)].copy(),
    )

    class AdaptedFHP(Flop3HoldemRules, LimitPokerEnv):
        IS_FIXED_LIMIT_GAME, IS_POT_LIMIT_GAME = True, False
        SMALL_BLIND, BIG_BLIND, ANTE = 50, 100, 0
        SMALL_BET = BIG_BET = 100
        DEFAULT_STACK_SIZE = 2000
        EV_NORMALIZER, WIN_METRIC = 10., Poker.MeasureBB
        # Builder reads these class values to retain original 48 history slots.
        MAX_N_RAISES_PER_ROUND = {Poker.PREFLOP: 4, Poker.FLOP: 4}
        ROUND_WHERE_BIG_BET_STARTS = Poker.FLOP
        FIRST_ACTION_NO_CALL = False

        def __init__(self, env_args, lut_holder, is_evaluating):
            LimitPokerEnv.__init__(self, env_args=env_args, lut_holder=lut_holder,
                                   is_evaluating=is_evaluating)
            # Native BB counts as one preflop raise. Thesis maxRaises3 allows
            # three later actions preflop and three including opening flop bet.
            self.MAX_N_RAISES_PER_ROUND = {Poker.PREFLOP: 4, Poker.FLOP: 3}

        @staticmethod
        def get_lut_holder():
            return holder

        def get_hand_rank(self, hand_2d, board_2d):
            return _five_card_rank(hand_2d, board_2d)

    AdaptedFHP.RULES = AdaptedFHP
    return FlatLimitPokerEnvBuilder(AdaptedFHP, LimitPokerEnvArgs(n_seats=2))


class DreamFHPFeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.encoder = DreamFHPEncoder()

    def test_all_public_histories_and_empty_batches(self):
        self.assertEqual(self.encoder.public_state_count, 64)
        self.assertEqual((PUBLIC_FEATURE_SIZE, ACTOR_FEATURE_SIZE, BASELINE_FEATURE_SIZE), (79, 80, 81))
        records, baseline_records = [], []
        for index, key in enumerate(self.encoder.public_keys):
            state = make_state(key)
            record, baseline = self.encoder.encode(state), self.encoder.encode_baseline(state)
            self.assertIsInstance(record, np.uint64)
            self.assertEqual(int(record) >> 30, index)
            self.assertEqual(int(baseline) >> 42, index)
            actor, masks = self.encoder.encode_batch(record)
            critic, baseline_masks = self.encoder.encode_baseline_batch(baseline)
            np.testing.assert_array_equal(masks[0].numpy(), state.legal_actions_mask())
            np.testing.assert_array_equal(baseline_masks.numpy(), masks.numpy())
            np.testing.assert_array_equal(actor[0, 1:].numpy(), critic[0, 2:].numpy())
            self.assertEqual(actor[0, 0], critic[0, state.current_player()])
            self.assertEqual(float(actor[0, 32:].sum()), len(key[1]) + len(key[2]))
            records.append(record)
            baseline_records.append(baseline)
        self.assertEqual(tuple(self.encoder.encode_batch(np.asarray(records))[0].shape), (64, 80))
        self.assertEqual(tuple(self.encoder.encode_baseline_batch(np.asarray(baseline_records))[0].shape), (64, 81))
        self.assertEqual(tuple(self.encoder.encode_batch(np.asarray([], dtype=np.uint64))[0].shape), (0, 80))
        self.assertEqual(tuple(self.encoder.encode_baseline_batch(np.asarray([], dtype=np.uint64))[0].shape), (0, 81))

    def test_chip_features_and_card_triples(self):
        initial, _ = self.encoder.encode_batch(self.encoder.encode(make_state()))
        public = initial[0, 1:].numpy()
        np.testing.assert_array_equal(public[:7], np.asarray([0, 50, 100, 200, 0, 100, 0], np.float32) / 400)
        np.testing.assert_array_equal(public[16:22], [4.875, .125, 0, 4.75, .25, 0])
        np.testing.assert_array_equal(public[22:31], np.full(9, -127))
        flop, _ = self.encoder.encode_batch(self.encoder.encode(make_state((1, (1, 1), ()))))
        public = flop[0, 1:].numpy()
        np.testing.assert_array_equal(public[:7], np.asarray([0, 50, 100, 100, 200, 0, 100], np.float32) / 400)
        board = sorted(native_card(card) for card in (33, 42, 51))
        np.testing.assert_array_equal(public[22:31], np.asarray([(card // 4, card % 4, card) for card in board]).flatten())
        self.assertEqual((REWARD_SCALE, VIRTUAL_STARTING_STACK), (400., 2000))

    def test_actor_privacy_and_privileged_critic(self):
        for key in ((0, (), ()), (0, (1,), ()), (1, (1, 1), ()), (1, (1, 1), (1,))):
            first = make_state(key)
            player = first.current_player()
            other_hole = (0, 9, 20, 29) if player == 0 else (4, 13, 18, 27)
            second = make_state(key, hole=other_hole)
            self.assertEqual(first.information_state_string(player), second.information_state_string(player))
            self.assertEqual(self.encoder.encode(first), self.encoder.encode(second))
            self.assertNotEqual(self.encoder.encode_baseline(first), self.encoder.encode_baseline(second))
            first_critic, _ = self.encoder.encode_baseline_batch(self.encoder.encode_baseline(first))
            second_critic, _ = self.encoder.encode_baseline_batch(self.encoder.encode_baseline(second))
            np.testing.assert_array_equal(np.flatnonzero(first_critic[0].numpy() != second_critic[0].numpy()), [1 - player])

    def test_permutations_do_not_split_information_sets(self):
        key = (1, (1, 1), (1,))
        actor, critic = self.encoder.encode(make_state(key)), self.encoder.encode_baseline(make_state(key))
        for first in ((0, 9), (9, 0)):
            for second in ((18, 27), (27, 18)):
                for board in itertools.permutations((33, 42, 51)):
                    state = make_state(key, hole=(*first, *second), board=board)
                    self.assertEqual(actor, self.encoder.encode(state))
                    self.assertEqual(critic, self.encoder.encode_baseline(state))

    def test_all_private_range_indices_match_native_pair_order(self):
        # Range indices describe native IDs, so construct compact preflop rows
        # independently of the OpenSpiel suit permutation.
        pairs = list(itertools.combinations(range(52), 2))
        records = np.asarray([a | (b << 6) | (63 << 12) | (63 << 18) | (63 << 24)
                              for a, b in pairs], dtype=np.uint64)
        features, _ = self.encoder.encode_batch(records)
        np.testing.assert_array_equal(features[:, 0].numpy(), np.arange(1326))

    def test_validation_rejects_malformed_private_and_full_records(self):
        actor = int(self.encoder.encode(make_state()))
        critic = int(self.encoder.encode_baseline(make_state()))
        for validator, record, shift, private_count in (
            (self.encoder.validate_records, actor, 30, 2),
            (self.encoder.validate_baseline_records, critic, 42, 4),
        ):
            invalid = [np.asarray([-1]), np.asarray([float(record)]), np.asarray([[record]]),
                       np.asarray([64 << shift], np.uint64), np.asarray([(record & ~63) | 62], np.uint64),
                       np.asarray([(record & ~63) | ((record >> 6) & 63)], np.uint64),
                       np.asarray([record & ~(63 << (6 * private_count))], np.uint64)]
            for values in invalid:
                with self.subTest(validator=validator, values=values), self.assertRaises(ValueError):
                    validator(values)
        overlap = (critic & ~(63 << 12)) | ((critic & 63) << 12)
        with self.assertRaises(ValueError):
            self.encoder.validate_baseline_records(np.asarray([overlap], np.uint64))
        flop = int(self.encoder.encode(make_state((1, (1, 1), ()))))
        with self.assertRaises(ValueError):
            self.encoder.validate_records(np.asarray([(flop & ~(63 << 12)) | ((flop & 63) << 12)], np.uint64))

    def test_game_contract_and_nondecision_rejection(self):
        definition = serialisable_game_definition()
        self.assertEqual(definition["parameters"]["raiseSize"], "100 100")
        self.assertEqual(definition["parameters"]["maxRaises"], "3 3")
        json.dumps(definition)
        for state in (load_fhp_game().new_initial_state(), make_state().child(0)):
            for encode in (self.encoder.encode, self.encoder.encode_baseline):
                with self.assertRaises(ValueError):
                    encode(state)
        for game in (pyspiel.load_game("leduc_poker"), pyspiel.load_game("universal_poker")):
            with self.assertRaises(ValueError):
                DreamFHPEncoder(game)
        self.assertEqual(self.encoder.metadata(), DreamFHPEncoder(load_fhp_game()).metadata())
        json.dumps(self.encoder.metadata())

    @unittest.skipUnless(NATIVE_ROOT, "Native DREAM checkout not specified")
    def test_native_public_private_masks_and_payoffs_all_betting_histories(self):
        builder = make_native_builder()
        self.assertEqual(builder.pub_obs_size, 79)
        self.assertEqual(builder.action_vector_size, 48)
        self.assertEqual(builder.obs_board_idxs, list(range(22, 31)))
        wrapper = builder.get_new_wrapper(is_evaluating=True)
        self.assertEqual(wrapper.env.REWARD_SCALAR, REWARD_SCALE)
        counts = Counter()
        # Representative rank/suit patterns; these are not exhaustive deals.
        deals = [((0, 9, 18, 27), (33, 42, 51)), ((51, 50, 47, 46), (0, 5, 10)),
                 ((4, 5, 6, 7), (40, 41, 42)), ((48, 0, 45, 46), (4, 8, 12))]

        def walk(state, board, done=False, reward=None):
            if state.is_chance_node():
                for card in board:
                    state = state.child(card)
            self.assertEqual(state.is_terminal(), done)
            if done:
                counts["terminal"] += 1
                np.testing.assert_allclose(state.returns(), np.asarray(reward) * REWARD_SCALE, atol=1e-6, rtol=0)
                return
            counts["decision"] += 1
            self.assertEqual(state.current_player(), wrapper.env.current_player.seat_id)
            self.assertEqual(state.legal_actions(), wrapper.env.get_legal_actions())
            native_public = wrapper.get_current_obs()
            private = [wrapper.env.get_range_idx(p_id=seat) for seat in (0, 1)]
            actor, masks = self.encoder.encode_batch(self.encoder.encode(state))
            baseline, baseline_masks = self.encoder.encode_baseline_batch(self.encoder.encode_baseline(state))
            np.testing.assert_array_equal(actor[0].numpy(), np.concatenate(([private[state.current_player()]], native_public)),
                                          err_msg=str(state.history()))
            np.testing.assert_array_equal(baseline[0].numpy(), np.concatenate((private, native_public)))
            np.testing.assert_array_equal(masks[0].numpy(), state.legal_actions_mask())
            np.testing.assert_array_equal(baseline_masks.numpy(), masks.numpy())
            saved = wrapper.state_dict()
            for action in state.legal_actions():
                wrapper.load_state_dict(saved)
                _, next_reward, next_done, _ = wrapper.step(action)
                walk(state.child(action), board, next_done, next_reward)
            wrapper.load_state_dict(saved)

        for hole, board in deals:
            wrapper.reset()
            native_hole = [native_card(card) for card in hole]
            native_board = sorted(native_card(card) for card in board)
            for seat in (0, 1):
                wrapper.env.seats[seat].hand = builder.lut_holder.get_2d_cards(native_hole[2 * seat:2 * seat + 2])
            remaining = native_board + [card for card in range(52) if card not in native_hole + native_board]
            wrapper.env.deck.deck_remaining = builder.lut_holder.get_2d_cards(remaining)
            walk(make_state(hole=hole), board)
        self.assertEqual(counts["decision"], 4 * 64)
        self.assertGreater(counts["terminal"], counts["decision"])


if __name__ == "__main__":
    unittest.main()
