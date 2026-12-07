"""Public/privileged input separation and exhaustive native DREAM Leduc oracle."""
from __future__ import annotations

import itertools
import os
from pathlib import Path
import sys
import unittest

import numpy as np
import pyspiel

from dream_poker.steinberger_dream_leduc import (
    REWARD_SCALE, build_leduc_info_table, encode_actor_state,
    encode_baseline_state, encode_public_state,
)


class DreamLeducTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.game = pyspiel.load_game("leduc_poker")
        cls.table = build_leduc_info_table(cls.game)

    def state(self, *history):
        state = self.game.new_initial_state()
        for action in history:
            state = state.child(action)
        return state

    def test_initial_layout_chip_scaling_and_undealt_card(self):
        expected = np.zeros(57, dtype=np.float32)
        expected[0], expected[4] = 1 / 2.6, 2 / 2.6
        expected[12], expected[14] = 1., 1.
        expected[16], expected[19] = 12 / 2.6, 12 / 2.6
        expected[22:25] = -127
        np.testing.assert_array_equal(encode_public_state(self.state(0, 3)), expected)
        self.assertEqual(REWARD_SCALE, 2.6)
        self.assertEqual(encode_actor_state(self.state(0, 3))[0], 0)
        self.assertEqual(encode_actor_state(self.state(1, 3))[0], 1)

    def test_actor_has_no_opponent_private_card_and_baseline_does(self):
        first, second = self.state(0, 3, 1, 2, 1, 4), self.state(0, 2, 1, 2, 1, 4)
        np.testing.assert_array_equal(encode_actor_state(first), encode_actor_state(second))
        self.assertNotEqual(self.table.baseline_index(first), self.table.baseline_index(second))
        a, b = encode_baseline_state(first), encode_baseline_state(second)
        np.testing.assert_array_equal(np.flatnonzero(a != b), [1])
        np.testing.assert_array_equal(a[2:], encode_public_state(first))

    def test_round_transition_last_action_and_board_rank(self):
        public = encode_public_state(self.state(0, 3, 1, 2, 1, 4))
        np.testing.assert_array_equal(public[22:25], [2, -127, -127])
        self.assertEqual(public[3], 0)
        self.assertEqual(public[4], np.float32(6 / 2.6))
        self.assertEqual(public[5], 0)
        self.assertEqual(public[6], np.float32(2 / 2.6))
        self.assertEqual(public[8], 1)
        self.assertEqual(public[10], 1)
        self.assertEqual(public[15], 1)
        np.testing.assert_array_equal(np.flatnonzero(public[25:]), [0, 2, 9])

    def test_complete_tables_and_own_action_sequences(self):
        self.assertEqual(self.table.features.shape, (936, 58))
        self.assertEqual(self.table.baseline_features.shape, (3780, 59))
        self.assertEqual(self.table.legal_masks.shape, (936, 3))
        self.assertEqual(self.table.baseline_legal_masks.shape, (3780, 3))
        self.assertEqual(self.table.public_features.shape, (936, 57))
        self.assertEqual(self.table.range_idxs.dtype, np.int64)
        seen, baseline_seen = set(), set()
        stack = [(self.game.new_initial_state(), ((), ()))]
        while stack:
            state, histories = stack.pop()
            if state.is_terminal():
                continue
            if state.is_chance_node():
                stack.extend((state.child(action), histories) for action, _ in state.chance_outcomes())
                continue
            index, baseline_index = self.table.index(state), self.table.baseline_index(state)
            seen.add(index)
            baseline_seen.add(baseline_index)
            np.testing.assert_array_equal(self.table.features[index], encode_actor_state(state))
            np.testing.assert_array_equal(self.table.baseline_features[baseline_index], encode_baseline_state(state))
            for mask in (self.table.legal_masks[index], self.table.baseline_legal_masks[baseline_index]):
                np.testing.assert_array_equal(mask, state.legal_actions_mask())
            player = state.current_player()
            key = player, state.information_state_string(player)
            record = self.table.catalog[key]
            self.assertEqual(record.player, player)
            self.assertEqual(record.key, key)
            self.assertEqual(record.own_action_sequence, histories[player])
            for action in state.legal_actions():
                next_histories = list(histories)
                next_histories[player] += ((key, action),)
                stack.append((state.child(action), tuple(next_histories)))
        self.assertEqual((len(seen), len(baseline_seen)), (936, 3780))

    def test_rejects_other_games_and_nondecision_rows(self):
        for specification in ("kuhn_poker", "leduc_poker(players=3)",
                              "leduc_poker(action_mapping=true)", "leduc_poker(suit_isomorphism=true)"):
            with self.subTest(game=specification), self.assertRaises(ValueError):
                build_leduc_info_table(pyspiel.load_game(specification))
        for state in (self.game.new_initial_state(), self.state(0, 3, 2, 0)):
            for function in (encode_public_state, encode_actor_state, encode_baseline_state,
                             self.table.index, self.table.baseline_index):
                with self.subTest(function=function), self.assertRaises(ValueError):
                    function(state)

    @unittest.skipUnless(os.environ.get("STEINBERGER_DREAM_ROOT"), "Native DREAM oracle not configured")
    def test_all_native_deals_features_legality_and_rewards(self):
        root = Path(os.environ["STEINBERGER_DREAM_ROOT"]).resolve()
        self.assertTrue((root / "PokerRL").is_dir())
        sys.path.insert(0, str(root))
        try:
            from PokerRL.game.games import StandardLeduc
            from PokerRL.game.poker_env_args import LimitPokerEnvArgs
            from PokerRL.game.wrappers import FlatLimitPokerEnvBuilder
        finally:
            sys.path.pop(0)
        builder = FlatLimitPokerEnvBuilder(env_cls=StandardLeduc, env_args=LimitPokerEnvArgs(n_seats=2))
        wrapper = builder.get_new_wrapper(is_evaluating=True)
        native = wrapper.env
        self.assertEqual(builder.pub_obs_size, 57)
        self.assertEqual(builder.obs_board_idxs, [22, 23, 24])
        self.assertEqual(native.REWARD_SCALAR, REWARD_SCALE)
        counts, seen, baseline_seen = {"decisions": 0, "terminals": 0}, set(), set()

        def walk(state, public_card, done=False, reward=None):
            if state.is_chance_node():
                self.assertIn(public_card, dict(state.chance_outcomes()))
                state = state.child(public_card)
            self.assertEqual(state.is_terminal(), done, state.history())
            if done:
                counts["terminals"] += 1
                np.testing.assert_allclose(state.returns(), np.asarray(reward) * REWARD_SCALE,
                                           atol=1e-6, rtol=0)
                return
            counts["decisions"] += 1
            player = state.current_player()
            self.assertEqual(player, native.current_player.seat_id)
            self.assertEqual(state.legal_actions(), native.get_legal_actions())
            public = wrapper.get_current_obs()
            private = [native.get_range_idx(p_id=seat) for seat in (0, 1)]
            index, baseline_index = self.table.index(state), self.table.baseline_index(state)
            seen.add(index)
            baseline_seen.add(baseline_index)
            np.testing.assert_array_equal(self.table.features[index],
                np.concatenate(([private[player]], public)), err_msg=str(state.history()))
            np.testing.assert_array_equal(self.table.baseline_features[baseline_index],
                np.concatenate((private, public)), err_msg=str(state.history()))
            saved = wrapper.state_dict()
            for action in state.legal_actions():
                wrapper.load_state_dict(saved)
                _, next_reward, next_done, _ = wrapper.step(action)
                walk(state.child(action), public_card, next_done, next_reward)
            wrapper.load_state_dict(saved)

        for card_zero, card_one, public_card in itertools.permutations(range(6), 3):
            wrapper.reset()
            cards = native.cards_state_dict()
            cards["hand"] = [np.asarray([[card // 2, card % 2]], dtype=np.int8)
                             for card in (card_zero, card_one)]
            remaining = [public_card] + [card for card in range(6)
                if card not in (card_zero, card_one, public_card)]
            cards["deck"]["deck_remaining"] = np.asarray(
                [[card // 2, card % 2] for card in remaining], dtype=np.int8)
            native.load_cards_state_dict(cards)
            walk(self.state(card_zero, card_one), public_card)
        self.assertEqual(counts, {"decisions": 4320, "terminals": 5880})
        self.assertEqual((len(seen), len(baseline_seen)), (936, 3780))


if __name__ == "__main__":
    unittest.main()
