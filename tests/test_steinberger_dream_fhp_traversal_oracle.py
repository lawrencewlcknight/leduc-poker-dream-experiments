"""Fixed-stream FHP oracle against the released DREAM sampler.

The native poker environment is adapted to the thesis's betting rules, with
the original 79-value public observation retained. Only card lookup and hand
ranking replace the platform-specific PokerRL C++ dependency. The unmodified
author sampler executes its own importance weights and baseline corrections.
Set STEINBERGER_DREAM_ROOT to the pinned, unmodified DREAM checkout.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch

DREAM_ROOT = os.environ.get("STEINBERGER_DREAM_ROOT") or os.environ.get("STEINBERGER_DREAM_SOURCE")


def policy(legal, kind):
    result = np.zeros(3, dtype=np.float32)
    if kind == "zero_probability":
        result[1 if 1 in legal else legal[0]] = 1.0
    else:
        weights = np.ones(3, dtype=np.float32) if kind == "uniform" else np.array([1., 2., 4.], dtype=np.float32)
        result[legal] = weights[legal]
        result /= result.sum()
    return result


def critic(state):
    history = state.history()
    offset = .007 * history[0] - .011 * history[2] + .025 * len(history)
    return np.array([offset - .3, offset + .15, offset + .45], dtype=np.float32)


@unittest.skipUnless(DREAM_ROOT, "Native DREAM checkout not specified")
class NativeDREAMFHPTraversalOracleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = Path(DREAM_ROOT).resolve()
        loaded = sys.modules.get("PokerRL")
        if loaded is not None and not Path(loaded.__file__).resolve().is_relative_to(source):
            raise RuntimeError("Run DREAM oracle in a fresh process with its bundled PokerRL")
        sys.path.insert(0, str(source))
        feature_tests = Path(__file__).with_name("test_steinberger_dream_fhp_features.py")
        spec = importlib.util.spec_from_file_location("dream_fhp_native_feature_helpers", feature_tests)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        cls.builder = module.make_native_builder()
        from DREAM_and_DeepCFR.workers.la.sampling_algorithms.LearnedBaselineSampler import LearnedBaselineSampler
        from dream_poker.steinberger_dream_fhp import DreamFHPSolver
        cls.port = DreamFHPSolver(config=dict(
            logical_shards=1, num_traversals=1, advantage_train_steps=1,
            baseline_train_steps=1, batch_size=1, baseline_batch_size=1,
            memory_capacity=256, baseline_memory_capacity=256,
            torch_num_threads=1), seed=41)
        cls.native = LearnedBaselineSampler(cls.builder,
            [SimpleNamespace(device="cpu", add=lambda **kwargs: None) for _ in range(2)],
            baseline_net=None, baseline_buf=None, eps=.5, avrg_buffers=None)

    def test_fixed_deals_both_players_and_exploration_streams(self):
        native, port = self.native, self.port
        wrapper, encoder = native._env_wrapper, port.encoder
        env, original_step = wrapper.env, wrapper.step
        # Retain the source history geometry and reward units, adapting only
        # the live game rules. The extra unused flop history slots remain zero.
        env.BIG_BET = 100
        env.MAX_N_RAISES_PER_ROUND = {0: 4, 1: 3}
        rng = np.random.RandomState(1251)
        deals = [tuple(rng.choice(52, size=7, replace=False)) for _ in range(8)]
        cases = advantage_count = baseline_count = zero_reach_rows = 0
        max_error = 0.

        def native_card(card):
            return (card // 4) * 4 + (3, 1, 0, 2)[card % 4]

        for kind, iteration in (("uniform", 1), ("dense", 7), ("zero_probability", 7)):
            for selected in (0, 1, -1):
                def choose(probabilities):
                    positive = np.flatnonzero(np.asarray(probabilities) > 0)
                    return int(positive[min(selected, len(positive) - 1)])

                for deal in deals:
                    private, public = deal[:4], sorted(deal[4:], key=native_card)
                    wrapper.reset()
                    cards = env.cards_state_dict()
                    card2d = lambda card: [native_card(card) // 4, native_card(card) % 4]
                    hands = [np.asarray([card2d(c) for c in private[p*2:p*2+2]], dtype=np.int8)
                             for p in (0, 1)]
                    cards["hand"] = hands
                    remaining = list(public) + [c for c in range(52) if c not in deal]
                    cards["deck"]["deck_remaining"] = np.asarray([card2d(c) for c in remaining], dtype=np.int8)
                    env.load_cards_state_dict(cards)
                    native_initial = wrapper.state_dict()
                    ranges = [int(self.builder.lut_holder.get_range_idx_from_hole_cards(hand)) for hand in hands]
                    initial = port.game.new_initial_state()
                    for card in private:
                        initial.apply_action(int(card))
                    for traverser in (0, 1):
                        with self.subTest(deal=deal, traverser=traverser, policy=kind, selector=selected):
                            native_rows, port_rows = [[], []], [[], []]
                            native_draws, port_draws = [], []
                            observations, prefixes = {}, {}
                            live_state, sample_reach, target_reach = initial, np.float32(1), 1.

                            def key(obs):
                                return np.asarray(obs, dtype=np.float32).tobytes()

                            def register(obs, state):
                                observations[key(obs)] = state
                                prefixes[key(obs)] = (float(sample_reach), target_reach)

                            wrapper.load_state_dict(native_initial)
                            register(wrapper.get_current_obs(), initial)

                            def step_native(action):
                                nonlocal live_state, sample_reach, target_reach
                                legal = live_state.legal_actions()
                                pi = policy(legal, kind)
                                if live_state.current_player() == traverser:
                                    q = .5*pi + .5*np.isin(np.arange(3), legal).astype(np.float32)/len(legal)
                                    sample_reach = np.float32(sample_reach*q[action]*len(legal))
                                    target_reach *= float(pi[action])
                                live_state = live_state.child(int(action))
                                if live_state.is_chance_node():
                                    for card in public:
                                        live_state = live_state.child(int(card))
                                result = original_step(action)
                                register(result[0], live_state)
                                return result

                            def record_adv(owner, **row):
                                nonlocal zero_reach_rows
                                state = observations[key(row["pub_obs"])]
                                self.assertEqual(state.current_player(), owner)
                                record = encoder.encode(state)
                                features, _ = encoder.encode_batch(record)
                                np.testing.assert_array_equal(features[0].numpy(),
                                    np.concatenate(([row["range_idx"]], row["pub_obs"])).astype(np.float32))
                                prefix, target_prefix = prefixes[key(row["pub_obs"])]
                                self.assertAlmostEqual(float(row["iteration"]), iteration/prefix, delta=5e-5)
                                if target_prefix == 0:
                                    self.assertGreater(float(row["iteration"]), 0)
                                    zero_reach_rows += 1
                                native_rows[0].append((owner, record, row["adv"].cpu().numpy().copy(), float(row["iteration"])))

                            def record_baseline(**row):
                                state = observations[key(row["pub_obs"])]
                                self.assertEqual(int(row["range_idx_crazy_embedded"]), ranges[0]*10000+ranges[1])
                                record = encoder.encode_baseline(state)
                                features, _ = encoder.encode_baseline_batch(record)
                                np.testing.assert_array_equal(features[0].numpy(),
                                    np.concatenate((ranges, row["pub_obs"])).astype(np.float32))
                                done = bool(row["done"])
                                next_record = 0 if done else encoder.encode_baseline(observations[key(row["pub_obs_tp1"])])
                                native_rows[1].append((record, int(row["a"]), float(row["r"]), next_record,
                                    row["strat_tp1"].cpu().numpy().copy(), done))

                            class FixedStrategy:
                                def get_a_probs(inner, pub_obses, range_idxs, legal_actions_lists, to_np):
                                    result = np.stack([policy(legal, kind) for legal in legal_actions_lists])
                                    return result if to_np else torch.from_numpy(result)

                            class FixedBaseline:
                                def get_b(inner, pub_obses, range_idxs, legal_actions_lists, to_np):
                                    result = np.stack([critic(observations[key(obs)]) for obs in pub_obses])
                                    return result if to_np else torch.from_numpy(result)

                            native._adv_buffers = [SimpleNamespace(device="cpu", add=lambda owner=p, **row: record_adv(owner, **row)) for p in range(2)]
                            native._avrg_buffers = None
                            native._baseline_net = FixedBaseline()
                            native._baseline_buf = SimpleNamespace(add=record_baseline)
                            port.advantage_buffers = [[SimpleNamespace(add=lambda record, values, weight, owner=p:
                                port_rows[0].append((owner, record, np.asarray(values).copy(), float(weight))))] for p in range(2)]
                            port.baseline_buffers = [SimpleNamespace(add=lambda record, action, reward, next_record, next_policy, done:
                                port_rows[1].append((record, action, float(reward), next_record, np.asarray(next_policy).copy(), bool(done))))]
                            port._strategy = lambda record, player: policy(np.flatnonzero(encoder.encode_batch(record)[1][0].numpy()), kind)
                            port._baseline_values = lambda state, actor: critic(state)
                            board_stream = iter(public)
                            port._sample_chance = lambda state, actor: int(next(board_stream))

                            def draw_native(probabilities, num_samples):
                                native_draws.append(np.asarray(probabilities).copy())
                                return torch.tensor([choose(probabilities)])

                            def draw_port(probabilities, actor):
                                port_draws.append(np.asarray(probabilities).copy())
                                return choose(probabilities)

                            port._sample_action = draw_port
                            with mock.patch.object(wrapper, "step", side_effect=step_native), \
                                 mock.patch.object(torch, "multinomial", side_effect=draw_native):
                                native_value, native_pi = native._recursive_traversal(
                                    start_state_dict=native_initial, traverser=traverser, trav_depth=0,
                                    plyrs_range_idxs=ranges, iteration_strats=[FixedStrategy(), FixedStrategy()],
                                    cfr_iter=iteration-1, sample_reach=1.)
                            port_value, port_pi = port._traverse(initial, traverser, iteration, actor=0, sample_reach=1.)
                            np.testing.assert_allclose(port_draws, native_draws, atol=1e-7, rtol=1e-6)
                            np.testing.assert_allclose(port_pi, native_pi, atol=1e-7, rtol=1e-6)
                            self.assertAlmostEqual(float(port_value), float(native_value), delta=8e-5)
                            self.assertEqual(len(native_rows[0]), len(port_rows[0]))
                            for expected, actual in zip(native_rows[0], port_rows[0]):
                                self.assertEqual(actual[:2], expected[:2])
                                np.testing.assert_allclose(actual[2], expected[2], atol=3e-5, rtol=4e-6)
                                self.assertAlmostEqual(actual[3], expected[3], delta=5e-5)
                                max_error = max(max_error, float(np.max(np.abs(actual[2]-expected[2]))))
                            self.assertEqual(len(native_rows[1]), len(port_rows[1]))
                            for expected, actual in zip(native_rows[1], port_rows[1]):
                                self.assertEqual(actual[:2], expected[:2])
                                self.assertAlmostEqual(actual[2], expected[2], delta=1e-7)
                                self.assertEqual(actual[3], expected[3])
                                np.testing.assert_array_equal(actual[4], expected[4])
                                self.assertEqual(actual[5], expected[5])
                            cases += 1
                            advantage_count += len(native_rows[0])
                            baseline_count += len(native_rows[1])
        self.assertEqual(cases, 144)
        self.assertGreater(zero_reach_rows, 0)
        print(f"Native DREAM FHP traversal oracle: {cases} cases, {advantage_count} regret rows, "
              f"{baseline_count} critic rows, {zero_reach_rows} zero-target-reach rows; "
              f"maximum float32 regret error {max_error:.9g}")
