"""Fixed-stream oracle against the actual released DREAM sampler.

Set STEINBERGER_DREAM_ROOT to the unmodified DREAM checkout at commit
d2c5e31da09b26103051c58f5040399987668bbd, using its bundled PokerRL.
Policies/critic and cards/action draws are controlled to isolate sampler
semantics. No native source is copied. Network fitting has separate tests.
"""
from __future__ import annotations

import itertools
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch

DREAM_ROOT = os.environ.get("STEINBERGER_DREAM_ROOT") or os.environ.get("STEINBERGER_DREAM_SOURCE")


def _policy(legal, kind):
    result = np.zeros(3, dtype=np.float32)
    if kind == "zero_probability":
        result[1 if 1 in legal else legal[0]] = 1.0
    else:
        weights = np.ones(3, dtype=np.float32) if kind == "uniform" else np.array([1., 2., 4.], dtype=np.float32)
        result[legal] = weights[legal]
        result /= result.sum()
    return result


def _critic(state):
    """A nonzero P0 baseline depending on both private cards and history."""
    history = state.history()
    offset = .07 * history[0] - .11 * history[1] + .025 * len(history)
    return np.array([offset - .3, offset + .15, offset + .45], dtype=np.float32)


@unittest.skipUnless(DREAM_ROOT, "Native DREAM checkout not specified")
class NativeDREAMTraversalOracleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = Path(DREAM_ROOT).resolve()
        loaded = sys.modules.get("PokerRL")
        if loaded is not None and not Path(loaded.__file__).resolve().is_relative_to(source):
            raise RuntimeError("Run DREAM oracle in a fresh process with its bundled PokerRL")
        sys.path.insert(0, str(source))
        from DREAM_and_DeepCFR.workers.la.sampling_algorithms.LearnedBaselineSampler import LearnedBaselineSampler
        from PokerRL.game.games import StandardLeduc
        from PokerRL.game.poker_env_args import LimitPokerEnvArgs
        from PokerRL.game.wrappers import FlatLimitPokerEnvBuilder
        from dream_poker.steinberger_dream import SteinbergerDREAMSolver

        cls.builder = FlatLimitPokerEnvBuilder(env_cls=StandardLeduc, env_args=LimitPokerEnvArgs(n_seats=2))
        cls.port = SteinbergerDREAMSolver(config=dict(
            num_traversals=1, advantage_train_steps=1, baseline_train_steps=1,
            average_train_steps=1, batch_size=1, baseline_batch_size=1,
            average_batch_size=1, memory_capacity=256, average_memory_capacity=256,
            baseline_memory_capacity=256, torch_num_threads=1), seed=41)
        cls.native = LearnedBaselineSampler(cls.builder,
            [SimpleNamespace(device="cpu", add=lambda **kwargs: None) for _ in range(2)],
            baseline_net=None, baseline_buf=None, eps=.5,
            avrg_buffers=[SimpleNamespace(device="cpu", add=lambda **kwargs: None) for _ in range(2)])

    def test_all_deals_players_and_action_streams(self):
        native, port = self.native, self.port
        wrapper = native._env_wrapper
        env = wrapper.env
        original_step = wrapper.step
        cases = advantage_count = average_count = baseline_count = zero_reach_rows = 0
        max_error = 0.0

        # Uniform corresponds to source iteration zero; later sparse policies
        # force traverser exploration through zero target-policy probability.
        for kind, iteration in (("uniform", 1), ("dense", 7), ("zero_probability", 7)):
            for selected in (0, 1, -1):
                def choose(probabilities):
                    positive = np.flatnonzero(np.asarray(probabilities) > 0)
                    return int(positive[min(selected, len(positive) - 1)])

                for private0, private1, public in itertools.permutations(range(6), 3):
                    wrapper.reset()
                    card2d = lambda card: [card // 2, card % 2]
                    cards = env.cards_state_dict()
                    cards["hand"] = [np.asarray([card2d(card)], dtype=np.int8) for card in (private0, private1)]
                    remaining = [public] + [card for card in range(6) if card not in (private0, private1, public)]
                    cards["deck"]["deck_remaining"] = np.asarray([card2d(card) for card in remaining], dtype=np.int8)
                    env.load_cards_state_dict(cards)
                    native_initial = wrapper.state_dict()
                    initial = port.game.new_initial_state().child(private0).child(private1)
                    for traverser in (0, 1):
                        with self.subTest(cards=(private0, private1, public), traverser=traverser, policy=kind, selector=selected):
                            native_rows, port_rows = [[], [], []], [[], [], []]
                            native_draws, port_draws = [], []
                            observations, prefixes = {}, {}
                            live_state, sample_reach, target_reach = initial, np.float32(1), 1.0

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
                                pi = _policy(legal, kind)
                                if live_state.current_player() == traverser:
                                    q = .5 * pi + .5 * np.isin(np.arange(3), legal).astype(np.float32) / len(legal)
                                    sample_reach = np.float32(sample_reach * q[action] * len(legal))
                                    target_reach *= float(pi[action])
                                live_state = live_state.child(int(action))
                                if live_state.is_chance_node():
                                    live_state = live_state.child(public)
                                result = original_step(action)
                                register(result[0], live_state)
                                return result

                            def record_adv(owner, **row):
                                nonlocal zero_reach_rows
                                state = observations[key(row["pub_obs"])]
                                self.assertEqual(state.current_player(), owner)
                                self.assertEqual(int(row["range_idx"]), (private0, private1)[owner])
                                idx = port.table.index(state)
                                np.testing.assert_array_equal(port.table.features[idx],
                                    np.concatenate(([row["range_idx"]], row["pub_obs"])).astype(np.float32))
                                prefix, target_prefix = prefixes[key(row["pub_obs"])]
                                self.assertAlmostEqual(float(row["iteration"]), iteration / prefix, delta=2e-5)
                                if target_prefix == 0:
                                    self.assertGreater(float(row["iteration"]), 0)
                                    zero_reach_rows += 1
                                native_rows[0].append((owner, idx, row["adv"].cpu().numpy().copy(), float(row["iteration"])))

                            def record_average(owner, **row):
                                state = observations[key(row["pub_obs"])]
                                self.assertNotEqual(owner, traverser)
                                self.assertEqual(state.current_player(), owner)
                                native_rows[1].append((owner, port.table.index(state),
                                    row["a_probs"].cpu().numpy().copy(), float(row["iteration"])))

                            def record_baseline(**row):
                                state = observations[key(row["pub_obs"])]
                                self.assertEqual(int(row["range_idx_crazy_embedded"]), private0 * 10000 + private1)
                                idx = port.table.baseline_index(state)
                                np.testing.assert_array_equal(port.table.baseline_features[idx],
                                    np.concatenate(([private0, private1], row["pub_obs"])).astype(np.float32))
                                done = bool(row["done"])
                                next_idx = -1 if done else port.table.baseline_index(observations[key(row["pub_obs_tp1"])])
                                native_rows[2].append((idx, int(row["a"]), float(row["r"]), next_idx,
                                    row["strat_tp1"].cpu().numpy().copy(), done))

                            class FixedStrategy:
                                def get_a_probs(inner, pub_obses, range_idxs, legal_actions_lists, to_np):
                                    result = np.stack([_policy(legal, kind) for legal in legal_actions_lists])
                                    return result if to_np else torch.from_numpy(result)

                            class FixedBaseline:
                                def get_b(inner, pub_obses, range_idxs, legal_actions_lists, to_np):
                                    for value in range_idxs:
                                        self.assertEqual(int(value), private0 * 10000 + private1)
                                    result = np.stack([_critic(observations[key(obs)]) for obs in pub_obses])
                                    return result if to_np else torch.from_numpy(result)

                            native._adv_buffers = [SimpleNamespace(device="cpu", add=lambda owner=p, **row: record_adv(owner, **row)) for p in range(2)]
                            native._avrg_buffers = [SimpleNamespace(device="cpu", add=lambda owner=p, **row: record_average(owner, **row)) for p in range(2)]
                            native._baseline_net = FixedBaseline()
                            native._baseline_buf = SimpleNamespace(add=record_baseline)
                            port.advantage_buffers = [SimpleNamespace(add=lambda idx, values, weight, owner=p:
                                port_rows[0].append((owner, idx, np.asarray(values).copy(), float(weight)))) for p in range(2)]
                            port.average_buffers = [SimpleNamespace(add=lambda idx, values, weight, owner=p:
                                port_rows[1].append((owner, idx, np.asarray(values).copy(), float(weight)))) for p in range(2)]
                            port.baseline_buffer = SimpleNamespace(add=lambda idx, action, reward, next_idx, next_policy, done:
                                port_rows[2].append((idx, action, float(reward), next_idx, np.asarray(next_policy).copy(), bool(done))))
                            port._strategy = lambda idx, player: _policy(np.flatnonzero(port.table.legal_masks[idx]), kind)
                            port._baseline_values = _critic
                            port._sample_chance = lambda state: public

                            def draw_native(probabilities, num_samples):
                                native_draws.append(np.asarray(probabilities).copy())
                                return torch.tensor([choose(probabilities)])

                            def draw_port(probabilities):
                                port_draws.append(np.asarray(probabilities).copy())
                                return choose(probabilities)

                            port._sample_action = draw_port
                            with mock.patch.object(wrapper, "step", side_effect=step_native), \
                                 mock.patch.object(torch, "multinomial", side_effect=draw_native):
                                native_value, native_pi = native._recursive_traversal(
                                    start_state_dict=native_initial, traverser=traverser, trav_depth=0,
                                    plyrs_range_idxs=[private0, private1], iteration_strats=[FixedStrategy(), FixedStrategy()],
                                    cfr_iter=iteration - 1, sample_reach=1.0)
                            port_value, port_pi = port._traverse(initial, traverser, iteration=iteration, sample_reach=1.0)
                            np.testing.assert_allclose(port_draws, native_draws, atol=1e-7, rtol=1e-6)
                            np.testing.assert_allclose(port_pi, native_pi, atol=1e-7, rtol=1e-6)
                            self.assertAlmostEqual(float(port_value), float(native_value), delta=3e-5)
                            for row_kind in (0, 1):
                                self.assertEqual(len(native_rows[row_kind]), len(port_rows[row_kind]))
                                for expected, actual in zip(native_rows[row_kind], port_rows[row_kind]):
                                    self.assertEqual(actual[:2], expected[:2])
                                    np.testing.assert_allclose(actual[2], expected[2], atol=1e-5, rtol=3e-6)
                                    self.assertAlmostEqual(actual[3], expected[3], delta=2e-5)
                                    max_error = max(max_error, float(np.max(np.abs(actual[2] - expected[2]))))
                            self.assertEqual(len(native_rows[2]), len(port_rows[2]))
                            for expected, actual in zip(native_rows[2], port_rows[2]):
                                self.assertEqual(actual[:2], expected[:2])
                                self.assertAlmostEqual(actual[2], expected[2], delta=1e-7)
                                self.assertEqual(actual[3], expected[3])
                                np.testing.assert_array_equal(actual[4], expected[4])
                                self.assertEqual(actual[5], expected[5])
                            cases += 1
                            advantage_count += len(native_rows[0])
                            average_count += len(native_rows[1])
                            baseline_count += len(native_rows[2])

        self.assertEqual(cases, 2160)
        self.assertGreater(zero_reach_rows, 100)
        self.assertEqual(baseline_count, advantage_count + average_count)
        print(f"Native DREAM traversal oracle: {cases} cases; {advantage_count} advantage, "
              f"{average_count} average, {baseline_count} critic rows; {zero_reach_rows} zero-target-reach "
              f"advantage rows; maximum float32 target error {max_error:.9g}")

    def test_expected_sarsa_targets_use_stored_policy_and_terminal_mask(self):
        """Run the upstream learner's target code, not a duplicated equation."""
        from DREAM_and_DeepCFR.workers.la.sampling_algorithms.LearnedBaselineLearner import BaselineWrapper

        port = self.port
        features = torch.from_numpy(port.table.baseline_features)
        masks = torch.from_numpy(port.table.baseline_legal_masks)
        # The same private deal persists through a transition. Public states
        # may differ, and terminal next-state representations are discarded.
        same_deal = torch.nonzero((features[:, :2] == features[0, :2]).all(-1)).flatten()
        self.assertGreaterEqual(len(same_deal), 6)
        ids = same_deal[:4]
        next_safe_ids = same_deal[torch.tensor([4, 5, 2, 3])]
        next_ids = next_safe_ids.clone()
        next_ids[2:] = -1
        done = torch.tensor([False, False, True, True])
        rewards = torch.tensor([.1, -.2, 1.25, -2.5])
        actions = masks[ids].argmax(-1)
        next_policies = torch.zeros((4, 3))
        next_policies[0, masks[next_safe_ids[0]].argmax()] = 1.0
        next_policies[1] = masks[next_safe_ids[1]] * torch.tensor([1., 2., 4.])
        next_policies[1] /= next_policies[1].sum()

        class NativeNetAdapter:
            # Only translate the feature container. The native learner executes
            # its own detached bootstrap, legal mask, stored-policy expectation
            # and terminal mask. Neural parity is checked in the core tests.
            def __call__(inner, pub_obses, range_idxs, legal_action_masks):
                private = torch.stack((range_idxs // 10000, range_idxs % 10000), -1)
                inputs = torch.cat((private.to(torch.float32), pub_obses), -1)
                return port.baseline_network(inputs, legal_action_masks)

        native_batch = (
            features[ids, 2:],
            (features[ids, 0] * 10000 + features[ids, 1]).long(),
            masks[ids], actions, rewards,
            features[next_safe_ids, 2:], masks[next_safe_ids].bool(),
            done.float(), next_policies,
        )
        captured = {}

        def capture(pred, target):
            self.assertTrue(pred.requires_grad)
            self.assertFalse(target.requires_grad)
            captured["pred"] = pred.detach()
            captured["target"] = target.detach()
            captured["gradients"] = torch.autograd.grad(
                torch.nn.functional.mse_loss(pred, target), tuple(port.baseline_network.parameters()))

        native = SimpleNamespace(_net=NativeNetAdapter(), _args=SimpleNamespace(batch_size=4),
            _batch_arranged=torch.arange(4), _minus_e20=torch.full((4, 3), -10e20), device="cpu")
        BaselineWrapper._mini_batch_loop(native,
            buffer=SimpleNamespace(sample=lambda **kwargs: native_batch),
            grad_mngr=SimpleNamespace(backprop=capture))
        batch = (ids, actions, rewards, next_ids, next_policies, done)
        with mock.patch.object(port, "_strategy", side_effect=AssertionError("Must use replay's stored next policy")):
            actual = port._baseline_targets(batch)
        # The port omits terminal rows from the neural forward (batch two),
        # whereas upstream evaluates all four then masks. BLAS may differ in
        # its last float32 bits across these batch shapes.
        torch.testing.assert_close(actual, captured["target"], atol=3e-7, rtol=2e-6)
        torch.testing.assert_close(actual[2:], rewards[2:], atol=0, rtol=0)
        prediction = port.baseline_network(features[ids], masks[ids]).gather(1, actions[:, None]).squeeze(1)
        gradients = torch.autograd.grad(torch.nn.functional.mse_loss(prediction, actual),
                                       tuple(port.baseline_network.parameters()))
        for expected, gradient in zip(captured["gradients"], gradients):
            torch.testing.assert_close(gradient, expected, atol=5e-7, rtol=3e-5)

    def test_native_advantage_and_average_reservoir_replacement_and_sampling(self):
        from DREAM_and_DeepCFR.workers.la.buffers.AdvReservoirBuffer import AdvReservoirBuffer
        from DREAM_and_DeepCFR.workers.la.buffers.AvrgReservoirBuffer import AvrgReservoirBuffer
        from dream_poker.steinberger_dream_replay import DreamReservoir

        rng_np, rng_torch = np.random.get_state(), torch.get_rng_state()
        try:
            table = self.port.table
            for native_type, average in ((AdvReservoirBuffer, False), (AvrgReservoirBuffer, True)):
                with self.subTest(buffer=native_type.__name__):
                    native = native_type(owner=0, nn_type="feedforward", max_size=4,
                        env_bldr=self.builder, iter_weighting_exponent=1.0)
                    port = DreamReservoir(4)
                    np.random.seed(739)
                    accepted_count = 0
                    latest_accepted = None
                    for row in range(80):
                        idx = row % len(table.features)
                        feature = table.features[idx]
                        mask = torch.from_numpy(table.legal_masks[idx])
                        legal = np.flatnonzero(table.legal_masks[idx]).tolist()
                        target = (_policy(legal, "dense") if average else
                                  np.array([row / 4, -row / 2, .5], dtype=np.float32))
                        # These are sampling-corrected labels, so they can fall
                        # as well as rise. Normalizing by maximum is incorrect.
                        weight = (8., .5, 32., 1., 16., .25, 4., 2.)[row % 8]
                        state = np.random.get_state()
                        if average:
                            native.add(pub_obs=feature[1:], range_idx=int(feature[0]),
                                legal_actions_list=legal, a_probs=torch.from_numpy(target), iteration=weight)
                        else:
                            native.add(pub_obs=feature[1:], range_idx=int(feature[0]),
                                legal_action_mask=mask, adv=torch.from_numpy(target), iteration=weight)
                        np.random.set_state(state)
                        accepted = port.add(idx, target, weight)
                        if accepted:
                            latest_accepted = weight
                            accepted_count += 1
                        self.assertEqual(port.size, native.size)
                        self.assertEqual(port.n_entries_seen, native.n_entries_seen)
                        self.assertEqual(port.last_accepted_weight, latest_accepted)
                        self.assertEqual(port.last_accepted_weight, float(native._last_iterationation_seen))
                        active = port.ids[:port.size].numpy()
                        torch.testing.assert_close(native._pub_obs_buffer[:native.size],
                            torch.from_numpy(table.features[active, 1:]), atol=0, rtol=0)
                        torch.testing.assert_close(native._range_idx_buffer[:native.size],
                            torch.from_numpy(table.features[active, 0]).long(), atol=0, rtol=0)
                        torch.testing.assert_close(native._legal_action_mask_buffer[:native.size],
                            torch.from_numpy(table.legal_masks[active]), atol=0, rtol=0)
                        values = native._a_probs_buffer if average else native._adv_buffer
                        torch.testing.assert_close(values[:native.size], port.targets[:port.size], atol=0, rtol=0)
                        torch.testing.assert_close(native._iteration_buffer[:native.size],
                            port.weights[:port.size], atol=0, rtol=0)
                    self.assertGreater(accepted_count, 4)
                    self.assertLess(accepted_count, 80)
                    torch.manual_seed(833)
                    state = torch.get_rng_state()
                    expected = native.sample(batch_size=23, device="cpu")
                    torch.set_rng_state(state)
                    ids, targets, weights = port.sample(23)
                    torch.testing.assert_close(expected[0], torch.from_numpy(table.features[ids, 1:]), atol=0, rtol=0)
                    torch.testing.assert_close(expected[3], targets, atol=0, rtol=0)
                    torch.testing.assert_close(expected[4], weights, atol=0, rtol=0)
                    self.assertLess(len(torch.unique(ids)), len(ids))  # With replacement.
        finally:
            np.random.set_state(rng_np)
            torch.set_rng_state(rng_torch)

    def test_native_circular_replay_wraparound_and_sampling(self):
        from DREAM_and_DeepCFR.workers.la.buffers.CrazyBaselineQCircularBuffer import CrazyBaselineQCircularBuffer
        from dream_poker.steinberger_dream_replay import DreamBaselineReplay

        table = self.port.table
        native = CrazyBaselineQCircularBuffer(owner=None, max_size=4,
            env_bldr=self.builder, nn_type="feedforward")
        port = DreamBaselineReplay(4)
        for row in range(13):
            idx = row
            next_safe_id = row + 1
            feature = table.baseline_features[idx]
            next_feature = table.baseline_features[next_safe_id]
            mask = torch.from_numpy(table.baseline_legal_masks[idx])
            next_mask = torch.from_numpy(table.baseline_legal_masks[next_safe_id])
            action = int(mask.argmax())
            done = row % 3 == 0
            reward = float(row / 4 if done else 0)
            policy = np.zeros(3, dtype=np.float32) if done else _policy(np.flatnonzero(next_mask), "dense")
            native.add(pub_obs=feature[2:], range_idx_crazy_embedded=int(feature[0] * 10000 + feature[1]),
                legal_action_mask=mask, r=reward, a=action, done=done,
                legal_action_mask_tp1=next_mask, pub_obs_tp1=next_feature[2:], strat_tp1=torch.from_numpy(policy))
            port.add(idx, action, reward, -1 if done else next_safe_id, policy, done)
            self.assertEqual(native._top, port.top)
            self.assertEqual(native.size, port.size)
            torch.testing.assert_close(native._r_buffer[:native.size], port.rewards[:port.size], atol=0, rtol=0)
            torch.testing.assert_close(native._strat_tp1_buffer[:native.size], port.next_policies[:port.size], atol=0, rtol=0)

        rng_torch = torch.get_rng_state()
        try:
            torch.manual_seed(967)
            state = torch.get_rng_state()
            expected = native.sample(batch_size=19, device="cpu")
            torch.set_rng_state(state)
            ids, actions, rewards, next_ids, policies, done = port.sample(19)
            torch.testing.assert_close(expected[0], torch.from_numpy(table.baseline_features[ids, 2:]), atol=0, rtol=0)
            torch.testing.assert_close(expected[3], actions, atol=0, rtol=0)
            torch.testing.assert_close(expected[4], rewards, atol=0, rtol=0)
            torch.testing.assert_close(expected[5][~done], torch.from_numpy(table.baseline_features[next_ids[~done], 2:]), atol=0, rtol=0)
            torch.testing.assert_close(expected[7], done.float(), atol=0, rtol=0)
            torch.testing.assert_close(expected[8], policies, atol=0, rtol=0)
        finally:
            torch.set_rng_state(rng_torch)


if __name__ == "__main__":
    unittest.main()
