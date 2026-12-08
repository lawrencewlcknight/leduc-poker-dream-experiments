"""DREAM actor/critic semantics, source aggregation and exact continuation."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from dream_poker.steinberger_dream_fhp import DEFAULT_CONFIG, DreamFHPSolver, mean_shard_gradients
from dream_poker.steinberger_dream_fhp_game import load_fhp_game
from dream_poker.steinberger_dream_fhp_storage import CompactAdvantageReplay, CompactBaselineReplay, BaselineBatch


SMALL = dict(logical_shards=12, num_traversals=1, advantage_train_steps=1,
    batch_size=2, memory_capacity=13, baseline_train_steps=1, baseline_batch_size=2,
    baseline_memory_capacity=17, torch_num_threads=1, archive_chunk_iterations=2,
    inference_cache_size=128)


def first_decision():
    state = load_fhp_game().new_initial_state()
    for card in (0, 1, 2, 3):
        state.apply_action(card)
    return state


def assert_equal(case, left, right):
    if isinstance(left, torch.Tensor):
        case.assertTrue(torch.equal(left, right))
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right)
    elif isinstance(left, dict):
        case.assertEqual(set(left), set(right))
        for key in left:
            assert_equal(case, left[key], right[key])
    elif isinstance(left, (list, tuple)):
        case.assertEqual(len(left), len(right))
        for a, b in zip(left, right):
            assert_equal(case, a, b)
    else:
        case.assertEqual(left, right)


class ShardGradientTests(unittest.TestCase):
    def test_twelve_actor_mean_matches_literal_source_without_local_clipping(self):
        class Encoder:
            def encode_batch(self, records, device='cpu'):
                return (torch.tensor(records.astype(np.float32)[:, None], device=device),
                        torch.ones((len(records), 3), device=device))
        class Net(torch.nn.Linear):
            def forward(self, x, masks):
                return super().forward(x) * masks
        network = Net(1, 3, bias=False)
        with torch.no_grad():
            network.weight.copy_(torch.tensor([[.1], [.2], [.3]]))
        buffers, generators = [], []
        for actor in range(12):
            buffer = CompactAdvantageReplay(10, np.random.RandomState(actor))
            for item in range(1 if actor == 11 else 4):
                buffer.add(item + 1, [actor, actor * 2, -actor], [8., .25, 2., .5][item])
            buffers.append(buffer)
            generators.append(torch.Generator().manual_seed(actor + 71))
        states = [generator.get_state() for generator in generators]
        actual, loss, count = mean_shard_gradients(network, buffers, Encoder(), generators, batch_size=2)
        expected, losses = [], []
        for actor in range(11):
            generator = torch.Generator().set_state(states[actor])
            batch = buffers[actor].sample(2, generator)
            features, masks = Encoder().encode_batch(batch.records)
            network.zero_grad(set_to_none=True)
            local_loss = ((network(features, masks) - batch.targets).square() * batch.loss_weights[:, None]).mean()
            local_loss.backward()
            expected.append(network.weight.grad.clone())
            losses.append(local_loss.item())
        self.assertEqual(count, 11)
        self.assertTrue(torch.equal(actual['weight'], torch.stack(expected).mean(0)))
        self.assertEqual(loss, float(np.mean(losses)))
        self.assertTrue(torch.equal(generators[11].get_state(), states[11]))
        self.assertGreater(actual['weight'].norm().item(), 1.)


class SolverTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def solver(self, directory='archive', **config):
        return DreamFHPSolver({**SMALL, **config}, seed=1234, archive_dir=self.root / directory)

    def test_default_integer_sharding_and_private_actor_streams(self):
        self.assertEqual(DEFAULT_CONFIG['logical_shards'], 12)
        self.assertEqual(DEFAULT_CONFIG['num_traversals'] * 12, 49_992)
        self.assertEqual(DEFAULT_CONFIG['batch_size'] * 12, 9_996)
        self.assertEqual(DEFAULT_CONFIG['memory_capacity'] * 12, 39_999_996)
        self.assertEqual(DEFAULT_CONFIG['baseline_batch_size'] * 12, 2040)
        self.assertEqual(DEFAULT_CONFIG['baseline_memory_capacity'] * 12, 2_400_000)
        solver = self.solver()
        for actor in range(12):
            self.assertIs(solver.advantage_buffers[0][actor].rng, solver.actor_numpy_rngs[actor])
            self.assertIs(solver.advantage_buffers[1][actor].rng, solver.actor_numpy_rngs[actor])
        self.assertEqual(len({id(rng) for rng in solver.actor_numpy_rngs}), 12)
        self.assertEqual(solver.fidelity_metadata()['network_parameters'], 112836)
        self.assertEqual(solver.fidelity_metadata()['baseline_parameters'], 137412)
        self.assertEqual(solver.fidelity_metadata()['reward_scale'], 400.)

    def test_initial_sampling_critics_are_distinct_and_first_outer_policies_uniform(self):
        solver = self.solver()
        weights = [next(network.parameters()).detach() for network in
                   [solver.baseline_network, *solver.sampling_baselines]]
        self.assertTrue(all(not torch.equal(a, b) for i, a in enumerate(weights) for b in weights[i + 1:]))
        calls = []
        strategy = solver._strategy
        def observe(record, player):
            result = strategy(record, player)
            _, mask = solver.encoder.encode_batch(np.asarray([record], np.uint64))
            np.testing.assert_allclose(result, (mask / mask.sum(-1, keepdim=True))[0].numpy())
            calls.append((player, len(solver.archive.partial)))
            return result
        with patch.object(solver, '_strategy', side_effect=observe):
            row = solver.train_iteration()
        self.assertTrue(any(player == 0 and partial == 1 for player, partial in calls))
        self.assertEqual(row['traversals_completed'], 24)
        self.assertEqual(row['archive_sizes'], [1, 1])
        self.assertTrue(all(fit['reinitialized'] for fit in row['advantage_fits']))
        self.assertFalse(row['baseline_fit']['reinitialized'])

    def test_outcome_correction_importance_label_and_terminal_p0_reward(self):
        solver = self.solver()
        record = solver.encoder.encode(first_decision())
        critic_record = solver.encoder.encode_baseline(first_decision())
        class Terminal:
            def is_terminal(self): return True
            def is_chance_node(self): return False
            def returns(self): return [400., -400.]
        class Decision:
            def is_terminal(self): return False
            def is_chance_node(self): return False
            def current_player(self): return 1
            def legal_actions(self): return [1, 2]
            def legal_actions_mask(self): return [0, 1, 1]
            def child(self, action): return Terminal()
        # For traverser1: b=[0,-.2,-.4], q=[0,.375,.625], selected a1,
        # corrected u1=-.2+(-1+.2)/.375; u2=-.4. w=t/sample_reach=3.5.
        strategy = np.asarray([0., .25, .75], np.float32)
        with patch.object(solver.encoder, 'encode', return_value=record), \
             patch.object(solver.encoder, 'encode_baseline', return_value=critic_record), \
             patch.object(solver, '_strategy', return_value=strategy), \
             patch.object(solver, '_baseline_values', return_value=np.asarray([0., .2, .4], np.float32)), \
             patch.object(solver, '_sample_action', return_value=1):
            value, returned = solver._traverse(Decision(), 1, 7, 0, sample_reach=2.)
        utility = np.asarray([0., -.2 + (-1 + .2) / .375, -.4], np.float32)
        expected = np.sum(utility * strategy, dtype=np.float32)
        self.assertAlmostEqual(float(value), float(expected), places=6)
        np.testing.assert_array_equal(returned, strategy)
        np.testing.assert_allclose(solver.advantage_buffers[1][0].targets[0], (utility - expected) * [0, 1, 1], atol=1e-6)
        self.assertEqual(solver.advantage_buffers[1][0].last_accepted_weight, 3.5)
        self.assertEqual(solver.baseline_buffers[0].rewards[0], 1.)
        self.assertEqual(solver.baseline_buffers[0].next_records[0], 0)
        self.assertTrue(solver.baseline_buffers[0].done[0])
        np.testing.assert_array_equal(solver.baseline_buffers[0].next_policies[0], [0, 0, 0])

    def test_baseline_targets_use_collected_next_strategy_and_skip_terminal_decode(self):
        solver = self.solver()
        record = solver.encoder.encode_baseline(first_decision())
        batch = BaselineBatch(np.asarray([record, record], np.uint64), torch.tensor([1, 2]),
            torch.tensor([.5, -2.]), np.asarray([record, 0], np.uint64),
            torch.tensor([[.1, .7, .2], [0., 0., 0.]]), torch.tensor([False, True]))
        with patch.object(solver.baseline_network, 'forward', return_value=torch.tensor([[2., 3., 5.]])), \
             patch.object(solver.encoder, 'encode_baseline_batch', wraps=solver.encoder.encode_baseline_batch) as decoder:
            target = solver._baseline_targets(batch)
        np.testing.assert_allclose(target.numpy(), [3.8, -2.], atol=1e-6)
        np.testing.assert_array_equal(decoder.call_args.args[0], [record])
        self.assertFalse(target.requires_grad)

    def test_critic_gradients_average_eligible_shards_before_global_clipping(self):
        solver = self.solver()
        class Net(torch.nn.Linear):
            def forward(self, x, masks): return super().forward(x) * masks
        def encode(records, device='cpu'):
            return torch.as_tensor(records.astype(np.float32)[:, None]), torch.ones((len(records), 3))
        solver.baseline_network = Net(1, 3, bias=False)
        with torch.no_grad():
            solver.baseline_network.weight.copy_(torch.tensor([[.2], [.5], [-.1]]))
        solver.baseline_buffers = []
        for actor in range(12):
            replay = CompactBaselineReplay(5)
            for item in range(1 if actor == 11 else 4):
                terminal = item % 2 == 0
                replay.add(item + 1, item % 3, actor * 5., 0 if terminal else item + 2,
                           [0, 0, 0] if terminal else [.1, .2, .7], terminal)
            solver.baseline_buffers.append(replay)
        states = [generator.get_state() for generator in solver.actor_torch_rngs]
        with patch.object(solver.encoder, 'encode_baseline_batch', side_effect=encode):
            actual, loss, count = solver._baseline_gradients()
        gradients, losses = [], []
        for actor in range(11):
            batch = solver.baseline_buffers[actor].sample(2, torch.Generator().set_state(states[actor]))
            x, masks = encode(batch.records)
            prediction = solver.baseline_network(x, masks).gather(1, batch.actions[:, None]).squeeze(1)
            with torch.no_grad():
                expected_target = batch.rewards.clone()
                alive = ~batch.done
                next_x, next_masks = encode(batch.next_records[alive.numpy()])
                expected_target[alive] += (solver.baseline_network(next_x, next_masks) * batch.next_policies[alive]).sum(-1)
            local_loss = (prediction - expected_target).square().mean()
            solver.baseline_network.zero_grad(set_to_none=True)
            local_loss.backward()
            gradients.append(solver.baseline_network.weight.grad.clone())
            losses.append(float(local_loss.detach()))
        self.assertEqual(count, 11)
        self.assertTrue(torch.equal(actual['weight'], torch.stack(gradients).mean(0)))
        self.assertEqual(loss, float(np.mean(losses)))
        self.assertGreater(actual['weight'].norm().item(), solver.config['grad_clip_norm'])
        self.assertTrue(torch.equal(solver.actor_torch_rngs[11].get_state(), states[11]))

    def test_critic_optimizer_persists_while_advantage_parameters_restart(self):
        solver = self.solver()
        baseline = solver.baseline_network
        optimizer = solver.baseline_optimizer
        solver.train_iteration()
        self.assertTrue(all(float(state['step']) == 1 for state in optimizer.state.values()))
        old_advantage = solver.networks[0]
        solver.train_iteration()
        self.assertIs(solver.baseline_network, baseline)
        self.assertIs(solver.baseline_optimizer, optimizer)
        self.assertIsNot(solver.networks[0], old_advantage)
        self.assertTrue(all(float(state['step']) == 2 for state in optimizer.state.values()))

    def test_restart_and_global_rng_noise_preserve_exact_trajectory(self):
        solver = self.solver()
        solver.train_iteration()
        path = self.root / 'full.pt'
        solver.save_checkpoint(path)
        solver.train_iteration()
        solver.train_iteration()
        expected = copy.deepcopy(solver.state_dict())
        restored = self.solver()
        restored.load_checkpoint(path)
        self.assertEqual(restored.archive.count, 1)
        np.random.seed(987)
        np.random.random(101)
        torch.manual_seed(456)
        torch.rand(97)
        policy = restored.policy()
        policy.begin_episode(seed=55)
        policy.action_probabilities(first_decision())
        restored.train_iteration()
        restored.train_iteration()
        assert_equal(self, expected, restored.state_dict())

    def test_iteration_zero_restart_preserves_independent_sampling_critics(self):
        solver = self.solver()
        saved = copy.deepcopy(solver.state_dict())
        solver.train_iteration()
        expected = copy.deepcopy(solver.state_dict())
        restored = self.solver()
        restored.load_state_dict(saved)
        restored.train_iteration()
        assert_equal(self, expected, restored.state_dict())

    def test_fresh_advantage_even_when_underfilled_but_critic_unchanged(self):
        solver = self.solver()
        before = {key: value.clone() for key, value in solver.networks[0].state_dict().items()}
        baseline = {key: value.clone() for key, value in solver.baseline_network.state_dict().items()}
        self.assertEqual(solver._fit_player(0)['steps'], 0)
        self.assertEqual(solver._fit_baseline()['steps'], 0)
        self.assertTrue(any(not torch.equal(value, solver.networks[0].state_dict()[key]) for key, value in before.items()))
        assert_equal(self, baseline, solver.baseline_network.state_dict())

    def test_partial_iteration_cannot_be_saved_or_exported(self):
        solver = self.solver()
        with patch.object(solver, '_fit_baseline', side_effect=RuntimeError('injected interruption')):
            with self.assertRaisesRegex(RuntimeError, 'injected'):
                solver.train_iteration()
        for operation in (solver.state_dict, solver.policy):
            with self.assertRaisesRegex(RuntimeError, 'complete two-player'):
                operation()
        with self.assertRaisesRegex(RuntimeError, 'incomplete outer'):
            solver.train_iteration()

    def test_first_archived_member_uniform_even_though_postfit_weights_are_retained(self):
        solver = self.solver()
        solver.train_iteration()
        policy = solver.policy()
        state = first_decision()
        with self.assertRaisesRegex(RuntimeError, 'begin_episode'):
            policy.action_probabilities(state)
        policy.begin_episode(seed=123)
        self.assertEqual(policy.selected_iterations, {0: 1, 1: 1})
        with patch.object(policy.reader, 'weights', side_effect=AssertionError('uniform member must not load weights')):
            self.assertEqual(policy.action_probabilities(state), {action: 1. / len(state.legal_actions()) for action in state.legal_actions()})
        weights = policy.reader.weights(0, 1)
        assert_equal(self, weights, solver.networks[0].state_dict())

    def test_historical_selection_stays_fixed_and_lazily_loads_acting_seat(self):
        solver = self.solver()
        solver.train_iteration()
        solver.train_iteration()
        policy = solver.policy()
        state = first_decision()
        before = torch.get_rng_state().clone()
        with patch('dream_poker.steinberger_dream_fhp_storage.sample_linear_iteration', return_value=2), \
             patch.object(policy.reader, 'weights', wraps=policy.reader.weights) as loads:
            policy.begin_episode(seed=234)
            self.assertEqual(loads.call_count, 0)
            probabilities = policy.action_probabilities(state)
            self.assertEqual(probabilities, policy.action_probabilities(state))
            loads.assert_called_once_with(state.current_player(), 2)
        self.assertEqual(policy.selected_iterations, {0: 2, 1: 2})
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertAlmostEqual(sum(probabilities.values()), 1., places=6)

    def test_checkpoint_rejects_game_record_and_counter_corruption(self):
        solver = self.solver()
        solver.train_iteration()
        saved = copy.deepcopy(solver.state_dict())
        saved['game']['parameters']['numBoardCards'] = '0 5'
        with self.assertRaisesRegex(ValueError, 'configuration, game'):
            self.solver().load_state_dict(saved)
        saved = copy.deepcopy(solver.state_dict())
        saved['buffers'][0][0]['records'][0] = np.uint64(2**64 - 1)
        with self.assertRaises(ValueError):
            self.solver().load_state_dict(saved)
        saved = copy.deepcopy(solver.state_dict())
        saved['traversals_completed'] += 1
        with self.assertRaisesRegex(ValueError, 'traversal count'):
            self.solver().load_state_dict(saved)
        saved = copy.deepcopy(solver.state_dict())
        saved['baseline_gradient_steps'] = 2
        with self.assertRaisesRegex(ValueError, 'gradient count'):
            self.solver().load_state_dict(saved)


if __name__ == '__main__':
    unittest.main()
