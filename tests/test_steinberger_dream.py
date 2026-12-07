"""Continuation, reach weights, critic targets and RNG isolation for DREAM."""
import copy

import numpy as np
import pytest
import torch

from dream_poker.steinberger_dream import SteinbergerDREAMSolver, capture_rng
from dream_poker.steinberger_dream_replay import DreamReservoir, DreamBaselineReplay


SMALL = dict(num_traversals=6, advantage_train_steps=2, baseline_train_steps=2,
             average_train_steps=2, batch_size=8, baseline_batch_size=8,
             average_batch_size=8, memory_capacity=64, baseline_memory_capacity=64,
             average_memory_capacity=64)


def assert_nested_equal(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_nested_equal(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for left, right in zip(a, b):
            assert_nested_equal(left, right)
    else:
        assert a == b


def test_floating_nonmonotonic_replay_labels_and_source_normalizer():
    replay = DreamReservoir(8)
    for label in (2.5, 0.25, 7.0, 0.5):
        replay.add(2, [1, -1, 0], label)
    restored = DreamReservoir(8)
    restored.load_state_dict(replay.state_dict())
    assert restored.last_accepted_weight == 0.5
    torch.manual_seed(7)
    first = replay.sample(12)
    torch.manual_seed(7)
    second = restored.sample(12)
    assert_nested_equal(first, second)
    assert set(first[2].tolist()) <= {5.0, 0.5, 14.0, 1.0}


def test_circular_replay_continues_at_saved_write_position():
    replay = DreamBaselineReplay(3)
    for i in range(5):
        replay.add(i, 1, i / 10, -1, [0, 0, 0], True)
    restored = DreamBaselineReplay(3)
    restored.load_state_dict(replay.state_dict())
    for target in (replay, restored):
        target.add(9, 2, 3.0, 4, [0, 0.25, 0.75], False)
    assert_nested_equal(replay.state_dict(), restored.state_dict())
    assert restored.top == 0


def test_circular_replay_rejects_negative_nonterminal_next_ids():
    replay = DreamBaselineReplay(3)
    with pytest.raises(ValueError):
        replay.add(0, 1, 0.0, -2, [0, 1, 0], False)
    replay.add(0, 1, 0.0, 2, [0, 1, 0], False)
    payload = replay.state_dict()
    payload['next_ids'][0] = -2
    with pytest.raises(ValueError):
        DreamBaselineReplay(3).load_state_dict(payload)


def test_initial_uniform_and_separate_critic_initializations():
    solver = SteinbergerDREAMSolver(SMALL, seed=1234)
    for i, mask in enumerate(solver.table.legal_masks):
        np.testing.assert_array_equal(solver._strategy(i, solver._keys[i][0]), mask / mask.sum())
    assert any(not torch.equal(a, b) for a, b in zip(
        solver.baseline_network.parameters(), solver.sampling_baseline.parameters()))


def test_resume_and_both_evaluations_preserve_training_trajectory():
    solver = SteinbergerDREAMSolver(SMALL, seed=2025)
    solver.train_iteration()
    assert solver.baseline_gradient_steps == 2
    saved = copy.deepcopy(solver.state_dict())
    before = capture_rng()
    archive_policy = solver.exact_average_policy()
    average_policy = solver.fitted_average_policy()
    assert_nested_equal(before, capture_rng())
    for policy in (archive_policy, average_policy):
        for key, row in policy.rows.items():
            mask = solver.table.legal_masks[solver.table.key_to_index[key]]
            assert np.isclose(sum(row), 1)
            assert np.all(row[mask == 0] == 0)
    solver.train_iteration()
    uninterrupted = copy.deepcopy(solver.state_dict())
    restored = SteinbergerDREAMSolver(SMALL, seed=2025)
    restored.load_state_dict(saved)
    restored.train_iteration()
    assert_nested_equal(uninterrupted, restored.state_dict())


def test_critic_targets_use_collected_next_policy_and_terminal_reward():
    solver = SteinbergerDREAMSolver(SMALL)
    class FixedQ(torch.nn.Module):
        def forward(self, features, masks):
            return torch.tensor([2.0, 3.0, 7.0]).expand(len(features), -1) * masks
    solver.baseline_network = FixedQ()
    index = int(np.flatnonzero(solver.table.baseline_legal_masks[:, 2] == 1)[0])
    batch = (torch.tensor([0, 0]), torch.tensor([1, 1]), torch.tensor([0.0, -5.0]),
             torch.tensor([index, -1]), torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]),
             torch.tensor([False, True]))
    torch.testing.assert_close(solver._baseline_targets(batch), torch.tensor([7.0, -5.0]))


def test_replay_underfilled_skips_fitting_and_partial_boundary_rejected():
    solver = SteinbergerDREAMSolver(SMALL)
    replay = solver.advantage_buffers[0]
    replay.add(0, [0, 1, -1], 0.5)
    stats = solver._fit_reservoir(solver.networks[0], replay, 5, 8)
    assert stats['steps'] == 0
    solver._inside_iteration = True
    for method in (solver.state_dict, solver.exact_average_policy, solver.fitted_average_policy):
        with pytest.raises(RuntimeError):
            method()


def test_reject_incompatible_checkpoint():
    solver = SteinbergerDREAMSolver(SMALL)
    state = solver.state_dict()
    state['table_fingerprint'] = 'different mapping'
    with pytest.raises(ValueError, match='table_fingerprint'):
        solver.load_state_dict(state)
