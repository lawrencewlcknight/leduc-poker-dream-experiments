"""Compatibility and independent policy-mixture randomness in FHP evaluation."""
import json
import random

import numpy as np
import pytest
import torch

from dream_poker import steinberger_dream_fhp_evaluation as evaluation
from dream_poker.steinberger_dream_fhp_game import load_fhp_game


class EpisodePolicy:
    """Choose one deterministic legal strategy for each complete hand."""
    def __init__(self):
        self.beginnings = 0

    def begin_episode(self, *, seed):
        self.beginnings += 1
        self.action = int(np.random.default_rng(seed).choice([0, 1, 2]))

    def action_probabilities(self, state, player_id=None):
        legal = state.legal_actions(state.current_player() if player_id is None else player_id)
        return {self.action if self.action in legal else 1: 1.0}


def test_monitor_starts_one_trajectory_per_hand_and_preserves_training_rng():
    game, target = load_fhp_game(), EpisodePolicy()
    random.seed(31)
    np.random.seed(32)
    torch.manual_seed(33)
    before = random.getstate(), np.random.get_state(), torch.get_rng_state().clone()
    first = evaluation.evaluate_checkpoint_policy(game, target, num_deals=6, seed=45,
                                                  include_published_agents=False)
    assert target.beginnings == 6 * 2 * 2  # pairs, seats, opponents
    second = evaluation.evaluate_checkpoint_policy(game, target, num_deals=6, seed=45,
                                                   include_published_agents=False)
    assert first == second
    assert random.getstate() == before[0]
    np.testing.assert_equal(np.random.get_state(), before[1])
    assert torch.equal(torch.get_rng_state(), before[2])
    assert all(row['policy_a'] == 'steinberger_dream' for row in first['results'])
    assert 'not exploitability' in first['metric']
    assert 'Monte Carlo' in first['confidence_interval']


def test_endpoint_rules_keep_monitor_deal_streams(monkeypatch):
    from dream_poker.fhp_evaluation import rule_agents
    game = load_fhp_game()
    monkeypatch.setattr(rule_agents, 'published_rule_agents', lambda g: {
        'rule_a': evaluation.AlwaysCallPolicy(g),
        'rule_b': evaluation.UniformLegalPolicy(g),
    })
    full = evaluation.evaluate_checkpoint_policy(game, EpisodePolicy(), num_deals=5, seed=17)
    rules = evaluation.evaluate_checkpoint_policy(game, EpisodePolicy(), num_deals=5, seed=17,
                                                  include_diagnostic_agents=False)
    assert rules['results'] == full['results'][2:]
    assert [row['seed'] for row in rules['results']] == [17 + 2 * 1_000_003, 17 + 3 * 1_000_003]
    json.dumps(rules, allow_nan=False)


@pytest.mark.parametrize('count', [0, 1, -2, True, 2.5])
def test_invalid_evaluation_budget_rejected(count):
    with pytest.raises(ValueError):
        evaluation.evaluate_checkpoint_policy(load_fhp_game(), EpisodePolicy(),
                                               num_deals=count, seed=1)


def test_dream_archive_loader_and_cli(tmp_path):
    from dream_poker.steinberger_dream_fhp import DreamFHPSolver
    from experiments.fhp.dream_steinberger_reference_72h.config import build_config
    solver = DreamFHPSolver(build_config(smoke=True), seed=1234,
                           archive_dir=tmp_path / "archive")
    solver.train_iteration()
    snapshot = solver.export_policy(tmp_path / "policy.json")
    result = evaluation.evaluate_snapshot_pair(snapshot, snapshot, num_deals=3, seed=71)
    assert result["target"]["sha256"] == evaluation.file_sha256(snapshot)
    output = tmp_path / "match.json"
    args = ["--target", str(snapshot), "--opponent", str(snapshot), "--num-deals", "3",
            "--seed", "71", "--output", str(output)]
    evaluation.main(args)
    assert json.loads(output.read_text()) == result
    with pytest.raises(FileExistsError):
        evaluation.main(args)


def test_rule_agent_snapshot_and_units_are_shared():
    from dream_poker.fhp_evaluation.rule_agents import published_rule_agents, PUBLISHED_AGENT_NAMES
    game = load_fhp_game()
    agents = published_rule_agents(game)
    assert tuple(agents) == PUBLISHED_AGENT_NAMES
    assert agents["loose_aggressive"].bands.low == -300
    assert agents["loose_aggressive"].bands.high == -100
    protocol = evaluation.evaluation_protocol(num_deals=1000, seed=928371)
    assert protocol["big_blind_chips"] == 100
    assert protocol["num_hands_per_opponent"] == 2000
