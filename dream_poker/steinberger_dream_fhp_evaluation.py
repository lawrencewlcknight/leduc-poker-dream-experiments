"""Duplicate-deal evaluation for the author-configured FHP DREAM archive.

The target samples one historical network per player per hand. The shared
evaluator supplies independent mixture RNG streams through ``begin_episode``;
it never averages logits or resamples the historical network at each decision.
Winnings measure opponent-specific strength, not whole-game exploitability.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import hashlib
from open_spiel.python import policy as osp_policy

from .steinberger_dream_fhp_game import FHP_GAME_PARAMETERS, load_fhp_game, serialisable_game_definition
from .fhp_evaluation.duplicate import evaluate_duplicate_match
from .fhp_evaluation.game import BIG_BLIND_CHIPS, MILLI_BIG_BLINDS_PER_CHIP

PROTOCOL = "steinberger_dream_fhp_duplicate_monitor_v1"



class UniformLegalPolicy(osp_policy.Policy):
    """A fixed, explicitly weak diagnostic opponent; not a learned baseline."""

    def __init__(self, game):
        super().__init__(game, list(range(game.num_players())))

    def action_probabilities(self, state, player_id=None):
        player = state.current_player() if player_id is None else int(player_id)
        legal = state.legal_actions(player)
        return {int(action): 1.0 / len(legal) for action in legal} if legal else {}


class AlwaysCallPolicy(osp_policy.Policy):
    """Check or call every decision; all legal FHP decisions allow action 1."""

    def __init__(self, game):
        super().__init__(game, list(range(game.num_players())))

    def action_probabilities(self, state, player_id=None):
        player = state.current_player() if player_id is None else int(player_id)
        legal = state.legal_actions(player)
        if not legal:
            return {}
        if 1 not in legal:
            raise ValueError("FHP check/call action is not legal")
        return {1: 1.0}


def _validate_game(game):
    actual = game.get_parameters()
    if any(str(actual.get(key)) != str(value) for key, value in FHP_GAME_PARAMETERS.items()):
        raise ValueError("Evaluation requires the canonical thesis FHP game")


def evaluation_protocol(*, num_deals: int, seed: int, include_published_agents=False):
    if isinstance(num_deals, bool) or int(num_deals) != num_deals or num_deals < 2:
        raise ValueError("At least two integer duplicate-deal pairs are required")
    return {
        "schema_version": 1,
        "protocol": PROTOCOL,
        "num_deal_pairs_per_opponent": int(num_deals),
        "num_hands_per_opponent": 2 * int(num_deals),
        "base_seed": int(seed),
        "opponent_seed_stride": 1_000_003,
        "include_published_agents": bool(include_published_agents),
        "big_blind_chips": BIG_BLIND_CHIPS,
        "uncertainty_unit": "independent duplicate-deal pair",
        "confidence_interval": "two-sided Student-t 95%; Monte Carlo uncertainty only",
        "metric": "opponent-specific seat-averaged winnings; not exploitability",
        "checkpoint_comparison": "same fixed seeds at every checkpoint; correlated estimates",
    }


def _metric_units(result):
    row = result.to_dict()
    row.update(
        mean_bb_per_hand=row["mean_chips_per_hand"] / BIG_BLIND_CHIPS,
        ci95_low_mbb_per_hand=row["ci95_low_chips_per_hand"] * MILLI_BIG_BLINDS_PER_CHIP,
        ci95_high_mbb_per_hand=row["ci95_high_chips_per_hand"] * MILLI_BIG_BLINDS_PER_CHIP,
    )
    return row



def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()



def evaluate_checkpoint_policy(game, target_policy, *, num_deals: int, seed: int,
                               include_published_agents: bool = True,
                               include_diagnostic_agents: bool = True):
    """Use the same deals, opponents, units and intervals as the Deep CFR monitor."""
    _validate_game(game)
    protocol = evaluation_protocol(num_deals=num_deals, seed=seed,
                                   include_published_agents=include_published_agents)
    opponents = {"uniform_legal": UniformLegalPolicy(game),
                 "always_call": AlwaysCallPolicy(game)}
    if include_published_agents:
        from .fhp_evaluation.rule_agents import published_rule_agents
        opponents.update(published_rule_agents(game))
    results = []
    for index, (name, opponent) in enumerate(opponents.items()):
        if index < 2 and not include_diagnostic_agents:
            continue
        result = evaluate_duplicate_match(
            game, target_policy, opponent, num_deals=int(num_deals),
            seed=int(seed) + 1_000_003 * index,
            policy_a_name="steinberger_dream", policy_b_name=name,
        )
        results.append(_metric_units(result))
    return {**protocol, "protocol": PROTOCOL,
            "include_diagnostic_agents": include_diagnostic_agents,
            "policy_representation": "linear historical-policy trajectory sampling",
            "game": serialisable_game_definition(), "results": results}


def load_evaluation_policy(path, game=None):
    """Load a checksummed DREAM historical-policy prefix on the thesis game.

    The public duplicate evaluator also accepts policy objects from other
    algorithms, avoiding implicit substitutions between artifact formats.
    """
    game = game or load_fhp_game()
    _validate_game(game)
    from .steinberger_dream_fhp_storage import load_archive_policy
    return load_archive_policy(Path(path), game=game)


def evaluate_snapshot_pair(target_path, opponent_path, *, num_deals=50_000, seed=928_371):
    """Both-seat play between fixed saved policies, including different DREAM archives."""
    protocol = evaluation_protocol(num_deals=num_deals, seed=seed)
    game = load_fhp_game()
    target = load_evaluation_policy(target_path, game)
    opponent = load_evaluation_policy(opponent_path, game)
    match = evaluate_duplicate_match(
        game, target, opponent, num_deals=num_deals, seed=seed,
        policy_a_name=Path(target_path).name, policy_b_name=Path(opponent_path).name,
    )
    return {**protocol, "protocol": PROTOCOL, "game": serialisable_game_definition(),
            "target": {"path": str(target_path), "sha256": file_sha256(target_path)},
            "opponent": {"path": str(opponent_path), "sha256": file_sha256(opponent_path)},
            "results": [_metric_units(match)]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--opponent", type=Path)
    parser.add_argument("--num-deals", type=int)
    parser.add_argument("--seed", type=int, default=928_371)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(f"Refusing to replace evaluation result: {args.output}")
    if args.opponent:
        result = evaluate_snapshot_pair(args.target, args.opponent,
                                        num_deals=50_000 if args.num_deals is None else args.num_deals,
                                        seed=args.seed)
    else:
        game = load_fhp_game()
        result = evaluate_checkpoint_policy(game, load_evaluation_policy(args.target, game),
                                            num_deals=10_000 if args.num_deals is None else args.num_deals,
                                            seed=args.seed, include_diagnostic_agents=False)
        result["target"] = {"path": str(args.target), "sha256": file_sha256(args.target)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(args.output)
    return result


if __name__ == "__main__":
    main()
