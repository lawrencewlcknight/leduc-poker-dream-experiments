"""Frozen scientific and recording contract for Experiment 48."""
from copy import deepcopy

EXPERIMENT_ID = 48
EXPERIMENT_NAME = "dream_steinberger_reference_72h"
DEFAULT_SEED = 1234
COMPARISON_SEEDS = (1234, 2025, 31415, 27182, 16180)
DEFAULT_TRAINING_HOURS = 72.0
AUTHOR_DREAM_COMMIT = "d2c5e31da09b26103051c58f5040399987668bbd"
AUTHOR_DREAM_URL = "https://github.com/EricSteinberger/DREAM"
# PokerRL is bundled in this pinned DREAM release, not a separate dependency.
AUTHOR_POKERRL_COMMIT = AUTHOR_DREAM_COMMIT
AUTHOR_POKERRL_URL = AUTHOR_DREAM_URL + "/tree/" + AUTHOR_DREAM_COMMIT + "/PokerRL"

TRAINING_CONFIG = {
    "network_width": 64,
    "logical_shards": 12,
    # Traversal, minibatch and replay budgets are per logical shard.
    # Replay capacity is additionally per player: 12 x 3,333,333 = 39,999,996/player.
    "num_traversals": 4_166,
    "advantage_train_steps": 4_000,
    "batch_size": 833,
    "memory_capacity": 3_333_333,
    "baseline_train_steps": 2_000,
    "baseline_batch_size": 170,
    "baseline_memory_capacity": 200_000,
    "epsilon": 0.5,
    "learning_rate": 0.001,
    "grad_clip_norm": 1.0,
    "torch_num_threads": 8,
    "archive_chunk_iterations": 128,
    "inference_cache_size": 20_000,
}

RECORDING_CONFIG = {
    "checkpoint_interval_seconds": 30 * 60,
    "node_checkpoints": [100_000, 250_000, 500_000, 1_000_000, 2_000_000,
                         5_000_000, 10_000_000, 15_000_000],
    "evaluation_pairs_per_opponent": 1_000,
    "endpoint_rule_pairs": 10_000,
    "endpoint_hours": [24, 48, 72],
    "evaluation_seed": 928371,
    "include_published_agents": True,
    "full_checkpoint_interval_seconds": 2 * 60 * 60,
}


def build_config(*, smoke=False, torch_num_threads=None):
    config = deepcopy(TRAINING_CONFIG)
    if smoke:
        # Exercise every logical shard and the production network topology.
        config.update(num_traversals=1, advantage_train_steps=1, batch_size=2,
                      memory_capacity=32, baseline_train_steps=1, baseline_batch_size=2,
                      baseline_memory_capacity=32, inference_cache_size=128,
                      torch_num_threads=1)
    if torch_num_threads is not None:
        if isinstance(torch_num_threads, bool) or int(torch_num_threads) != torch_num_threads or torch_num_threads < 1:
            raise ValueError("torch_num_threads must be a positive integer")
        config["torch_num_threads"] = int(torch_num_threads)
    return config
