"""Author DREAM Leduc recipe and explicit local study duration (Experiment 47)."""
from copy import deepcopy

EXPERIMENT_ID = 47
EXPERIMENT_NAME = "dream_steinberger_reference"
DEFAULT_SEED = 1234
DEFAULT_SEEDS = (1234, 2025, 31415, 27182, 16180)
DEFAULT_TRAINING_HOURS = 36.0
PAPER_URL = "https://arxiv.org/abs/2006.10410"
AUTHOR_COMMIT = "d2c5e31da09b26103051c58f5040399987668bbd"
AUTHOR_URL = f"https://github.com/EricSteinberger/DREAM/tree/{AUTHOR_COMMIT}"
# DREAM bundles its own PokerRL fork; the older SD-CFR dependency is not used.
POKERRL_URL = f"{AUTHOR_URL}/PokerRL"
TRAINING_CONFIG = {
    "network_width": 64, "num_traversals": 900, "advantage_train_steps": 3000,
    "batch_size": 2048, "memory_capacity": 2_000_000, "learning_rate": 0.001,
    "grad_clip_norm": 1.0, "torch_num_threads": 1, "epsilon": 0.5,
    "baseline_train_steps": 1000, "baseline_batch_size": 512,
    "baseline_memory_capacity": 200_000,
    "average_train_steps": 4000, "average_batch_size": 2048,
    "average_memory_capacity": 2_000_000,
}
RECORDING_CONFIG = {
    "evaluation_interval_iterations": None,
    "checkpoint_interval_seconds": 30 * 60,
    "node_checkpoints": [100_000, 250_000, 500_000, 1_000_000, 2_000_000,
                         5_000_000, 10_000_000, 15_000_000],
    "full_checkpoint_interval_seconds": 2 * 60 * 60,
}


def build_config(*, smoke=False, torch_num_threads=None):
    config = deepcopy(TRAINING_CONFIG)
    if smoke:
        # Preserve the author topology; reduce only collection/fitting/storage.
        config.update(num_traversals=4, advantage_train_steps=2, batch_size=8,
                      memory_capacity=64, baseline_train_steps=2,
                      baseline_batch_size=8, baseline_memory_capacity=64,
                      average_train_steps=2, average_batch_size=8,
                      average_memory_capacity=64)
    if torch_num_threads is not None:
        if int(torch_num_threads) != torch_num_threads or torch_num_threads < 1:
            raise ValueError("torch_num_threads must be a positive integer")
        config["torch_num_threads"] = int(torch_num_threads)
    return config
