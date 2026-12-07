"""Atomic artifacts and exact OpenSpiel policy evaluation for Experiment 47.

The JSON policy-table contract also accepts the SD-CFR reference exports.
"""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
from pathlib import Path
import subprocess

import numpy as np
import pyspiel
import torch
from open_spiel.python import policy as osp_policy
from open_spiel.python.algorithms import expected_game_score, exploitability

TABLE_TYPE = "leduc_information_state_policy_table"
TABLE_VERSION = 1


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value) if isinstance(value, (dict, list))
                             else value for key, value in row.items()})
    temporary.replace(path)


def atomic_torch_save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        torch.save(value, handle)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_policy_table(game, candidate, path, metadata):
    tabular = osp_policy.tabular_policy_from_callable(game, candidate.action_probabilities)
    rows = {key: tabular.action_probability_array[index].tolist()
            for key, index in tabular.state_lookup.items()}
    write_json(path, {"type": TABLE_TYPE, "version": TABLE_VERSION,
                      "game": str(game), "metadata": metadata, "policy": rows})
    return tabular


def load_policy_table(path, game=None):
    game = game or pyspiel.load_game("leduc_poker")
    payload = read_json(path)
    if payload.get("type") != TABLE_TYPE or payload.get("version") != TABLE_VERSION:
        raise ValueError("Not a supported Leduc policy table")
    if payload.get("game") != str(game):
        raise ValueError("Policy table game does not match the evaluation game")
    tabular = osp_policy.TabularPolicy(game)
    rows = payload["policy"]
    if set(rows) != set(tabular.state_lookup):
        raise ValueError("Policy table must contain exactly the game's information states")
    for key, index in tabular.state_lookup.items():
        probabilities = np.asarray(rows[key], dtype=np.float64)
        legal = np.asarray(tabular.legal_actions_mask[index], dtype=bool)
        if (probabilities.shape != legal.shape or not np.all(np.isfinite(probabilities))
                or np.any(probabilities < 0) or not np.isclose(probabilities.sum(), 1)
                or np.any(probabilities[~legal] != 0)):
            raise ValueError(f"Invalid action probabilities for information state {key}")
        tabular.action_probability_array[index] = probabilities
    return tabular


def _exact_metrics(game, tabular):
    nash_conv = float(exploitability.nash_conv(game, tabular))
    value = float(expected_game_score.policy_value(game.new_initial_state(), [tabular] * 2)[0])
    return {"nash_conv": nash_conv, "exploitability": nash_conv / 2,
            "average_policy_value": value}


def compare_policies(*, candidate, opponents, output):
    """Exact seat-balanced comparison of DREAM/SD-CFR compatible policy tables."""
    game = pyspiel.load_game("leduc_poker")
    candidate_policy = load_policy_table(candidate, game)
    results = []
    for opponent in opponents:
        opponent_policy = load_policy_table(opponent, game)
        a0 = expected_game_score.policy_value(game.new_initial_state(), [candidate_policy, opponent_policy])[0]
        a1 = expected_game_score.policy_value(game.new_initial_state(), [opponent_policy, candidate_policy])[1]
        results.append({"candidate": str(Path(candidate).resolve()),
                        "opponent": str(Path(opponent).resolve()),
                        "candidate_sha256": sha256(candidate), "opponent_sha256": sha256(opponent),
                        "A_EV_as_player_0": float(a0), "A_EV_as_player_1": float(a1),
                        "A_EV_seat_averaged": float((a0 + a1) / 2)})
    payload = {"game": str(game), "method": "exact expected value averaged over both seats",
               "units": "native Leduc payoff units per hand", "comparisons": results}
    write_json(output, payload)
    return payload


def _sync(output_dir, uri):
    if uri is None:
        return
    if not uri.startswith("gs://") or len(uri.removeprefix("gs://").split("/")) < 2:
        raise ValueError("--sync-uri must be a gs://bucket/run-prefix URI")
    output_dir = Path(output_dir)
    uri = uri.rstrip("/")
    # rsync is not a transaction. Commit the resumable learner only after all
    # artifacts referenced by that learner's run state are remotely available.
    # Interrupted preliminary uploads may leave orphan artifacts; the previous
    # complete latest.pt remains the authoritative recovery boundary.
    excluded = r"(^|/).*\.(tmp|partial)(\.[^/]*)?$|^checkpoints/latest\.(pt|json)$"
    subprocess.run(["gcloud", "storage", "rsync", "--recursive",
                    "--exclude", excluded, str(output_dir), uri], check=True)
    for name in ("latest.pt", "latest.json"):
        path = output_dir / "checkpoints" / name
        if path.is_file():
            subprocess.run(["gcloud", "storage", "cp", str(path),
                            f"{uri}/checkpoints/{name}"], check=True)


def configure_run_logging(run_dir, *, verbose=False):
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(run_dir / "run.log")])
