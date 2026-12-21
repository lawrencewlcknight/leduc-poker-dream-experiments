"""Experiment 47 continuation, comparison exports, and cloud contracts."""
import copy
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pyspiel
import pytest
import torch
from open_spiel.python.algorithms import exploitability

from experiments.leduc_poker.dream_steinberger_reference.config import (
    DEFAULT_TRAINING_HOURS, DEFAULT_SEEDS, RECORDING_CONFIG, build_config,
)
from experiments.leduc_poker.dream_steinberger_reference.run import (
    compare_policies, load_policy_table, main, read_json, run_training,
    software_metadata, validate_resume_environment,
)
from gcp.dream_steinberger_reference_batch import build_job, make_parser


def _equal(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _equal(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            _equal(a, b)
    else:
        assert left == right


def test_scientific_recipe_and_local_stopping_budget():
    config = build_config()
    assert (config["num_traversals"], config["advantage_train_steps"], config["batch_size"]) == (900, 3000, 2048)
    assert config["network_width"] == build_config(smoke=True)["network_width"] == 64
    assert config["memory_capacity"] == 2_000_000
    assert config["learning_rate"] == .001 and config["grad_clip_norm"] == 1
    assert config["torch_num_threads"] == 1
    assert config["epsilon"] == .5
    assert (config["baseline_train_steps"], config["baseline_batch_size"], config["baseline_memory_capacity"]) == (1000, 512, 200_000)
    assert (config["average_train_steps"], config["average_batch_size"], config["average_memory_capacity"]) == (4000, 2048, 2_000_000)
    assert DEFAULT_TRAINING_HOURS == 36.0
    assert DEFAULT_SEEDS == (1234, 2025, 31415, 27182, 16180)
    assert RECORDING_CONFIG["evaluation_interval_iterations"] is None
    assert RECORDING_CONFIG["full_checkpoint_interval_seconds"] == 2 * 60 * 60
    assert RECORDING_CONFIG["checkpoint_interval_seconds"] == 30 * 60


def test_resume_validates_all_learner_sources_and_runtime():
    saved = software_metadata()
    expected = {"dream_poker/steinberger_dream.py", "dream_poker/steinberger_dream_replay.py",
                "experiments/leduc_poker/dream_steinberger_reference/io.py"}
    assert expected <= saved["source_sha256"].keys()
    for key in expected:
        changed = copy.deepcopy(saved)
        changed["source_sha256"][key] = "changed"
        with pytest.raises(ValueError, match="source has changed"):
            validate_resume_environment(saved, changed)
    changed = copy.deepcopy(saved)
    changed["versions"]["torch"] = "changed"
    with pytest.raises(ValueError, match="recorded torch"):
        validate_resume_environment(saved, changed)


def test_complete_checkpoint_resume_matches_uninterrupted(tmp_path):
    whole, split = tmp_path / "whole", tmp_path / "split"
    run_training(output_dir=whole, smoke=True, max_iterations=4)
    first = run_training(output_dir=split, smoke=True, max_iterations=2)
    assert first["status"] == "iteration_limit_reached"
    old = split / first["end_checkpoint_path"]
    old_bytes = old.read_bytes()
    result = run_training(output_dir=split, smoke=True, max_iterations=4, resume=True)
    left = torch.load(whole / "checkpoints/latest.pt", weights_only=False)
    right = torch.load(split / "checkpoints/latest.pt", weights_only=False)
    _equal(left["solver"], right["solver"])
    assert old.read_bytes() == old_bytes
    assert result["status"] == "iteration_limit_reached" and result["resume_count"] == 1
    assert result["iteration"] == 4 and result["alternating_player_updates"] == 8
    assert not (split / "checkpoints/end_36h.pt").exists()
    rows = read_json(split / "analysis/checkpoint_metrics.json")
    assert len({row["iteration"] for row in rows}) == len(rows)
    assert rows[-1]["nodes_touched"] == right["solver"]["nodes_touched"]
    assert all(row["policy_fitting_seconds"] > 0 for row in rows)
    assert all(row["average_net_exploitability"] == row["average_net_nash_conv"] / 2 for row in rows)
    assert all(row["exploitability"] == row["nash_conv"] / 2 for row in rows)
    assert all(row["evaluation_mode"] == "SINGLE" for row in rows)


def test_policy_table_archive_and_exact_crossplay(tmp_path):
    result = run_training(output_dir=tmp_path / "run", smoke=True, iterations=2)
    game = pyspiel.load_game("leduc_poker")
    table_path = tmp_path / "run" / result["policy_table_path"]
    table = load_policy_table(table_path, game)
    assert len(table.state_lookup) == 936
    assert exploitability.nash_conv(game, table) == pytest.approx(result["nash_conv"], abs=1e-7)
    match = compare_policies(candidate=table_path, opponents=[table_path], output=tmp_path / "match.json")
    assert match["comparisons"][0]["A_EV_seat_averaged"] == pytest.approx(0, abs=1e-7)
    archive = torch.load(tmp_path / "run" / result["policy_archive_path"], weights_only=False)
    assert archive["completed_iterations"] == 2
    average_table = load_policy_table(tmp_path / "run" / result["average_net_policy_table_path"], game)
    assert exploitability.nash_conv(game, average_table) == pytest.approx(result["average_net_nash_conv"], abs=1e-7)
    metadata = read_json(tmp_path / "run/experiment_metadata.json")
    assert "n_iterations=None" in metadata["stopping_budget_provenance"]
    assert metadata["completed_seeds"] == []
    assert (tmp_path / "run/checkpoint_curves.csv").is_file()
    assert (tmp_path / "run/multiseed_curves.npz").is_file()


def test_second_continuation_preserves_learner_state(tmp_path):
    """Two successive resumes must match one uninterrupted learner trajectory."""
    whole, split = tmp_path / "whole", tmp_path / "split"
    run_training(output_dir=whole, smoke=True, max_iterations=6, training_hours=96)
    run_training(output_dir=split, smoke=True, max_iterations=2, training_hours=36)
    middle = run_training(output_dir=split, smoke=True, max_iterations=4,
                          training_hours=72, resume=True)
    assert middle["resume_count"] == 1
    old = split / middle["end_checkpoint_path"]
    old_bytes = old.read_bytes()
    final = run_training(output_dir=split, smoke=True, max_iterations=6,
                         training_hours=96, resume=True)
    left = torch.load(whole / "checkpoints/latest.pt", weights_only=False)
    right = torch.load(split / "checkpoints/latest.pt", weights_only=False)
    _equal(left["solver"], right["solver"])
    assert final["resume_count"] == 2 and final["requested_training_hours"] == 96
    assert old.read_bytes() == old_bytes
    assert len(right["solver"]["history"]) == 2
    assert all(len(history) == 6 for history in right["solver"]["history"])


def test_time_budget_completion_extension_and_monotonic_resume(tmp_path):
    result = run_training(output_dir=tmp_path, smoke=True, training_hours=1e-12)
    assert result["iteration"] == 1 and result["status"] == "complete"
    assert read_json(tmp_path / "experiment_metadata.json")["completed_seeds"] == [1234]
    assert (tmp_path / "checkpoints/end_1e-12h.pt").exists()
    same = run_training(output_dir=tmp_path, smoke=True, training_hours=1e-12, resume=True)
    assert same["iteration"] == 1 and same["status"] == "complete"
    assert len(read_json(tmp_path / "analysis/checkpoint_metrics.json")) == 1
    resumed = run_training(output_dir=tmp_path, smoke=True, max_iterations=2, resume=True)
    assert resumed["iteration"] == 2 and resumed["status"] == "iteration_limit_reached"
    assert resumed["requested_training_hours"] == 36.0
    assert not (tmp_path / "checkpoints/end_36h.pt").exists()
    with pytest.raises(ValueError, match="cannot decrease"):
        run_training(output_dir=tmp_path, smoke=True, training_hours=1, resume=True)


def test_cli_multiseed_smoke_is_sequential_and_isolated(tmp_path):
    result = main(["train", "--output-dir", str(tmp_path), "--smoke", "--iterations", "1",
                   "--seeds", "1234,2025", "--training-hours", "1e-12"])
    assert [row["seed"] for row in result] == [1234, 2025]
    assert all(row["status"] == "complete" for row in result)
    for seed in (1234, 2025):
        assert (tmp_path / f"seed_{seed}/checkpoints/latest.pt").is_file()
    assert (tmp_path / "multiseed_summary.json").is_file()


def _args(*extra):
    return make_parser().parse_args([
        "--output", "job.json", "--repo-ref", "a" * 40, "--run-id", "exp47-test",
        "--bucket-root", "gs://example/experiments", "--service-account", "batch@example.com", *extra])


def test_cloud_defaults_are_five_seeds_36_hours_and_pinned_sources():
    job = build_job(_args())
    group = job["taskGroups"][0]
    assert group["taskCount"] == group["parallelism"] == 5
    assert group["taskCountPerNode"] == 1 and group["taskSpec"]["maxRetryCount"] == 0
    script = group["taskSpec"]["runnables"][0]["script"]["text"]
    assert "SEEDS=(1234 2025 31415 27182 16180)" in script
    assert "--training-hours 36.0 --device cpu --torch-num-threads 1" in script
    assert "--iterations" not in script and "--max-iterations" not in script
    assert "--if-generation-match=0" in script
    assert "gcloud batch jobs submit" not in script
    assert "dream_steinberger_reference.run" in script
    assert "torch==2.8.0" in script and "download.pytorch.org/whl/cpu" in script
    assert '-r "$REPOSITORY/requirements.txt"' not in script
    assert "torchvision" not in script and "nvidia-" not in script
    assert 'export PYTHONPATH="$REPOSITORY"' in script


def test_policy_table_rejects_missing_information_sets_and_illegal_probabilities(tmp_path):
    from experiments.leduc_poker.dream_steinberger_reference.io import save_policy_table, write_json
    from open_spiel.python import policy as osp_policy
    game = pyspiel.load_game("leduc_poker")
    path = tmp_path / "policy.json"
    save_policy_table(game, osp_policy.UniformRandomPolicy(game), path, {})
    payload = read_json(path)
    key = next(iter(payload['policy']))
    del payload['policy'][key]
    write_json(path, payload)
    with pytest.raises(ValueError, match="exactly the game's information states"):
        load_policy_table(path, game)
    save_policy_table(game, osp_policy.UniformRandomPolicy(game), path, {})
    payload = read_json(path)
    payload['policy'][key] = [-1., 1., 1.]
    write_json(path, payload)
    with pytest.raises(ValueError, match="Invalid action probabilities"):
        load_policy_table(path, game)


def test_extra_author_iteration_cadence_is_optional_and_resume_frozen(tmp_path):
    result = run_training(output_dir=tmp_path, smoke=True, max_iterations=1,
                          evaluation_interval_iterations=20)
    metadata = read_json(tmp_path / 'experiment_metadata.json')
    assert metadata['recording_config']['evaluation_interval_iterations'] == 20
    assert result['status'] == 'iteration_limit_reached'
    with pytest.raises(ValueError, match="original recording configuration"):
        run_training(output_dir=tmp_path, smoke=True, max_iterations=2, resume=True)


def test_evaluating_both_modes_preserves_full_learner_state(tmp_path):
    from experiments.leduc_poker.dream_steinberger_reference import run as runner
    solver = runner.SteinbergerDREAMSolver(build_config(smoke=True), 1234)
    solver.train_iteration()
    before = copy.deepcopy(solver.state_dict())
    state = dict(seed=1234, active_training_seconds=1., policy_reconstruction_seconds=0.,
                 persistence_seconds=0., evaluation_seconds=0., policy_fitting_seconds=0.,
                 max_iterations=None, requested_training_hours=36., metrics=[], iterations=[])
    runner._record_policy(solver, state, tmp_path, reasons=['first_iteration'], times=[], nodes=[])
    _equal(before, solver.state_dict())
    assert state['policy_fitting_seconds'] > 0
    assert state['metrics'][0]['average_net_policy_table_path']


def test_cloud_upload_commits_learner_after_its_artifacts(tmp_path, monkeypatch):
    from experiments.leduc_poker.dream_steinberger_reference import io
    checkpoints = tmp_path / 'checkpoints'
    checkpoints.mkdir()
    (checkpoints / 'latest.pt').write_bytes(b'complete learner')
    (checkpoints / 'latest.json').write_text('{}')
    calls = []
    monkeypatch.setattr(io.subprocess, 'run', lambda cmd, **kwargs: calls.append(cmd))
    io._sync(tmp_path, 'gs://example/run/')
    assert calls[0][2] == 'rsync'
    excluded = calls[0][calls[0].index('--exclude') + 1]
    assert re.search(excluded, 'checkpoints/latest.pt')
    assert re.search(excluded, 'checkpoints/latest.json')
    assert re.search(excluded, 'checkpoints/latest.pt.tmp')
    assert not re.search(excluded, 'policies/seed_1234_iter_1.json')
    assert [cmd[-1] for cmd in calls[1:]] == [
        'gs://example/run/checkpoints/latest.pt', 'gs://example/run/checkpoints/latest.json']
    calls.clear()
    def fail_artifact_upload(cmd, **kwargs):
        calls.append(cmd)
        raise subprocess.CalledProcessError(1, cmd)
    monkeypatch.setattr(io.subprocess, 'run', fail_artifact_upload)
    with pytest.raises(subprocess.CalledProcessError):
        io._sync(tmp_path, 'gs://example/run')
    assert len(calls) == 1 and calls[0][2] == 'rsync'


@pytest.mark.parametrize("cap_variable", [None, "MAX_ITERATIONS", "ITERATIONS"])
def test_shell_wrapper_dry_run_executes_with_and_without_pilot_cap(tmp_path, cap_variable):
    """Exercise the user's actual launch wrapper, including macOS Bash 3.2."""
    root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    for key in ("MAX_ITERATIONS", "ITERATIONS", "JOB_ID"):
        env.pop(key, None)
    env.update(PROJECT_ID="test-project", REGION="europe-west1", RUN_ID="exp47-test",
               BUCKET="gs://example/experiments", SA_EMAIL="batch@example.com",
               REPO_REF="a" * 40, SEEDS="1234,2025,31415,27182,16180",
               PARALLELISM="5", TRAINING_HOURS="36", MAX_WALL_HOURS="96",
               JOB_JSON=str(tmp_path / "job.json"))
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    if cap_variable:
        env[cap_variable] = "3"
    result = subprocess.run(["/bin/bash", str(root / "gcp/run_dream_steinberger_reference.sh"),
                             "dry-run"], env=env, text=True, capture_output=True, check=True)
    assert "no job has been submitted" in result.stdout
    job = json.loads((tmp_path / "job.json").read_text())
    group = job["taskGroups"][0]
    assert group["taskCount"] == group["parallelism"] == 5
    script = group["taskSpec"]["runnables"][0]["script"]["text"]
    assert "--training-hours 36.0" in script
    if cap_variable:
        assert "--max-iterations 3" in script
    else:
        assert "--max-iterations" not in script


@pytest.mark.parametrize("extra", [(), ("--resume", "--training-hours", "72"),
                                  ("--kind", "smoke"), ("--max-iterations", "1")])
def test_generated_cloud_bash_valid_and_resume_uses_saved_environment(extra):
    script = build_job(_args(*extra))["taskGroups"][0]["taskSpec"]["runnables"][0]["script"]["text"]
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)
    assert '-r "$OUTPUT_DIR/environment_requirements.txt"' in script
    assert script.index("pip freeze --exclude-editable") < script.index("publish_on_exit()")
    if "--kind" in extra:
        assert "--max-iterations 2" in script and "--training-hours 1e-05" in script
        assert '--sync-uri "$REMOTE_TASK" --smoke' in script


@pytest.mark.parametrize("extra", [("--repo-ref", "main"), ("--iterations", "0"),
                                  ("--training-hours", "nan"), ("--seeds", "1234,1234"),
                                  ("--max-iterations", "0"), ("--kind", "smoke", "--resume")])
def test_cloud_invalid_contracts_rejected(extra):
    with pytest.raises((ValueError, SystemExit)):
        build_job(_args(*extra))


def test_36_hour_scheduler_passes_1000_iterations_and_saves_full_state_every_two_hours(tmp_path, monkeypatch):
    """Run the real scheduler with a cheap learner and an explicit active clock."""
    from experiments.leduc_poker.dream_steinberger_reference import run as runner
    clock = [0.0]
    monkeypatch.setattr(runner.time, 'perf_counter', lambda: clock[0])

    class CheapSolver:
        def __init__(self, config, seed, device='cpu'):
            self.completed_iterations = self.nodes_touched = self.advantage_gradient_steps = 0
        def train_iteration(self):
            self.completed_iterations += 1
            self.nodes_touched += 1000
            clock[0] += 100  # 1,296 iterations are needed to reach 36 active hours.
            return {'iteration': self.completed_iterations, 'nodes_touched': self.nodes_touched}
        def state_dict(self):
            return {'iteration': self.completed_iterations}
        def archive_state_dict(self):
            return {'iteration': self.completed_iterations}
        def fidelity_metadata(self):
            return {'test_learner': True}

    monkeypatch.setattr(runner, 'SteinbergerDREAMSolver', CheapSolver)
    saves, records = [], []
    actual_save = runner._save_training_state
    def save(solver, state, output_dir, *, endpoint=False):
        saves.append((state['active_training_seconds'], endpoint))
        return actual_save(solver, state, output_dir, endpoint=endpoint)
    monkeypatch.setattr(runner, '_save_training_state', save)

    def record(solver, state, output_dir, *, reasons, times, nodes):
        records.append((state['active_training_seconds'], list(reasons), list(times)))
        state['metrics'].append(dict(iteration=solver.completed_iterations,
            alternating_player_updates=2 * solver.completed_iterations,
            nodes_touched=solver.nodes_touched,
            active_training_seconds=state['active_training_seconds'],
            training_hours=state['active_training_seconds']/3600,
            total_training_seconds=state['active_training_seconds'],
            nash_conv=0, exploitability=0, exploitability_milliantes_per_game=0,
            average_policy_value=0))
        clock[0] += 50  # Evaluation overhead must not count towards active training.
    monkeypatch.setattr(runner, '_record_policy', record)
    result = runner.run_training(output_dir=tmp_path)
    assert result['status'] == 'complete' and result['iteration'] == 1296
    assert result['active_training_seconds'] == 36 * 3600
    assert result['max_iterations'] is None
    assert saves == [(h * 3600, h == 36) for h in range(0, 37, 2)]
    assert [t for _, _, times in records for t in times] == list(range(1800, 129601, 1800))
    assert all('iteration_interval' not in reasons for _, reasons, _ in records)
    assert 'training_budget' in records[-1][1]
    assert (tmp_path / 'checkpoints/end_36h.pt').is_file()
    assert read_json(tmp_path / 'experiment_metadata.json')['completed_seeds'] == [1234]
