"""The second continuation restores the exact 72h states and targets 96h."""
import base64
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from gcp import dream_steinberger_reference_96h_batch as launcher
from gcp.dream_steinberger_reference_batch import build_job as original_job, make_parser


@pytest.mark.parametrize("resuming", [False, True])
def test_job_resumes_five_original_learners_with_48h_task_timeout(resuming):
    job = launcher.build_job(launcher.load_manifest(), resume_destination=resuming)
    group = job["taskGroups"][0]
    assert group["taskCount"] == group["parallelism"] == 5
    assert group["taskSpec"]["maxRetryCount"] == 0
    assert group["taskSpec"]["maxRunDuration"] == "172800s"
    script = group["taskSpec"]["runnables"][0]["script"]["text"]
    subprocess.run(["/bin/bash", "-n"], input=script, text=True, check=True)
    assert f"REPO_REF={launcher.SOURCE_COMMIT}" in script
    assert "--training-hours 96.0 --device cpu --torch-num-threads 1" in script
    assert '--sync-uri "$REMOTE_TASK" --resume' in script
    assert "--max-iterations" not in script
    assert '"checkpoints/end_72h.pt"' in script
    assert job["allocationPolicy"]["location"]["allowedLocations"] == ["regions/us-central1"]
    assert job["allocationPolicy"]["serviceAccount"]["email"] == launcher.SERVICE_ACCOUNT
    assert job["labels"]["continuation"] == "72h-to-96h"


def test_short_wall_timeout_requires_a_resumed_learner():
    args = make_parser().parse_args([
        "--output", "unused.json", "--repo-ref", launcher.SOURCE_COMMIT,
        "--run-id", launcher.RUN_ID, "--bucket-root", launcher.BUCKET,
        "--service-account", launcher.SERVICE_ACCOUNT,
        "--training-hours", "96", "--max-wall-hours", "48"])
    with pytest.raises(ValueError, match="wall-time limit"):
        original_job(args)
    args.resume = True
    assert original_job(args)["taskGroups"][0]["taskSpec"]["maxRunDuration"] == "172800s"
    args.max_wall_hours = 0
    with pytest.raises(ValueError, match="positive and finite"):
        original_job(args)


@pytest.mark.parametrize("run_id", [launcher.SOURCE_RUN, "drm47-author36h-20261207-233942", "bad/id"])
def test_rejects_historical_output_prefixes(run_id):
    with pytest.raises(ValueError, match="new Batch-compatible"):
        launcher.build_job(launcher.load_manifest(), run_id=run_id)


@pytest.mark.parametrize("field", ["target_training_hours", "clock", "checkpoint", "checksum", "location"])
def test_rejects_mutated_source_manifest(tmp_path, field):
    manifest = launcher.load_manifest()
    if field == "target_training_hours":
        manifest[field] = 120
    elif field == "clock":
        manifest["seeds"][0]["active_training_seconds"] += 1
    elif field == "checkpoint":
        del manifest["seeds"][0]["objects"]["checkpoint"]
    elif field == "checksum":
        manifest["seeds"][0]["objects"]["checkpoint"]["md5_hash"] = "changed"
    else:
        manifest["storage_verification"]["bucket_location"] = "US-CENTRAL1"
    path = tmp_path / "source.json"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        launcher.load_manifest(path)


def test_staging_pins_input_versions_and_preserves_72h_state(tmp_path, monkeypatch):
    manifest = launcher.load_manifest()
    entry = manifest["seeds"][0]
    data = {role: ("source " + role).encode() for role in entry["objects"]}
    for role, obj in entry["objects"].items():
        obj["size"] = len(data[role])
        obj["md5_hash"] = base64.b64encode(hashlib.md5(data[role]).digest()).decode()
    path, out = tmp_path / "source.json", tmp_path / "output"
    path.write_text(json.dumps(manifest))
    calls = []

    def copy_object(command, **kwargs):
        calls.append(command)
        if "--if-generation-match=0" in command:
            return
        role = next(role for role, obj in entry["objects"].items() if obj["uri"] == command[-2])
        assert "#" in command[-2]
        Path(command[-1]).write_bytes(data[role])

    monkeypatch.setattr(subprocess, "run", copy_object)
    monkeypatch.setattr(sys, "argv", ["stage", str(path), str(out), "1234", "gs://new/seed_1234", "0"])
    exec(compile(launcher.STAGE_SOURCE, "stage", "exec"), {})
    assert "--if-generation-match=0" in calls[0]
    assert len(calls) == 5
    replacement = out / "checkpoints/replacement.pt"
    replacement.write_bytes(b"96h state")
    os.replace(replacement, out / "checkpoints/latest.pt")
    assert (out / "checkpoints/end_72h.pt").read_bytes() == data["checkpoint"]
    assert (out / entry["objects"]["checkpoint"]["original_relative_path"]).read_bytes() == data["checkpoint"]
    assert json.loads((out / "cloud_run_claim.json").read_text())["target_training_hours"] == 96


def test_resume_rejects_a_different_destination_claim(tmp_path, monkeypatch):
    manifest_path = tmp_path / "source.json"
    manifest_path.write_text(launcher.MANIFEST.read_text())
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **k: '{}')
    monkeypatch.setattr(sys, "argv", ["stage", str(manifest_path), str(tmp_path), "1234", "gs://other/run", "1"])
    with pytest.raises(ValueError, match="different continuation"):
        exec(compile(launcher.STAGE_SOURCE, "stage", "exec"), {})


@pytest.mark.parametrize("bad_field", [None, "seed", "history", "clock", "budget", "resume_count"])
def test_source_state_validation(tmp_path, monkeypatch, bad_field):
    import torch
    source = launcher.load_manifest()["seeds"][0]
    payload = {"type": "steinberger_dream_training_state", "version": 2,
               "run": {"seed": 1234, "smoke": False, "provenance": {"git_commit": launcher.SOURCE_COMMIT},
                       "active_training_seconds": source["active_training_seconds"],
                       "requested_training_hours": 72, "resume_count": 1},
               "solver": {"completed_iterations": source["iteration"], "nodes_touched": source["nodes_touched"],
                          "history": [[None] * source["iteration"] for _ in range(2)]}}
    if bad_field == "seed": payload["run"]["seed"] = 2025
    if bad_field == "history": payload["solver"]["history"][0].pop()
    if bad_field == "clock": payload["run"]["active_training_seconds"] = 36 * 3600
    if bad_field == "budget": payload["run"]["requested_training_hours"] = 36
    if bad_field == "resume_count": payload["run"]["resume_count"] = 0
    monkeypatch.setattr(torch, "load", lambda *a, **k: payload)
    monkeypatch.setattr(sys, "argv", ["validate", str(tmp_path), str(launcher.MANIFEST), "1234", "0"])
    if bad_field:
        with pytest.raises(ValueError):
            exec(compile(launcher.CHECK_STATE, "validate", "exec"), {})
    else:
        exec(compile(launcher.CHECK_STATE, "validate", "exec"), {})


@pytest.mark.parametrize("problem", [None, "active", "region", "source", "object"])
def test_preflight_checks_live_inputs_region_and_writers(monkeypatch, problem):
    manifest = launcher.load_manifest()
    objects = {obj["uri"]: obj for seed in manifest["seeds"] for obj in seed["objects"].values()}
    member = f"serviceAccount:{launcher.SERVICE_ACCOUNT}"

    def cloud(*args):
        if args[:3] == ("batch", "jobs", "list"):
            return [{"name": "existing", "status": {"state": "RUNNING"}}] if problem == "active" else []
        if args[:2] == ("projects", "get-iam-policy"):
            return {"bindings": [{"role": role, "members": [member]} for role in launcher.WORKER_ROLES]}
        if args[:3] == ("storage", "buckets", "get-iam-policy"):
            return {"bindings": [{"role": "roles/storage.objectAdmin", "members": [member]}]}
        if args[:3] == ("storage", "buckets", "describe"):
            return {"location": "US-CENTRAL1" if problem == "region" else "EUROPE-WEST1", "location_type": "region"}
        if args[:3] == ("batch", "jobs", "describe"):
            job = copy.deepcopy(manifest["storage_verification"]["source_job"])
            if problem == "source": job["status"]["state"] = "RUNNING"
            return job
        if args[:3] == ("storage", "objects", "describe"):
            obj = dict(objects[args[3]])
            if problem == "object": obj["size"] = 0
            return obj
        pytest.fail(f"Unexpected cloud request: {args}")

    monkeypatch.setattr(launcher, "cloud_json", cloud)
    if problem:
        with pytest.raises(ValueError):
            launcher.preflight(manifest)
    else:
        report = launcher.preflight(manifest)
        assert report["target_training_hours"] == 96
        assert report["bucket_location"] == "EUROPE-WEST1"
        assert len(report["seeds"]) == 5


def test_prepare_wrapper_is_local_and_status_uses_new_run(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    wrapper = repo / "gcp/run_dream_steinberger_reference_96h.sh"
    fake = tmp_path / "gcloud"
    fake.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    fake.chmod(0o755)
    env = os.environ.copy()
    env.pop("DREAM_RUN_ID", None)
    env["DREAM_JOB_JSON"] = str(tmp_path / "job.json")
    env["PATH"] = str(tmp_path) + os.pathsep + str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
    prepared = subprocess.run(["/bin/bash", str(wrapper), "prepare"], env=env,
                              capture_output=True, text=True, check=True)
    assert "no job has been submitted" in prepared.stdout
    assert json.loads((tmp_path / "job.json").read_text())["taskGroups"][0]["taskCount"] == 5
    status = subprocess.run(["/bin/bash", str(wrapper), "status"], env=env,
                            capture_output=True, text=True, check=True)
    assert status.stdout.splitlines() == ["batch", "jobs", "list", f"--project={launcher.PROJECT}",
                                         "--location=us-central1", f"--filter=name:{launcher.RUN_ID}",
                                         "--format=table(name.basename(),status.state,createTime)"]
