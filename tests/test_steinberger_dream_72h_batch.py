"""Continuation preserves the old endpoint and refuses invalid resume inputs."""
import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from gcp.dream_steinberger_reference_72h_batch import (
    BUCKET, CHECK_STATE, MANIFEST, ORIGINAL_MANIFEST, PROJECT, REGION, RUN_ID, SERVICE_ACCOUNT,
    SOURCE_COMMIT, SOURCE_RUN, STAGE_SOURCE, WORKER_ROLES, build_job, check_worker_roles,
    check_worker_storage, load_manifest, preflight,
)


@pytest.mark.parametrize("resuming", [False, True])
def test_job_pins_original_learner_and_continues_all_five_seeds(resuming):
    job = build_job(load_manifest(), resume_destination=resuming)
    group = job["taskGroups"][0]
    assert group["taskCount"] == group["parallelism"] == 5
    assert group["taskSpec"]["maxRetryCount"] == 0
    script = group["taskSpec"]["runnables"][0]["script"]["text"]
    subprocess.run(["/bin/bash", "-n"], input=script, text=True, check=True)
    assert f"REPO_REF={SOURCE_COMMIT}" in script
    assert f"RUN_ID={RUN_ID}" in script
    assert '--training-hours 72.0 --device cpu --torch-num-threads 1' in script
    assert '--sync-uri "$REMOTE_TASK" --resume' in script
    assert "--max-iterations" not in script
    assert "pip install --no-cache-dir --no-build-isolation" in script
    assert '"checkpoints/end_36h.pt"' in script
    assert job["allocationPolicy"]["location"]["allowedLocations"] == ["regions/us-central1"]
    assert job["allocationPolicy"]["serviceAccount"]["email"] == SERVICE_ACCOUNT
    assert f"BUCKET_ROOT={BUCKET}" in script
    assert PROJECT == "praxis-citron-391817"
    assert all(obj["uri"].startswith(BUCKET + "/")
               for entry in load_manifest()["seeds"] for obj in entry["objects"].values())


def test_rejects_source_destination_collision_and_incomplete_manifest(tmp_path):
    with pytest.raises(ValueError, match="new Batch-compatible"):
        build_job(load_manifest(), run_id=SOURCE_RUN)
    manifest = load_manifest()
    del manifest["seeds"][0]["objects"]["checkpoint"]
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="complete checkpoint"):
        load_manifest(path)


def test_staging_preserves_original_bytes_after_latest_is_replaced(tmp_path, monkeypatch):
    manifest = load_manifest()
    entry = manifest["seeds"][0]
    data = {k: ("original " + k).encode() for k in entry["objects"]}
    for role, obj in entry["objects"].items():
        obj["size"] = len(data[role])
        obj["md5_hash"] = base64.b64encode(hashlib.md5(data[role]).digest()).decode()
    manifest_file, out = tmp_path / "source.json", tmp_path / "output"
    manifest_file.write_text(json.dumps(manifest))
    calls = []
    def fake_copy(cmd, **kwargs):
        calls.append(cmd)
        if "--if-generation-match=0" in cmd:
            return
        role = next(k for k, obj in entry["objects"].items() if obj["uri"] == cmd[-2])
        Path(cmd[-1]).write_bytes(data[role])
    monkeypatch.setattr(subprocess, "run", fake_copy)
    monkeypatch.setattr(sys, "argv", ["stage", str(manifest_file), str(out), "1234", "gs://new/run/seed_1234", "0"])
    exec(compile(STAGE_SOURCE, "worker-stage", "exec"), {})
    assert "--if-generation-match=0" in calls[0]
    assert len(calls) == 5
    replacement = out / "checkpoints/replacement.pt"
    replacement.write_bytes(b"72-hour state")
    os.replace(replacement, out / "checkpoints/latest.pt")
    assert (out / "checkpoints/end_36h.pt").read_bytes() == data["checkpoint"]
    assert (out / entry["objects"]["checkpoint"]["original_relative_path"]).read_bytes() == data["checkpoint"]
    assert (out / "continuation_source/training_summary.json").read_bytes() == data["summary"]


def test_staging_rejects_wrong_checksum(tmp_path, monkeypatch):
    manifest_file = tmp_path / "source.json"
    manifest_file.write_text(MANIFEST.read_text())
    def wrong_copy(cmd, **kwargs):
        if "--if-generation-match=0" not in cmd:
            Path(cmd[-1]).write_bytes(b"wrong checkpoint")
    monkeypatch.setattr(subprocess, "run", wrong_copy)
    monkeypatch.setattr(sys, "argv", ["stage", str(manifest_file), str(tmp_path / "out"), "1234", "gs://new/run/seed_1234", "0"])
    with pytest.raises(ValueError, match="frozen manifest"):
        exec(compile(STAGE_SOURCE, "worker-stage", "exec"), {})


def test_destination_resume_rejects_different_source_identity(tmp_path, monkeypatch):
    manifest_file = tmp_path / "source.json"
    manifest_file.write_text(MANIFEST.read_text())
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **k: '{}')
    monkeypatch.setattr(sys, "argv", ["stage", str(manifest_file), str(tmp_path / "out"), "1234", "gs://new/run/seed_1234", "1"])
    with pytest.raises(ValueError, match="different continuation"):
        exec(compile(STAGE_SOURCE, "worker-stage", "exec"), {})


@pytest.mark.parametrize("bad_field", [None, "seed", "history", "clock"])
def test_full_state_validation_rejects_mismatched_or_thinned_state(tmp_path, monkeypatch, bad_field):
    import torch
    manifest = load_manifest()
    entry = manifest["seeds"][0]
    payload = {"type": "steinberger_dream_training_state", "version": 2,
               "run": {"seed": 1234, "smoke": False, "provenance": {"git_commit": SOURCE_COMMIT},
                       "active_training_seconds": entry["active_training_seconds"], "requested_training_hours": 36},
               "solver": {"completed_iterations": entry["iteration"], "nodes_touched": entry["nodes_touched"],
                          "history": [[None] * entry["iteration"] for _ in range(2)]}}
    if bad_field == "seed": payload["run"]["seed"] = 2025
    if bad_field == "history": payload["solver"]["history"][0].pop()
    if bad_field == "clock": payload["run"]["active_training_seconds"] = 0
    monkeypatch.setattr(torch, "load", lambda *a, **k: payload)
    monkeypatch.setattr(sys, "argv", ["validate", str(tmp_path), str(MANIFEST), "1234", "0"])
    if bad_field:
        with pytest.raises(ValueError): exec(compile(CHECK_STATE, "worker-validation", "exec"), {})
    else:
        exec(compile(CHECK_STATE, "worker-validation", "exec"), {})


@pytest.mark.parametrize("state", ["RUNNING", "DELETION_IN_PROGRESS"])
def test_preflight_rejects_active_writer(monkeypatch, state):
    from gcp import dream_steinberger_reference_72h_batch as launcher
    monkeypatch.setattr(launcher, "cloud_json", lambda *args: [{"name": "existing", "status": {"state": state}}])
    with pytest.raises(ValueError, match="active Batch jobs"):
        preflight(load_manifest())


@pytest.mark.parametrize("missing_role", WORKER_ROLES)
def test_preflight_rejects_removed_worker_grants_before_reading_checkpoints(monkeypatch, missing_role):
    from gcp import dream_steinberger_reference_72h_batch as launcher
    calls = []
    def fake_cloud(*args):
        calls.append(args)
        if args[:3] == ("batch", "jobs", "list"):
            return []
        if args[:2] == ("projects", "get-iam-policy"):
            return {"bindings": [{"role": role, "members": [f"serviceAccount:{SERVICE_ACCOUNT}"]}
                                 for role in WORKER_ROLES if role != missing_role]}
        pytest.fail("Must stop before downloading source or submitting a job")
    monkeypatch.setattr(launcher, "cloud_json", fake_cloud)
    with pytest.raises(ValueError, match=missing_role):
        preflight(load_manifest())
    assert len(calls) == 2


def test_worker_role_check_accepts_required_grants_and_rejects_conditional_or_other_members():
    policy = {"bindings": [{"role": role, "members": [f"serviceAccount:{SERVICE_ACCOUNT}"]}
                           for role in WORKER_ROLES]}
    check_worker_roles(policy)
    policy["bindings"][0]["condition"] = {"expression": "false"}
    with pytest.raises(ValueError, match="roles/batch.agentReporter"):
        check_worker_roles(policy)
    del policy["bindings"][0]["condition"]
    policy["bindings"][0]["members"] = ["serviceAccount:another-worker@example.com"]
    with pytest.raises(ValueError, match="roles/batch.agentReporter"):
        check_worker_roles(policy)


def test_prepare_wrapper_has_no_cloud_side_effects(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env.update(DREAM_JOB_JSON=str(tmp_path / "job.json"))
    env.pop("DREAM_RUN_ID", None)
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
    result = subprocess.run(["/bin/bash", str(repo / "gcp/run_dream_steinberger_reference_72h.sh"), "prepare"],
                            env=env, capture_output=True, text=True, check=True)
    assert "no job has been submitted" in result.stdout
    assert f"Project: {PROJECT}; compute region: {REGION}" in result.stdout
    assert json.loads((tmp_path / "job.json").read_text())["taskGroups"][0]["taskCount"] == 5


@pytest.mark.parametrize("field", ["size", "md5_hash", "crc32c_hash", "original_uri", "uri", "iteration", "source_manifest_sha256"])
def test_praxis_manifest_rejects_changed_content_or_provenance(tmp_path, field):
    manifest = load_manifest()
    if field == "iteration":
        manifest["seeds"][0][field] += 1
    elif field == "source_manifest_sha256":
        manifest["storage_verification"][field] = "changed"
    else:
        obj = manifest["seeds"][0]["objects"]["checkpoint"]
        obj[field] = obj[field] + 1 if field == "size" else "changed"
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        load_manifest(path)


def test_preflight_verifies_praxis_storage_without_calling_old_project(monkeypatch):
    from gcp import dream_steinberger_reference_72h_batch as launcher
    manifest = load_manifest()
    objects = {obj["uri"]: obj for seed in manifest["seeds"] for obj in seed["objects"].values()}
    calls = []
    member = f"serviceAccount:{SERVICE_ACCOUNT}"
    def fake_cloud(*args):
        calls.append(args)
        assert not any("clever-overview" in arg for arg in args)
        if args[:3] == ("batch", "jobs", "list"):
            assert args[args.index("--project") + 1] == PROJECT
            assert args[args.index("--location") + 1] == REGION
            return []
        if args[:2] == ("projects", "get-iam-policy"):
            return {"bindings": [{"role": role, "members": [member]} for role in WORKER_ROLES]}
        if args[:3] == ("storage", "buckets", "get-iam-policy"):
            assert args[3] == BUCKET
            return {"bindings": [{"role": "roles/storage.objectAdmin", "members": [member]}]}
        if args[:3] == ("storage", "objects", "describe"):
            return objects[args[3]]
        pytest.fail(f"Unexpected cloud request: {args}")
    monkeypatch.setattr(launcher, "cloud_json", fake_cloud)
    report = preflight(manifest)
    assert report["project"] == PROJECT
    assert report["region"] == REGION
    assert report["worker_storage_verified"]
    assert len(report["seeds"]) == 5
    assert len(calls) == 23


def test_worker_storage_requires_read_and_write_access():
    member = f"serviceAccount:{SERVICE_ACCOUNT}"
    for role in ("roles/storage.objectUser", "roles/storage.objectAdmin"):
        check_worker_storage({"bindings": [{"role": role, "members": [member]}]})
    for role in ("roles/storage.objectViewer", "roles/storage.objectCreator"):
        with pytest.raises(ValueError, match="read inputs and write results"):
            check_worker_storage({"bindings": [{"role": role, "members": [member]}]})


def test_status_wrapper_queries_new_project_and_run(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    fake_gcloud = tmp_path / "gcloud"
    fake_gcloud.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    fake_gcloud.chmod(0o755)
    env = os.environ.copy()
    env.pop("DREAM_RUN_ID", None)
    env["PATH"] = str(tmp_path) + os.pathsep + env["PATH"]
    result = subprocess.run(["/bin/bash", str(repo / "gcp/run_dream_steinberger_reference_72h.sh"), "status"],
                            env=env, capture_output=True, text=True, check=True)
    assert result.stdout.splitlines() == ["batch", "jobs", "list", f"--project={PROJECT}",
                                         f"--location={REGION}", f"--filter=name:{RUN_ID}",
                                         "--format=table(name.basename(),status.state,createTime)"]
