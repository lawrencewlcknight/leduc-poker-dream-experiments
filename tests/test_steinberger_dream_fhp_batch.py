"""Cloud specifications remain pinned, resumable, and explicit about work."""
import argparse
import json
import os
from pathlib import Path
import subprocess

import pytest

from gcp.dream_steinberger_fhp_72h_batch import build_job, make_parser, parse_seeds


def arguments(*extra):
    return make_parser().parse_args([
        "--output", "/tmp/exp48-test.json", "--run-id", "exp48-test",
        "--repo-ref", "a" * 40, *extra,
    ])


def script(job):
    return job["taskGroups"][0]["taskSpec"]["runnables"][0]["script"]["text"]


def test_production_is_five_independent_72h_tasks():
    job = build_job(arguments())
    group = job["taskGroups"][0]
    assert group["taskCount"] == group["parallelism"] == 5
    assert group["taskCountPerNode"] == 1
    assert group["taskSpec"]["maxRetryCount"] == 0
    assert group["taskSpec"]["maxRunDuration"] == "604800s"
    assert group["taskSpec"]["computeResource"] == {"cpuMilli": 8000, "memoryMib": 15000}
    assert job["allocationPolicy"]["location"]["allowedLocations"] == ["regions/us-central1"]
    assert job["allocationPolicy"]["serviceAccount"]["email"] == (
        "leduc-dream-runner@praxis-citron-391817.iam.gserviceaccount.com"
    )
    policy = job["allocationPolicy"]["instances"][0]["policy"]
    assert policy["machineType"] == "n2-custom-8-16384"
    assert policy["provisioningModel"] == "STANDARD"
    assert policy["bootDisk"] == {"sizeGb": 200, "type": "pd-balanced",
        "image": "projects/batch-custom-image/global/images/family/batch-debian-12-official"}
    text = script(job)
    assert "BUCKET_ROOT=gs://praxis-citron-391817-leduc-poker-dream-results" in text
    assert "SEEDS=(1234 2025 31415 27182 16180)" in text
    assert "--training-hours 72.0" in text
    assert "--full-recipe-pilot" not in text and "--max-iterations" not in text
    assert "--smoke" not in text
    assert "dream_steinberger_reference_72h.run train" in text


def test_full_recipe_pilot_preserves_production_configuration():
    for flag in (("--kind", "pilot"), ("--full-recipe-pilot",)):
        job = build_job(arguments(*flag))
        assert job["taskGroups"][0]["taskCount"] == 1
        assert job["taskGroups"][0]["taskSpec"]["maxRunDuration"] == "86400s"
        assert "--full-recipe-pilot" in script(job)
        assert "--smoke" not in script(job)
        assert "--training-hours 72.0" in script(job)


def test_smoke_is_explicit_and_tiny():
    job = build_job(arguments("--kind", "smoke"))
    assert job["taskGroups"][0]["taskCount"] == 1
    assert "--smoke" in script(job)
    assert "--training-hours 1e-05" in script(job)
    assert job["taskGroups"][0]["taskSpec"]["maxRunDuration"] == "7200s"


def test_resume_restores_source_and_dependencies_before_training():
    text = script(build_job(arguments("--resume")))
    assert 'test -f "$OUTPUT_DIR/checkpoints/latest.pt"' in text
    assert 'gcloud storage rsync --recursive "$REMOTE_TASK" "$OUTPUT_DIR"' in text
    assert '"git_commit", "source_archive_sha256"' in text
    assert '"$OUTPUT_DIR/environment_requirements.txt"' in text
    assert text.index("trap publish_on_exit EXIT") < text.index("pip install")
    assert text.index("pip freeze --exclude-editable") < text.index(".run train")
    assert "--resume" in text
    assert "--if-generation-match=0" in text
    trap = text[text.index("publish_on_exit()"):]
    assert trap.index('"$OUTPUT_DIR/archive" "$REMOTE_TASK/archive"') < trap.index('"$OUTPUT_DIR" "$REMOTE_TASK"')
    assert 'if (( upload_exit == 0 )) && [[ -d "$OUTPUT_DIR" ]]' in trap


def test_invalid_sources_limits_and_modes_are_rejected():
    for flags in (("--repo-ref", "main"), ("--training-hours", "nan"),
                  ("--training-hours", "0"), ("--max-wall-hours", "72"),
                  ("--max-wall-hours", "337"), ("--parallelism", "0"),
                  ("--kind", "smoke", "--resume"), ("--kind", "pilot", "--resume"),
                  ("--kind", "pilot", "--max-iterations", "2"),
                  ("--max-iterations", "0"), ("--run-id", "../escape"),
                  ("--region", "us-central1-a"), ("--region", ""),
                  ("--source-archive-sha256", "b" * 64)):
        with pytest.raises(ValueError):
            build_job(arguments(*flags))


def test_source_archive_requires_digest_and_safe_extraction():
    args = make_parser().parse_args([
        "--output", "/tmp/exp48-test.json", "--run-id", "exp48-test",
        "--source-archive-uri", "gs://source/source.tar.gz",
        "--source-archive-sha256", "b" * 64,
    ])
    text = script(build_job(args))
    assert "Source archive SHA256 does not match" in text
    assert "Unsafe source archive member" in text
    assert "is_relative_to(root)" in text
    args.source_archive_sha256 = "short"
    with pytest.raises(ValueError):
        build_job(args)


def test_seed_selection_and_parallelism_are_explicit():
    job = build_job(arguments("--seeds", "1234,2025,31415", "--parallelism", "2"))
    assert job["taskGroups"][0]["taskCount"] == 3
    assert job["taskGroups"][0]["parallelism"] == 2
    for value in ("", "1,1", "-1", "4294967296", "one"):
        with pytest.raises(argparse.ArgumentTypeError):
            parse_seeds(value)


def test_isolated_cpu_environment_keeps_legacy_requirements_untouched():
    text = script(build_job(arguments()))
    assert 'experiments/fhp/dream_steinberger_reference_72h/requirements.txt' in text
    assert '-r "$REPOSITORY/requirements.txt"' not in text
    assert '-e "$REPOSITORY"' not in text
    assert '"boot_image"' in text
    assert 'batch-debian-12-official' in text
    assert 'assert (3, 10) <= sys.version_info[:2] < (3, 13)' in text


def test_generated_scripts_pass_shell_syntax(tmp_path):
    for mode in ("train", "smoke", "pilot"):
        path = tmp_path / (mode + ".sh")
        path.write_text(script(build_job(arguments("--kind", mode))))
        subprocess.run(["bash", "-n", str(path)], check=True)


@pytest.mark.parametrize("action,overrides", [
    ("dry-run", {}),
    ("run", {}),
    ("status", {}),
    ("run", {"PROJECT_ID": "alternate-project", "REGION": "europe-west2",
             "BUCKET": "alternate-results", "SA_EMAIL": "runner@alternate-project.iam.gserviceaccount.com"}),
])
def test_launcher_routes_jobs_and_workers_to_the_same_destination(tmp_path, action, overrides):
    launcher = Path(__file__).resolve().parents[1] / "gcp/run_dream_steinberger_fhp_72h.sh"
    capture = tmp_path / "gcloud-call.json"
    fake_gcloud = tmp_path / "gcloud"
    fake_gcloud.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, pathlib, sys\n"
        "pathlib.Path(os.environ['GCLOUD_CAPTURE']).write_text(json.dumps(sys.argv[1:]))\n"
    )
    fake_gcloud.chmod(0o755)
    env = os.environ.copy()
    for key in ("PROJECT_ID", "REGION", "BUCKET", "SA_EMAIL", "SOURCE_ARCHIVE_URI",
                "SOURCE_ARCHIVE_SHA256", "KIND", "SEEDS", "PARALLELISM", "MAX_WALL_HOURS",
                "MAX_ITERATIONS", "TRAINING_HOURS", "JOB_ID"):
        env.pop(key, None)
    job_path = tmp_path / "job.json"
    env.update(PATH=str(tmp_path) + os.pathsep + env.get("PATH", ""),
               GCLOUD_CAPTURE=str(capture), JOB_JSON=str(job_path),
               RUN_ID="exp48-launcher-test", REPO_REF="a" * 40, **overrides)
    result = subprocess.run(["bash", str(launcher), action], env=env,
                            check=True, capture_output=True, text=True)
    project = overrides.get("PROJECT_ID", "praxis-citron-391817")
    region = overrides.get("REGION", "us-central1")
    if action == "dry-run":
        assert not capture.exists()
        assert f"project {project}, region {region}" in result.stdout
    else:
        call = json.loads(capture.read_text())
        assert call[:3] == ["batch", "jobs", "list" if action == "status" else "submit"]
        assert call[call.index("--project") + 1] == project
        assert call[call.index("--location") + 1] == region
        if action == "run":
            assert call[call.index("--config") + 1] == str(job_path)
    if action == "status":
        assert not job_path.exists()
        return
    job = json.loads(job_path.read_text())
    assert job["allocationPolicy"]["location"]["allowedLocations"] == [f"regions/{region}"]
    assert job["allocationPolicy"]["serviceAccount"]["email"] == overrides.get(
        "SA_EMAIL", f"leduc-dream-runner@{project}.iam.gserviceaccount.com")
    bucket = overrides.get("BUCKET", f"{project}-leduc-poker-dream-results")
    assert f"BUCKET_ROOT=gs://{bucket}" in script(job)
