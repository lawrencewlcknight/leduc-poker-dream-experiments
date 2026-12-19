#!/usr/bin/env python3
"""Prepare Experiment 47's five-seed 36-to-72-hour continuation.

The worker executes the original learner commit. This local launcher and its
manifest need not be committed or pushed to reproduce the recorded learner.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gcp.dream_steinberger_reference_batch import build_job as original_job, make_parser as original_parser

MANIFEST = ROOT / "experiments/leduc_poker/dream_steinberger_reference/continuation_72h/source_manifest.json"
SEEDS = (1234, 2025, 31415, 27182, 16180)
SOURCE_RUN = "drm47-author36h-20261207-233942"
SOURCE_COMMIT = "68a4e1739ad52ff9742d2bb88a4a97059fcefba3"
BUCKET = "gs://clever-overview-399515-leduc-poker-dream-results"
PROJECT = "clever-overview-399515"
REGION = "europe-west1"
RUN_ID = "drm47-author72h-20261218"
SERVICE_ACCOUNT = "leduc-dream-runner@clever-overview-399515.iam.gserviceaccount.com"
WORKER_ROLES = ("roles/batch.agentReporter", "roles/logging.logWriter")


def load_manifest(path=MANIFEST):
    manifest = json.loads(Path(path).read_text())
    if (manifest.get("schema_version") != 1 or manifest.get("experiment_id") != 47
            or manifest.get("source_run_id") != SOURCE_RUN
            or manifest.get("repo_ref") != SOURCE_COMMIT
            or manifest.get("target_training_hours") != 72
            or tuple(s["seed"] for s in manifest["seeds"]) != SEEDS):
        raise ValueError("The continuation must retain Experiment 47's source and five seeds")
    for seed in manifest["seeds"]:
        if not 36 * 3600 <= seed["active_training_seconds"] < 37 * 3600:
            raise ValueError("Expected a completed 36-hour source checkpoint")
        if set(seed["objects"]) != {"checkpoint", "requirements", "metadata", "summary"}:
            raise ValueError("The complete checkpoint and its provenance are required")
        for obj in seed["objects"].values():
            expected_prefix = f"{BUCKET}/{SOURCE_RUN}/seed_{seed['seed']}/"
            expected_uri = expected_prefix + obj["original_relative_path"] + "#" + obj["generation"]
            if (obj["uri"] != expected_uri or not re.fullmatch(r"[0-9]+", obj["generation"])
                    or obj["size"] <= 0 or not obj["md5_hash"] or not obj["crc32c_hash"]):
                raise ValueError("All source objects must have pinned identities and checksums")
        if seed["objects"]["checkpoint"]["original_relative_path"] != (
                f"checkpoints/seed_{seed['seed']}_iter_{seed['iteration']}_full.pt"):
            raise ValueError("Resume requires the canonical full checkpoint")
    return manifest


def manifest_digest(manifest):
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError("Original launcher changed; review continuation integration")
    return text.replace(old, new, 1)


# This runs on the VM before the original resume path installs dependencies.
STAGE_SOURCE = r'''
import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

manifest_path, output_dir, seed_arg, destination, resuming = sys.argv[1:]
manifest = json.loads(Path(manifest_path).read_text())
out = Path(output_dir)
seed = int(seed_arg)
entry = next(s for s in manifest["seeds"] if s["seed"] == seed)
identity = {"experiment": 47, "seed": seed, "target_training_hours": 72,
            "source_manifest_sha256": hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()}
claim = Path(manifest_path).with_name("continuation_claim.json")
claim.write_text(json.dumps(identity, indent=2) + "\n")

if resuming == "1":
    saved = json.loads(subprocess.check_output(
        ["gcloud", "storage", "cat", destination + "/cloud_run_claim.json"], text=True))
    if saved != identity:
        raise ValueError("Destination belongs to a different continuation")
    subprocess.run(["gcloud", "storage", "rsync", "--recursive", destination, str(out)], check=True)
else:
    # Atomic claim prevents a second writer or accidental reuse of a destination.
    subprocess.run(["gcloud", "storage", "cp", "--if-generation-match=0",
                    str(claim), destination + "/cloud_run_claim.json"], check=True)
    targets = {"checkpoint": out / "checkpoints/latest.pt",
               "requirements": out / "environment_requirements.txt",
               "metadata": out / "continuation_source/experiment_metadata.json",
               "summary": out / "continuation_source/training_summary.json"}
    for role, target in targets.items():
        obj = entry["objects"][role]
        target.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["gcloud", "storage", "cp", obj["uri"], str(target)], check=True)
        digest = hashlib.md5()
        with target.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        if (target.stat().st_size != obj["size"]
                or base64.b64encode(digest.digest()).decode() != obj["md5_hash"]):
            raise ValueError("Downloaded source does not match the frozen manifest")
    # Preserve the old endpoint when latest.pt is atomically replaced on resume.
    original = out / entry["objects"]["checkpoint"]["original_relative_path"]
    os.link(targets["checkpoint"], original)
    os.link(targets["checkpoint"], out / "checkpoints/end_36h.pt")
    (out / "continuation_source/source_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out / "cloud_run_claim.json").write_text(claim.read_text())
'''

CHECK_STATE = r'''
import json
from pathlib import Path
import sys
import torch

out, manifest_file, seed_arg, resuming = sys.argv[1:]
manifest = json.loads(Path(manifest_file).read_text())
seed = int(seed_arg)
source = next(s for s in manifest["seeds"] if s["seed"] == seed)
payload = torch.load(Path(out) / "checkpoints/latest.pt", map_location="cpu", weights_only=False)
if payload.get("type") != "steinberger_dream_training_state" or payload.get("version") != 2:
    raise ValueError("A full resumable learner checkpoint is required")
state, solver = payload["run"], payload["solver"]
if state["seed"] != seed or state["smoke"] or state["provenance"]["git_commit"] != manifest["repo_ref"]:
    raise ValueError("Source seed, production status or learner identity mismatch")
if resuming == "0":
    if (state["active_training_seconds"] != source["active_training_seconds"]
            or solver["completed_iterations"] != source["iteration"]
            or solver["nodes_touched"] != source["nodes_touched"]
            or state["requested_training_hours"] != 36):
        raise ValueError("Checkpoint does not match the recorded 36-hour endpoint")
elif not source["active_training_seconds"] <= state["active_training_seconds"] <= 73 * 3600:
    raise ValueError("Unexpected continuation clock")
if len(solver["history"]) != 2 or any(len(h) != solver["completed_iterations"] for h in solver["history"]):
    raise ValueError("SINGLE requires the complete historical network archive")
print("Validated full continuation state", seed, solver["completed_iterations"], state["active_training_seconds"])
# The original runner additionally checks every learner source hash, numerical
# package version, learning/recording configuration, RNG and optimiser state.
'''


def build_job(manifest, *, run_id=RUN_ID, resume_destination=False):
    if not re.fullmatch(r"[a-z][a-z0-9-]{0,39}[a-z0-9]", run_id) or run_id == SOURCE_RUN:
        raise ValueError("Use a new Batch-compatible continuation run id (2-41 characters)")
    args = original_parser().parse_args([
        "--output", "unused.json", "--repo-ref", SOURCE_COMMIT, "--run-id", run_id,
        "--bucket-root", BUCKET, "--service-account", SERVICE_ACCOUNT,
        "--training-hours", "72", "--max-wall-hours", "96", "--resume"])
    job = original_job(args)
    script = job["taskGroups"][0]["taskSpec"]["runnables"][0]["script"]["text"]
    bootstrap = '''cat > "$WORK_ROOT/source_manifest.json" <<'DREAM47_MANIFEST'
''' + json.dumps(manifest, indent=2) + '''
DREAM47_MANIFEST
  python3 - "$WORK_ROOT/source_manifest.json" "$OUTPUT_DIR" "$SOURCE_SEED" "$REMOTE_TASK" ''' + str(int(resume_destination)) + ''' <<'DREAM47_STAGE'
''' + STAGE_SOURCE + "\nDREAM47_STAGE"
    script = replace_once(script, 'gcloud storage rsync --recursive "$REMOTE_TASK" "$OUTPUT_DIR"', bootstrap)
    validation = '''python - "$OUTPUT_DIR" "$WORK_ROOT/source_manifest.json" "$SOURCE_SEED" ''' + str(int(resume_destination)) + ''' <<'DREAM47_VALIDATE'
''' + CHECK_STATE + "\nDREAM47_VALIDATE"
    script = replace_once(script, "python -m pip check", "python -m pip check\n" + validation)
    job["taskGroups"][0]["taskSpec"]["runnables"][0]["script"]["text"] = script
    job["labels"].update(continuation="36h-to-72h")
    job["allocationPolicy"]["location"] = {"allowedLocations": [f"regions/{REGION}"]}
    return job


def cloud_json(*args):
    return json.loads(subprocess.check_output(["gcloud", *args, "--format=json"], text=True))


def check_worker_roles(policy):
    """Require this launcher's documented, direct project-level runtime grants.

    This deliberately does not infer effective access from conditional, custom
    or inherited roles. Such IAM setups need review before using this launcher.
    """
    member = f"serviceAccount:{SERVICE_ACCOUNT}"
    granted = {binding["role"] for binding in policy.get("bindings", [])
               if member in binding.get("members", []) and not binding.get("condition")}
    missing = sorted(set(WORKER_ROLES) - granted)
    if missing:
        raise ValueError(
            f"Worker {SERVICE_ACCOUNT} is missing the launcher's required direct "
            f"project IAM grants in {PROJECT}: {', '.join(missing)}. "
            "No job was submitted. Have the project administrator review these "
            "grants before retrying; preflight does not change permissions."
        )


def preflight(manifest, *, run_id=RUN_ID, resume_destination=False):
    # Refuse concurrent workers before submitting a second job to the same prefix.
    jobs = cloud_json("batch", "jobs", "list", "--project", PROJECT, "--location", REGION,
                      "--filter", f"name:{run_id}")
    active = [j["name"] for j in jobs if j["status"]["state"] not in {"SUCCEEDED", "FAILED", "DELETION_IN_PROGRESS"}]
    if active:
        raise ValueError(f"Continuation already has active Batch jobs: {active}")
    check_worker_roles(cloud_json("projects", "get-iam-policy", PROJECT))
    source = cloud_json("batch", "jobs", "describe", manifest["source_job_id"],
                        "--project", PROJECT, "--location", REGION)
    if source["status"]["state"] != "SUCCEEDED":
        raise ValueError("Original 36-hour training must be complete")

    def check_seed(entry):
        for obj in entry["objects"].values():
            observed = cloud_json("storage", "objects", "describe", obj["uri"])
            for key in ("size", "generation", "md5_hash", "crc32c_hash"):
                if str(observed[key]) != str(obj[key]):
                    raise ValueError(f"Source identity changed: {obj['uri']} ({key})")
        if resume_destination:
            destination = f"{BUCKET}/{run_id}/seed_{entry['seed']}"
            observed = cloud_json("storage", "objects", "describe", destination + "/checkpoints/latest.pt")
            if int(observed["size"]) <= 0:
                raise ValueError("No complete continuation checkpoint")
        return {"seed": entry["seed"], "source_iteration": entry["iteration"], "source_verified": True}
    with ThreadPoolExecutor(max_workers=5) as pool:
        seeds = list(pool.map(check_seed, manifest["seeds"]))
    return {"source_manifest_sha256": manifest_digest(manifest), "target_training_hours": 72,
            "run_id": run_id, "resume_destination": resume_destination, "seeds": seeds,
            "worker_service_account": SERVICE_ACCOUNT, "verified_worker_roles": list(WORKER_ROLES)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", default=RUN_ID)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--resume-destination", action="store_true")
    args = parser.parse_args(argv)
    manifest = load_manifest(args.manifest)
    job = build_job(manifest, run_id=args.run_id, resume_destination=args.resume_destination)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(job, indent=2) + "\n")
    print(f"Prepared {args.output}; no job has been submitted.")
    if args.preflight:
        report = preflight(manifest, run_id=args.run_id, resume_destination=args.resume_destination)
        path = args.output.with_suffix(".preflight.json")
        path.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Verified all five source checkpoints; report: {path}")
    print(f"Outputs: {BUCKET}/{args.run_id}/seed_SEED/")


if __name__ == "__main__":
    main()
