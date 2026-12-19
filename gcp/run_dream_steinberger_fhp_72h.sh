#!/usr/bin/env bash
# Default only writes a reviewable Batch specification; submission is explicit.
set -Eeuo pipefail
ACTION="${1:-dry-run}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
BUILDER="$SCRIPT_DIR/dream_steinberger_fhp_72h_batch.py"
MODULE="experiments.fhp.dream_steinberger_reference_72h.run"
case "$ACTION" in
  smoke-local)
    cd "$REPO_DIR"
    exec python3 -m "$MODULE" train --smoke --seed 1234 \
      --output-dir "${SMOKE_OUTPUT:-/tmp/dream-fhp-exp48-smoke}" ;;
  pilot-local)
    cd "$REPO_DIR"
    exec python3 -m "$MODULE" train --full-recipe-pilot --seed 1234 \
      --device cpu --torch-num-threads 8 \
      --output-dir "${PILOT_OUTPUT:-/tmp/dream-fhp-exp48-pilot}" ;;
  dry-run|run|resume|smoke-cloud|pilot-cloud|status) ;;
  *) echo "Usage: $0 [dry-run|run|resume|smoke-local|pilot-local|smoke-cloud|pilot-cloud|status]" >&2; exit 2 ;;
esac
PROJECT_ID="${PROJECT_ID:-praxis-citron-391817}"
REGION="${REGION:-us-central1}"
: "${RUN_ID:?Set RUN_ID to a unique Batch-compatible experiment name}"
if [[ ! "$RUN_ID" =~ ^[a-z][a-z0-9-]{0,45}[a-z0-9]$ ]]; then
  echo "RUN_ID must be 2-47 lowercase letters, digits or hyphens" >&2; exit 2
fi
if [[ "$ACTION" == "status" ]]; then
  exec gcloud batch jobs list --project "$PROJECT_ID" --location "$REGION" \
    --filter="name:${RUN_ID}" --format='table(name.basename(),status.state,createTime)'
fi
BUCKET="${BUCKET:-gs://${PROJECT_ID}-leduc-poker-dream-results}"
SA_EMAIL="${SA_EMAIL:-leduc-dream-runner@${PROJECT_ID}.iam.gserviceaccount.com}"
if [[ "$BUCKET" == gs://* ]]; then BUCKET_ROOT="${BUCKET%/}"; else BUCKET_ROOT="gs://${BUCKET%/}"; fi
# Keep this array nonempty: macOS Bash 3.2 considers an empty array unset under -u.
FLAGS=(--bucket-root "$BUCKET_ROOT" --service-account "$SA_EMAIL" --region "$REGION")
if [[ -n "${REPO_REF:-}" && -n "${SOURCE_ARCHIVE_URI:-}" ]]; then
  echo "Set exactly one of REPO_REF and SOURCE_ARCHIVE_URI" >&2; exit 2
elif [[ -n "${SOURCE_ARCHIVE_URI:-}" ]]; then
  : "${SOURCE_ARCHIVE_SHA256:?Set SOURCE_ARCHIVE_SHA256}"
  FLAGS+=(--source-archive-uri "$SOURCE_ARCHIVE_URI" --source-archive-sha256 "$SOURCE_ARCHIVE_SHA256")
else
  : "${REPO_REF:?Set REPO_REF to the full pushed commit SHA}"
  FLAGS+=(--repo-ref "$REPO_REF")
fi
KIND="${KIND:-train}"
if [[ "$ACTION" == "smoke-cloud" ]]; then KIND=smoke; fi
if [[ "$ACTION" == "pilot-cloud" ]]; then KIND=pilot; fi
FLAGS+=(--kind "$KIND")
if [[ "$ACTION" == "resume" ]]; then FLAGS+=(--resume); fi
if [[ -n "${SEEDS:-}" ]]; then FLAGS+=(--seeds "$SEEDS"); fi
if [[ -n "${PARALLELISM:-}" ]]; then FLAGS+=(--parallelism "$PARALLELISM"); fi
if [[ -n "${MAX_WALL_HOURS:-}" ]]; then FLAGS+=(--max-wall-hours "$MAX_WALL_HOURS"); fi
if [[ -n "${MAX_ITERATIONS:-}" ]]; then FLAGS+=(--max-iterations "$MAX_ITERATIONS"); fi
JOB_JSON="${JOB_JSON:-/tmp/${RUN_ID}-exp48.json}"
python3 "$BUILDER" --output "$JOB_JSON" --run-id "$RUN_ID" \
  --training-hours "${TRAINING_HOURS:-72}" "${FLAGS[@]}"
if [[ "$ACTION" == "dry-run" ]]; then
  echo "Prepared Experiment 48 for project $PROJECT_ID, region $REGION."
  echo "Artifacts: $BUCKET_ROOT/$RUN_ID/"
  exit 0
fi
if [[ "$ACTION" == "resume" && -z "${JOB_ID:-}" ]]; then
  JOB_ID="${RUN_ID}-resume-$(date -u '+%H%M%S')"
fi
JOB_ID="${JOB_ID:-${RUN_ID}-${KIND}}"
gcloud batch jobs submit "$JOB_ID" --project "$PROJECT_ID" --location "$REGION" --config "$JOB_JSON"
echo "Submitted $JOB_ID. Artifacts: $BUCKET_ROOT/$RUN_ID/"
