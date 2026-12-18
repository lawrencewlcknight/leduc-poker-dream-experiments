#!/usr/bin/env bash
# Preparation is the default. Only run/resume submit a paid Batch job.
set -Eeuo pipefail
ACTION="${1:-prepare}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
DREAM_RUN_ID="${DREAM_RUN_ID:-drm47-author72h-20261218}"
DREAM_JOB_JSON="${DREAM_JOB_JSON:-$REPO_DIR/outputs/$DREAM_RUN_ID/batch.json}"
case "$ACTION" in prepare|preflight|run|resume|status) ;; *)
  echo "Usage: bash $0 [prepare|preflight|run|resume|status]" >&2; exit 2 ;;
esac
if [[ "$ACTION" == status ]]; then
  exec gcloud batch jobs list --project=clever-overview-399515 --location=europe-west1 \
    --filter="name:$DREAM_RUN_ID" --format='table(name.basename(),status.state,createTime)'
fi
FLAGS=(--run-id "$DREAM_RUN_ID" --output "$DREAM_JOB_JSON")
if [[ "$ACTION" != prepare ]]; then FLAGS+=(--preflight); fi
if [[ "$ACTION" == resume ]]; then FLAGS+=(--resume-destination); fi
python3 "$SCRIPT_DIR/dream_steinberger_reference_72h_batch.py" "${FLAGS[@]}"
if [[ "$ACTION" == prepare || "$ACTION" == preflight ]]; then exit 0; fi
DREAM_JOB_ID="$DREAM_RUN_ID-train"
if [[ "$ACTION" == resume ]]; then DREAM_JOB_ID="$DREAM_RUN_ID-r$(date -u '+%H%M%S')"; fi
gcloud batch jobs submit "$DREAM_JOB_ID" --project=clever-overview-399515 \
  --location=europe-west1 --config="$DREAM_JOB_JSON"
