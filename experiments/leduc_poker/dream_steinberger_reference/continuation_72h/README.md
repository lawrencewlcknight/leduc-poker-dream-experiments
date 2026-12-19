# Experiment 47 continuation: 36 to 72 active training hours

This study continues all five completed author-reference Leduc DREAM learners
to 72 cumulative active training hours. It tests whether the historical-mixture
policy continues to improve beyond the original 36-hour endpoint. It remains
an extension of Experiment 47; the learner's experiment identifier stays 47.

## Fixed design

- Source run: `drm47-author36h-20261207-233942`.
- Source revision: `68a4e1739ad52ff9742d2bb88a4a97059fcefba3`.
- Seeds: `1234, 2025, 31415, 27182, 16180`.
- Restore the complete 36-hour learner: replay, models, persistent critic
  optimiser, random state, clocks and every historical regret network.
- Extend to **72 cumulative active hours**, stopping after a complete two-player
  iteration. The original endpoints slightly exceed 36 hours; additional active
  work is therefore approximately 36 hours, with another final-iteration overshoot.
- Preserve the original learning and recording configurations, CPU execution,
  numerical package versions and one Torch thread.
- **SINGLE is primary**, with AVRG_NET retained as a secondary measurement.
  Changing policy extraction or suppressing AVRG_NET is outside this study.
- Evaluate every 30 active minutes and at outstanding original node milestones.
  Save resumable state every two active hours and at the final endpoint.
- Five `n2-standard-8` workers, one seed per worker, 200 GB disks, in
  `europe-west1`. Each new task has a 96-hour wall limit and no automatic retries.
  Evaluation, policy fitting, checkpoint I/O and uploads are outside active time.

## Source recovery and integrity

On 18 December 2026 the original prefix had no live results. The five canonical
full checkpoints and their metadata, summaries and environment locks were
restored from soft deletion before the reported permanent-deletion deadline.
`source_manifest.json` records the restored object generations, sizes, MD5 and
CRC32C checksums, and each seed's exact source iteration, node count and clock.

Earlier housekeeping retained only one full-state object per seed, named
`checkpoints/seed_SEED_iter_ITERATION_full.pt`; it removed redundant aliases and
standalone model archives. The new worker explicitly stages that canonical
checkpoint as local `checkpoints/latest.pt`, which the original runner requires.
The runner verifies configuration, source hashes and numerical versions before
restoring the learner. The launcher also checks the saved seed, endpoint and
complete historical-network count.

The new cloud prefix is `gs://clever-overview-399515-leduc-poker-dream-results/`
`drm47-author72h-20261218/seed_SEED/`. Original checkpoints are read-only inputs.
Each new output keeps the original 36-hour full checkpoint and copies of its
metadata and summary under `continuation_source/`. Historical metric rows are
reconstructed from the checkpoint, then extended. Old portable policy exports
are not copied; metrics retaining old policy paths do not imply those files are
present in the continuation prefix. New policy exports are saved normally.

## Prepare, check, launch and recover

Run from the repository root. Preparation is local and does not submit a job:

```bash
bash gcp/run_dream_steinberger_reference_72h.sh prepare
bash gcp/run_dream_steinberger_reference_72h.sh preflight
```

The prepared specification is `outputs/drm47-author72h-20261218/batch.json`.
Preflight checks the worker's direct project-level `roles/batch.agentReporter`
and `roles/logging.logWriter` grants, checks all 20 pinned source objects and
refuses an active continuation job. It reads IAM policy without changing it;
conditional, custom or inherited grants require a separate access review.
The worker atomically claims its destination prefix, refusing reuse. The
generated job embeds the input manifest and runs the original learner revision;
there is no requirement to push the new launcher before execution.

Submit the five-worker continuation when ready:

```bash
bash gcp/run_dream_steinberger_reference_72h.sh run
bash gcp/run_dream_steinberger_reference_72h.sh status
```

After a failed job has stopped, the following uses the new run's latest saved
checkpoints, retaining the cumulative 72-hour target:

```bash
bash gcp/run_dream_steinberger_reference_72h.sh resume
```

If a worker failed before uploading any continuation checkpoint, inspect the
failure and start a new destination using `DREAM_RUN_ID=drm47-author72h-NEWID`.
Do not reuse a prefix with an active writer. Existing continuation checkpoints
are required for all five seeds when using `resume`.

## Startup failure on 18 December 2026

The Git branch is `dream-exp47-72h-continuation`; the submitted Batch job was
`drm47-author72h-20261218-train` in project `clever-overview-399515`, region
`europe-west1`. It was submitted at 01:44:52 UTC and failed at 02:07:15 UTC,
before training began, with no VM agent reporting within 1,080 seconds.
The continuation output prefix contained no objects when checked on 19 December.

Project audit logs record removal of `roles/batch.agentReporter` and
`roles/logging.logWriter` from
`leduc-dream-runner@clever-overview-399515.iam.gserviceaccount.com` at
17:11:36 UTC on 16 December. Both grants were still absent on 19 December.
Its bucket-level `roles/storage.objectAdmin` grant remains present. This accounts
for the startup failure and missing agent logs; no learner change is indicated.

Restoring access requires the project administrator's approval because these
grants were removed in a broader IAM change. The two required runtime grants
can be restored with the following commands **after approval**:

```bash
gcloud projects add-iam-policy-binding clever-overview-399515 \
  --member=serviceAccount:leduc-dream-runner@clever-overview-399515.iam.gserviceaccount.com \
  --role=roles/batch.agentReporter --condition=None
gcloud projects add-iam-policy-binding clever-overview-399515 \
  --member=serviceAccount:leduc-dream-runner@clever-overview-399515.iam.gserviceaccount.com \
  --role=roles/logging.logWriter --condition=None
```

Once access is restored, use a fresh destination and job name. The failed job
has no continuation checkpoint, so this is a `run` from the original 36-hour
states rather than `resume` from the failed continuation:

```bash
export DREAM_RUN_ID=drm47-author72h-20261219
bash gcp/run_dream_steinberger_reference_72h.sh preflight
bash gcp/run_dream_steinberger_reference_72h.sh run
bash gcp/run_dream_steinberger_reference_72h.sh status
```

Expected retry job: `drm47-author72h-20261219-train`. Preparation of these
instructions does not restore permissions or submit the retry.

### Approved relaunch on 19 December 2026

After user approval, only the two runtime roles above were restored. Preflight
verified both roles and all 20 pinned source objects. The retry was submitted
at 01:57:38 UTC and entered `RUNNING` at 01:58:20 UTC with all five tasks running.
Task logs confirmed full checkpoint validation and entry into the resumed
training loop for every seed by 01:59:59 UTC, with a 72-hour cumulative target.
The original learner revision and training configuration remain unchanged.

Active run: `drm47-author72h-20261219`; Batch job:
`drm47-author72h-20261219-train`. Results use this run's prefix in the same
bucket. To inspect this retry rather than the failed default run:

```bash
DREAM_RUN_ID=drm47-author72h-20261219 bash gcp/run_dream_steinberger_reference_72h.sh status
```

## Planned analysis

The primary comparison is the **paired change in SINGLE exploitability from
36 to 72 active hours**, with one observation per seed. Report both endpoint
means with standard errors, the five paired changes and a paired 95% interval.
Use the recorded 36-hour endpoint and first complete iteration reaching 72
hours; do not choose the best checkpoint retrospectively as the primary result.

Secondary results include 48- and 60-hour measurements, the 60-to-72-hour
change, the final five-checkpoint mean, node efficiency and the paired
AVRG_NET-minus-SINGLE gap. Use actual saved time/iteration/node coordinates.
The original runner only has named 12/24/36-hour flags: select later boundaries
using `crossed_time_boundaries_seconds` or the actual training clock, rather than
looking for nonexistent `is_72h_endpoint` fields. Both the old and new endpoint
rows can have `is_training_budget_endpoint=true`; distinguish the budgets.

These are continued trajectories of the same five seeds. The extension was
chosen after viewing the 36-hour results, and is not an independent confirmation
or a new hyperparameter comparison. Lower exploitability would support further
improvement under the fixed learner; it would not establish eventual convergence.
