# Experiment 47 continuation: 72 to 96 active training hours

Continue the same five author-reference Leduc DREAM learners for approximately
24 more active hours, stopping after the first full two-player iteration that
reaches **96 cumulative active training hours**. This is a second continuation
of Experiment 47, following its 36-to-72-hour extension.

The 72-hour run completed on 20 December 2026 at 19:31:12 UTC. SINGLE mean
exploitability fell from 0.067204 at 36 hours to 0.050685 at 72 hours. All five
seeds improved; the further extension was selected after inspecting those
results and is not an independent replication.

## Fixed design and inputs

- Seeds: `1234, 2025, 31415, 27182, 16180`.
- Source run: `drm47-author72h-praxis-20261219`.
- Source job: `drm47-author72h-praxis-20261219-train`, verified `SUCCEEDED` with
  five successful tasks in project `praxis-citron-391817`, region `us-central1`.
- Frozen learner revision: `68a4e1739ad52ff9742d2bb88a4a97059fcefba3`.
- Restore the full 72-hour state: replay buffers, all historical regret
  networks, persistent critic optimiser, RNG state, metrics and clocks.
- Keep the original learner, numerical package versions and training settings.
  SINGLE remains primary; AVRG_NET evaluation remains enabled and unchanged.
- Evaluate every 30 active minutes; save resumable state every two active hours
  and at the final endpoint. Active time excludes policy extraction, AVRG_NET
  fitting, evaluation, persistence and uploads.

`source_manifest.json` pins the generations, sizes and checksums of all 20 input
objects: one canonical full checkpoint, environment lock, metadata file and
training summary per seed. The manifest itself is pinned by the launcher. The
metadata, summaries and environment locks were checked against the downloaded
72-hour results when freezing the manifest on 21 December 2026. The five full
checkpoint objects total 6,930,628,259 bytes; they are downloaded by the workers.

| Seed | Source iteration | Source active hours | Source nodes |
| --- | ---: | ---: | ---: |
| 1234 | 1385 | 72.056487 | 19,697,678 |
| 2025 | 1411 | 72.023499 | 19,907,623 |
| 31415 | 1410 | 72.047503 | 20,028,284 |
| 27182 | 1361 | 72.032769 | 19,321,141 |
| 16180 | 1443 | 72.010008 | 20,439,756 |

## Compute and storage

Use five `n2-standard-8` workers, one per seed, with 200 GB disks, in
**us-central1**. Each task has a **48-hour wall timeout** and no automatic retries.
This timeout covers only the new continuation, while the 96-hour learner target
includes both previous runs. The previous run suggests approximately 27–29 hours
of wall time for the additional active budget; availability and upload overhead
can change this estimate.

Results go to the regional **europe-west1** bucket:

`gs://praxis-citron-391817-leduc-poker-dream-results/drm47-author96h-praxis-20261221/seed_SEED/`

The bucket's location is verified again at preflight. Each worker atomically
claims its output prefix to prevent concurrent writers. The 72-hour source
objects are read-only inputs. New outputs retain the canonical 72-hour full
checkpoint and its `end_72h.pt` alias, then add the 96-hour endpoint. Metadata,
summary and manifest for the source are copied under `continuation_source/`.
Historical metric rows are restored from the checkpoint; old standalone policy
exports are not copied into the new prefix.

## Prepare, verify and launch

From the repository root:

```bash
DREAM_RUN_ID=drm47-author96h-praxis-20261221 \
  bash gcp/run_dream_steinberger_reference_96h.sh prepare
DREAM_RUN_ID=drm47-author96h-praxis-20261221 \
  bash gcp/run_dream_steinberger_reference_96h.sh preflight
```

Preparation is local. Preflight reads the completed source job, worker IAM
grants, storage region and all 20 generation-pinned input objects; it changes
no cloud permissions and submits no job. The specification and verification
report are saved under `outputs/drm47-author96h-praxis-20261221/`.

To submit the continuation (this starts paid compute):

```bash
DREAM_RUN_ID=drm47-author96h-praxis-20261221 \
  bash gcp/run_dream_steinberger_reference_96h.sh run
```

The resulting job is `drm47-author96h-praxis-20261221-train`. `run` repeats
preflight automatically. The worker executes the pinned original learner
revision; the generated specification embeds the input manifest and staging
logic, so launching does not depend on pushing this new launcher first.

```bash
DREAM_RUN_ID=drm47-author96h-praxis-20261221 \
  bash gcp/run_dream_steinberger_reference_96h.sh status
```

After a failed continuation has stopped, `resume` can continue its uploaded
checkpoints under the same output prefix with the same cumulative 96-hour
target. All five destination checkpoints must exist. If staging failed before
any checkpoint was uploaded, use a new run ID with `run` instead. Never launch
another writer while the previous job is active or being deleted.

## Planned analysis

The primary result is the paired change in SINGLE exploitability from each
recorded 72-hour source endpoint to its fixed 96-hour endpoint. Report endpoint
means and standard errors, the five paired changes and a paired 95% t interval.
Use the first complete iteration reaching the budget, not the best checkpoint.

Secondary results are the 84-hour measurement, 84-to-96-hour change, final
five-checkpoint mean, node efficiency, the AVRG_NET-minus-SINGLE gap and the
overall 36-to-96-hour trajectory. Use actual saved time and node coordinates;
the runner has no named `is_96h_endpoint` flag. Separate the budget endpoint
rows by `requested_training_hours`, since historical 36- and 72-hour rows also
have `is_training_budget_endpoint=true`.

Continued improvement would support longer training under this fixed
configuration. This adaptively chosen extension cannot establish eventual
convergence or provide an independent confirmation of the earlier results.
