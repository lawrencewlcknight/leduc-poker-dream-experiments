# Experiment 48: author-reference DREAM on thesis FHP

This experiment transfers the learning recipe in Steinberger's released
`FHP_DREAM.py` to the same OpenSpiel flop Hold'em game used by the thesis's
Deep CFR, SD-CFR and UCV-ESCHER experiments. **Five independent seeds — 1234,
2025, 31415, 27182 and 16180 — each receive 72 cumulative active training hours.**
The stopping budget and seed cohort match the new FHP comparison experiments.
There is no production iteration limit.

The implementation follows the MIT-licensed
[DREAM release at d2c5e31](https://github.com/EricSteinberger/DREAM/tree/d2c5e31da09b26103051c58f5040399987668bbd),
including its bundled PokerRL. `author_source_manifest.json` pins the original
files; the repository's DREAM third-party notices retain attribution and the
license. The OpenSpiel port reuses the validated Leduc DREAM estimator and
native network components, plus the SD-CFR FHP replay, archive, evaluation and
recovery structure. It does not substitute the repository's earlier DREAM
learner.

## Frozen learning specification

| Component | Setting |
| --- | --- |
| Logical learner actors | 12 independent replay and random-stream shards |
| Outcome-sampling traversal | 4,166 traversals per actor and player per outer iteration; 49,992 per player |
| Exploration | Epsilon 0.5 on the traverser's decisions; the opponent follows its policy |
| Regret fitting | Fresh network and Adam for each player; 4,000 central updates; 833 samples per eligible actor |
| Full regret minibatch | 12 × 833 = 9,996 records when every actor has enough replay |
| Regret replay | 3,333,333 records per actor and player; 39,999,996 per player |
| Critic fitting | Persistent central critic and Adam; 2,000 central updates after both player updates |
| Critic replay/minibatch | Circular capacity 200,000 per actor; 170 samples per actor, 2,040 per full update |
| Networks | Native 64-wide learned card embeddings and merge layers, 192-wide card branch, residual layers, native normalization and legal-action dueling heads |
| Optimizer | Scalar Adam, learning rate 0.001; globally averaged actor gradients clipped once to norm 1 |
| Reported strategy | Native `SINGLE` historical-network trajectory mixture, linearly weighted by iteration |
| Fitted average policy | Disabled, as in the released FHP script |

The slightly smaller totals reflect the source's integer truncation of budgets
across 12 actors. The **2,000 critic updates** are the explicit override in
`FHP_DREAM.py`, rather than the unused 1,000-update constant in `HYPERS.py`.
Critic targets use the next-state policy recorded during traversal. Importance
weights, the last-accepted replay-weight normalizer, reservoir admission, and
actor eligibility for gradient reduction follow the released implementation.
Initially each sampling actor retains its independently initialized critic;
the shared trained critic is broadcast after the first critic fit.

One outer iteration collects and fits player 0, then player 1, archives each
updated regret network, and fits the shared critic. The first iteration uses
uniform sampling policies. Twelve logical actors execute sequentially in this
portable CPU implementation, with eight Torch threads for fitting. Their
buffers, RNG streams and equal gradient contributions remain distinct; they are
not pooled or replaced with twelve independent optimizer steps. Physical
execution therefore differs from the author's distributed run.

The complete historical policy is retained. At each hand's start, evaluation
selects one archive member for each player with linear iteration weights and
keeps it for the whole hand. The source FHP sampled-action convention treats the
first member as uniform legal play; its fitted weights are nevertheless stored.
No averaging of network logits, per-action member resampling, or archive thinning
is used.

## Deliberate game adaptation

```text
universal_poker(betting=limit, numPlayers=2, numRounds=2,
  numSuits=4, numRanks=13, numHoleCards=2, numBoardCards="0 3",
  blind="50 100", raiseSize="100 100", maxRaises="3 3", firstPlayer="1 2")
```

This is the thesis's two-round, three-card-flop game, with no turn or river. One
big blind is 100 chips. The released DREAM script also uses a three-card flop,
`Flop3Holdem`; the important rule differences are its 200-chip flop increment
and opening flop bet plus three further raises. The thesis game retains
100-chip increments in both rounds and three total betting increases on the
flop. The native adapter's cap counters are consequently 4/3 rather than 4/4:
the preflop counter already includes the big blind. The canonical thesis game
remains unchanged, allowing direct play against existing checkpoints.

The native observation structure is retained: 79 public entries, the actor's
own private-card index for its regret network, and both private-card indices
only for the privileged critic. Public cards and betting history are encoded
without engineered hand-strength features. The source's virtual 2,000-chip
stack and 400-chip learning divisor are retained as encoding/learning scales;
reported winnings are converted using the actual 100-chip big blind. This is
an author-configuration transfer to the thesis game, not a reproduction of the
source game's numerical performance curve.

## Recording, evaluation and continuation

The active clock includes traversal, regret fitting, **critic fitting**, and
archive capture. Evaluation, full-checkpoint writes, policy-manifest writes and
cloud uploads are timed separately. Training stops only after a complete outer
iteration, so the 72-hour budget and recording schedules are crossing thresholds.
Actual time, node and iteration coordinates are retained; several thresholds
crossed by one iteration identify one policy, not independent observations.

- Policy prefixes: first complete iteration, every 30 active minutes, node
  milestones 0.1/0.25/0.5/1/2/5/10/15 million, and the final boundary.
- Ordinary monitor: 1,000 duplicate deal pairs per opponent against the five
  established rule agents plus uniform legal play and always-check/call.
- At 24, 48 and 72 active hours: 10,000 duplicate pairs against each rule agent;
  the two diagnostic opponents keep the ordinary monitor budget.
- Recovery: initial state, the first complete boundary at least two active hours
  after the last full save, and the final boundary. The latest full checkpoint
  is replaced atomically, with immutable endpoint aliases.

A duplicate pair is the same deal played in both seats. Evaluation uses base
seed 928371 and opponent stride 1,000,003, independently of training randomness.
The vendored rule agents and their loose-aggressive threshold correction are
identical to the Deep CFR/SD-CFR FHP monitor. Winnings are in mbb/hand with
pair-based Student-t 95% intervals. These intervals measure finite-match
uncertainty, not exploitability or uncertainty across independent training runs.
Across-run analysis must use the five training seeds as replication units.

Every full checkpoint retains all regret and critic replay shards, persistent
critic optimizer, model and actor RNGs, counters, clocks and recording schedule.
**The shared `archive/` directory is required alongside `checkpoints/latest.pt`.**
Float32 archive chunks are immutable; small checksummed policy manifests select
a historical prefix without copying the complete history at every checkpoint.
Policy loaders expose a normal OpenSpiel policy interface for subsequent,
separately budgeted comparisons with other algorithms.

`analysis/checkpoint_metrics.{json,csv}`, `checkpoint_curves.csv`,
`multiseed_curves.npz`, `analysis/iteration_metrics.csv`, per-checkpoint match
JSON, `seed_summary.csv` and `analysis/training_summary.json` provide the analysis
records. They include archive/checkpoint size, peak RSS, saving/evaluation time
and source/environment provenance. The durable wall ledger stops at the last
saved checkpoint boundary; it cannot reconstruct unrecorded work from a failed
session. The node count includes chance, decision and terminal training visits,
excluding evaluation.

## Local use

Use Python 3.10–3.12 from the repository root. The experiment's own
`requirements.txt` specifies the CPU runtime shared with the FHP comparators;
it avoids changing the legacy Leduc repository requirements or package metadata.
Run directly from the checkout rather than installing its legacy editable package.

```bash
python3 -m pip install -r experiments/fhp/dream_steinberger_reference_72h/requirements.txt

python3 -m experiments.fhp.dream_steinberger_reference_72h.run train \
  --output-dir outputs/dream_fhp_exp48_smoke --seed 1234 --smoke

python3 -m experiments.fhp.dream_steinberger_reference_72h.run train \
  --output-dir outputs/dream_fhp_exp48_pilot --seed 1234 --full-recipe-pilot

python3 -m experiments.fhp.dream_steinberger_reference_72h.run train \
  --output-dir outputs/dream_fhp_exp48_seed_1234 --seed 1234 --training-hours 72

python3 -m experiments.fhp.dream_steinberger_reference_72h.run train \
  --output-dir outputs/dream_fhp_exp48_seed_1234 --seed 1234 --training-hours 72 --resume
```

Smoke retains all 12 actors and production network shapes but reduces work and
replay capacities; it is an integration check. The full-recipe pilot runs one
complete production iteration with unchanged learning settings. Its status is
`iteration_limit_reached`, not completion of the study. Inspect its runtime,
peak memory, replay growth, checkpoint write and evaluation cost before the long
run. Initial replay occupancy alone cannot establish eventual full-buffer usage.

An interrupted run resumes to the same cumulative 72-hour target. An explicitly
extended run can continue to a higher target using the same command with
`--resume`. Seed, configuration, source hashes and numerical/Python versions
must match. Smoke cannot resume as production. CPU execution is the validated
mode.

## Google Cloud Batch

`gcp/dream_steinberger_fhp_72h_batch.py` generates JSON without launching a job.
The launcher defaults to project **`praxis-citron-391817`** and compute region
**`us-central1`**. The generated Batch allocation policy explicitly restricts VM
placement to that region. Workers use
`leduc-dream-runner@praxis-citron-391817.iam.gserviceaccount.com` and write to
`gs://praxis-citron-391817-leduc-poker-dream-results`.
The existing bucket is located in `europe-west1`; the region setting controls
compute placement, not the bucket's storage location.

Training defaults to five parallel tasks, one on-demand **n2-custom-8-16384** per seed:
eight vCPUs, 16 GiB RAM (15,000 MiB requested), a 200 GB balanced boot disk and
eight Torch threads, with no GPU. The full cohort therefore allocates 40 vCPUs,
80 GiB RAM and 1,000 GB of boot disks. Each seed targets 72 active training hours.

Full-capacity compact replay totals 2,001,599,808 bytes (1.86 GiB) across both
players and all twelve logical actors. Actors execute sequentially, fitting uses minibatches, and the
historical-policy reader memory-maps at most four archive chunks at a time.
These bounds make 16 GiB a reasonable allocation, but replay storage is not total
process memory: models, optimizers, caches, checkpoint serialization/restoration,
and evaluation add overhead. Peak memory has not yet been measured in a full
production run. Validate full-buffer fitting, checkpoint saving/restoration and
evaluation as well as the full-recipe pilot before treating this as an empirically
validated limit; a short pilot alone does not establish eventual peak memory.

The [Batch Debian 12 image family](https://docs.cloud.google.com/batch/docs/view-os-images) is explicit, retaining
the Python 3.11 operating-system series; exact Python and package versions are
recorded and checked on resume. The wall-time ceiling is 168 hours, not a runtime estimate.
Automatic retries are disabled. Smoke and pilot modes default to one seed,
1234, with two-hour and 24-hour wall ceilings respectively.

```bash
python3 gcp/dream_steinberger_fhp_72h_batch.py \
  --kind smoke --repo-ref FULL_PUSHED_40_CHARACTER_COMMIT_SHA \
  --run-id dream-fhp-exp48-smoke-UNIQUE --output /tmp/dream_fhp_exp48_smoke.json

python3 gcp/dream_steinberger_fhp_72h_batch.py \
  --kind pilot --repo-ref FULL_PUSHED_40_CHARACTER_COMMIT_SHA \
  --run-id dream-fhp-exp48-pilot-UNIQUE --output /tmp/dream_fhp_exp48_pilot.json

python3 gcp/dream_steinberger_fhp_72h_batch.py \
  --repo-ref FULL_PUSHED_40_CHARACTER_COMMIT_SHA \
  --run-id dream-fhp-exp48-72h-UNIQUE --output /tmp/dream_fhp_exp48_train.json
```

A GCS source archive with a full SHA256 may replace `--repo-ref`; digest and
safe extraction checks run before use. The existing DREAM results bucket and
service account are configurable. Fresh jobs atomically claim each run/seed
prefix to avoid accidental overwrites. Uploads are synchronous; archive
dependencies publish before recovery pointers, including on exit. Temporary
files are excluded and upload failures return nonzero.

The shell launcher `gcp/run_dream_steinberger_fhp_72h.sh` defaults to `dry-run`.
Set `RUN_ID` and `REPO_REF` (or `SOURCE_ARCHIVE_URI` and `SOURCE_ARCHIVE_SHA256`).
`PROJECT_ID`, `REGION`, `BUCKET` and `SA_EMAIL` may override the Praxis defaults;
the same `REGION` is used for both Batch submission and VM placement. The Python
builder also accepts `--region` when used directly; its JSON does not select the
submission project, so direct `gcloud batch jobs submit` calls must pass
`--project praxis-citron-391817 --location us-central1`.
Explicit `run`, `smoke-cloud` and `pilot-cloud` actions submit jobs.
For a reviewable pilot specification use `KIND=pilot` with `dry-run`. Seed and
parallelism overrides are optional; smoke/pilot keep the one-seed default.

```bash
export PROJECT_ID="praxis-citron-391817"
export REGION="us-central1"
export BUCKET="gs://praxis-citron-391817-leduc-poker-dream-results"
export SA_EMAIL="leduc-dream-runner@praxis-citron-391817.iam.gserviceaccount.com"
export REPO_REF="FULL_PUSHED_40_CHARACTER_COMMIT_SHA"
unset SOURCE_ARCHIVE_URI SOURCE_ARCHIVE_SHA256 MAX_ITERATIONS MAX_WALL_HOURS JOB_ID JOB_JSON

# One seed, one full production iteration on the same 16 GiB VM.
export RUN_ID="dream-fhp-exp48-pilot-$(date -u '+%Y%m%d-%H%M%S')"
SEEDS=1234 PARALLELISM=1 KIND=pilot bash gcp/run_dream_steinberger_fhp_72h.sh dry-run
SEEDS=1234 PARALLELISM=1 bash gcp/run_dream_steinberger_fhp_72h.sh pilot-cloud
bash gcp/run_dream_steinberger_fhp_72h.sh status
```

After reviewing the pilot, use a fresh prefix for the five-seed 72-hour study:

```bash
export RUN_ID="dream-fhp-exp48-72h-$(date -u '+%Y%m%d-%H%M%S')"
export KIND=train TRAINING_HOURS=72 SEEDS=1234,2025,31415,27182,16180 PARALLELISM=5
bash gcp/run_dream_steinberger_fhp_72h.sh dry-run
bash gcp/run_dream_steinberger_fhp_72h.sh run
bash gcp/run_dream_steinberger_fhp_72h.sh status
```

For cloud recovery, keep run ID, source and bucket unchanged, select only the
interrupted seeds with `SEEDS`, and use `resume` with a new `JOB_ID`. The wrapper
restores both checkpoint and archive and installs the recorded package versions.
No jobs are submitted by the Python builder or by the launcher's default action.

Validation command:

```bash
python3 -m pytest tests/test_steinberger_dream_fhp_*.py
```

## Implementation checks

The implementation was checked locally with Python 3.12.2, Torch 2.7.0,
NumPy 1.26.4, OpenSpiel 1.6.3 and SciPy 1.15.3. All 65 targeted tests passed, including
164 parametrized subtests. The native checks used the pinned DREAM checkout:

- Native network initialization, outputs and parameter gradients matched.
- Actor/critic observations, legal actions and payoffs matched across all
  64 public decision histories using four representative card deals.
- The released sampler and port produced identical regret targets in 144
  controlled trajectories spanning both players, different policies and
  exploration choices, including zero target-policy reach.
- Checkpoint restoration reproduced networks, replay, critic Adam, RNG state
  and archive contents; runner tests exercised interrupted continuation,
  recording thresholds, source/config rejection and evaluation RNG isolation.
- A synthetic production-sized fitting check exercised all 12 contributors,
  833 regret samples and 170 critic samples per actor. Compact replay at full
  configured capacity occupies 2,001,599,808 array bytes before model,
  optimizer, temporary batch and archive overhead.
- Batch generation, shell syntax and a launcher dry run passed. They submitted
  no cloud jobs. The full 72-hour runs and the full-recipe cloud timing pilot
  have not been executed as part of implementation validation.

To repeat checks against the original code, clone the pinned DREAM revision
and set `STEINBERGER_DREAM_ROOT` to that checkout before running the test suite.
Without that variable, tests requiring the external native checkout are skipped.
