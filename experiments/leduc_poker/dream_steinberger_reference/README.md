# Author-reference DREAM on OpenSpiel Leduc (Experiment 47)

The five-seed run completed its [36-to-72-hour continuation](continuation_72h/README.md).
A [72-to-96-hour continuation](continuation_96h/README.md) is now prepared,
using the completed 72-hour full checkpoints and the original learner revision.

This experiment ports the author DREAM learner to OpenSpiel's standard Leduc
game. It is separate from the existing DREAM-style experiments, including
Experiment 46. The source is Eric Steinberger's DREAM commit
`d2c5e31da09b26103051c58f5040399987668bbd`, including its bundled PokerRL fork:

- [Author Leduc experiment](https://github.com/EricSteinberger/DREAM/blob/d2c5e31da09b26103051c58f5040399987668bbd/Leduc_DREAM.py)
- [Author hyperparameters](https://github.com/EricSteinberger/DREAM/blob/d2c5e31da09b26103051c58f5040399987668bbd/HYPERS.py)
- [DREAM paper](https://arxiv.org/abs/2006.10410)

## Frozen study contract

The five seeds are `1234, 2025, 31415, 27182, 16180`, matching SD-CFR
Experiment 32. Every seed receives 36 active training hours. The author script
has no fixed iteration limit; this duration is a local comparison choice.
There is no hidden iteration cap. An explicit `--max-iterations` is a pilot
limit, and reaching it leaves the requested time budget incomplete.

The source recipe uses 900 traversals per player and outer iteration,
epsilon 0.5, width 64 author networks, 3,000 advantage updates per player
with batch size 2,048, and a two-million-row advantage reservoir per player.
The shared full-history baseline uses one 200,000-row circular replay and
1,000 updates with batch size 512 after both player updates. Adam uses
learning rate 0.001 and global gradient clipping at 1.0. Each advantage fit
starts from a fresh random network and optimizer. Baseline parameters and
optimizer persist. Two-million-row average-policy reservoirs are separate
for each player; each AVRG_NET evaluation freshly fits both networks for
4,000 updates with batch size 2,048.

The source skips a fit when its replay contains fewer rows than the configured
batch size. Early iterations can therefore complete fewer updates than these
budgets; the output records actual per-player advantage and shared baseline
gradient-step counters.

Both author-supported evaluation modes are recorded:

- **Primary, SINGLE:** exact one-based linear historical mixture with the
  correct own-reach weighting, retaining every fitted advantage network.
- **Secondary, AVRG_NET:** fresh author average networks and weighted-MSE
  fitting. The solver isolates fitting RNG from subsequent training.

The source first traversal uses uniform player policies and its independently
initialised sampling critic. The port retains that distinct initial sampling
critic. The author has inconsistent first-archive-policy handling across
evaluation APIs: its exact-best-response route uses the fitted first network,
while another helper treats index zero as uniform. This experiment consistently
uses the exact-best-response interpretation, retaining fitted networks with
weights 1 through T. This is an explicit evaluation consistency choice; it
does not alter training. The solver's exported fidelity metadata records
representation and numerical adaptations.

## Timing, evaluation and persistence

The active clock measures complete two-player training iterations: traversal,
advantage fitting, baseline fitting and historical-network capture. Exact
mixture reconstruction, fresh average-network fitting, exact evaluation,
checkpoint I/O and uploads have separate clocks and do not consume the
36-hour budget. The final iteration may overshoot the requested time.

Both policies are recorded at the first completed iteration, every 30 active
minutes, the first crossings of 100k, 250k, 500k, 1m, 2m, 5m, 10m and 15m
training nodes, and the final or pilot boundary. Full resumable checkpoints
are written every two active hours at the next complete iteration and at the
end. Multiple crossed thresholds share one actual completed-iteration policy.
This matches the SD-CFR recording schedule. Optional
`--evaluation-interval-iterations 20` adds the author's iteration evaluation
cadence; the production default avoids repeated extra historical evaluations.

Results contain native OpenSpiel NashConv, exploitability=NashConv/2 in
antes/game, and milliantes/game=1000*exploitability. Training rewards use the
author's scaling internally; reported game values use native OpenSpiel units.
`average_net_*` fields are secondary measurements; the unprefixed fields
refer to SINGLE. The measured extraction difference is
`average_net_minus_single_exploitability`, not a proof of policy equivalence.

Full checkpoint state includes replay, all retained history, model and
optimizer state where needed, RNG state, completed counters and run clocks.
Resume requires unchanged configuration, source hashes and numerical package
versions. A completed run can be extended to a larger cumulative active-hour
target. The old endpoint files remain available. Policy-table snapshots alone
cannot resume the learner.

## Local smoke and production commands

Run from the repository root using an environment with CPU PyTorch, NumPy,
SciPy and OpenSpiel:

```bash
python3 -m experiments.leduc_poker.dream_steinberger_reference.run train \
  --smoke --seed 1234 --output-dir /tmp/dream-exp47-smoke

python3 -m experiments.leduc_poker.dream_steinberger_reference.run train \
  --seed 1234 --training-hours 36 --output-dir outputs/dream47_seed1234

python3 -m experiments.leduc_poker.dream_steinberger_reference.run train \
  --seed 1234 --training-hours 36 --output-dir outputs/dream47_seed1234 --resume
```

The CLI defaults to all five seeds, run sequentially in isolated seed
directories. Cloud execution runs five separate tasks concurrently.
Smoke retains the author architecture but reduces collection, replay and
fitting budgets, and requests a very short active-time target.

## Cloud job generation and submission

Set `PROJECT_ID`, `REGION`, `BUCKET`, `SA_EMAIL`, `RUN_ID` and `REPO_REF`.
`REPO_REF` must be a full committed and pushed 40-character SHA. The shell
wrapper defaults to a dry run and prints the generated job path and actual
remote output prefix. These commands are provided for deliberate execution;
creating this experiment does not submit a job.

```bash
./gcp/run_dream_steinberger_reference.sh dry-run
SEEDS=1234 PARALLELISM=1 ./gcp/run_dream_steinberger_reference.sh smoke-cloud
./gcp/run_dream_steinberger_reference.sh run
./gcp/run_dream_steinberger_reference.sh status
./gcp/run_dream_steinberger_reference.sh resume
```

Use a distinct run ID for cloud smoke and production. Defaults are five
`n2-standard-8` VMs, 200 GB disks, one task per VM, one Torch thread and a
96-hour wall limit. Wall time can exceed 36 hours because both policy modes
are evaluated outside the active budget; no runtime guarantee is implied.
The job installs CPU-only Torch 2.8.0, NumPy 2.0.2, OpenSpiel 1.6.3 and SciPy
1.13.1, plus their small dependencies. It does not install the repository's
historical CUDA/Ray/notebook requirements. The pinned checkout is executed
directly, avoiding the legacy package's Python-3.9 restriction.

Each seed uploads to `gs://BUCKET/RUN_ID/seed_SEED/`. An atomic remote claim
refuses reuse of a fresh seed prefix. Completed full checkpoints are uploaded
synchronously every two active hours and on exit; temporary writes are
excluded. Artifacts upload first, and the authoritative `latest.pt` and its
marker upload last, preserving the previous recovery boundary if an earlier
upload fails. Resume restores the same remote prefix and the recorded dependency
lock. No automatic task retries race with the original learner. Progress
after the last uploaded complete checkpoint may need to be repeated. Resume
only after the previous task has stopped; the same seed prefix must have one
active writer.

## Artifacts and exact comparisons

The actual local output directory is printed. Important artifacts are:

- `experiment_metadata.json` and `analysis/training_summary.json`;
- `analysis/checkpoint_metrics.csv`, `analysis/iteration_metrics.csv`,
  `checkpoint_curves.csv`, `multiseed_curves.npz`;
- `policy_tables/` for SINGLE and `average_net_policy_tables/` for AVRG_NET;
- `checkpoints/latest.pt`, immutable endpoint checkpoint links and the
  final retained-history archive under `archives/`;
- `environment_requirements.txt` in cloud outputs.

Policy tables use the SD-CFR reference export format, supporting exact
crossplay without either learner or its replay in memory:

```bash
python3 -m experiments.leduc_poker.dream_steinberger_reference.run compare \
  --candidate path/to/dream_policy.json --opponent path/to/sdcfr_policy.json \
  --output outputs/dream_vs_sdcfr.json
```
