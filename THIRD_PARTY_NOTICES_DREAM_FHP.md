# DREAM FHP reference experiment: provenance and adaptations

Experiment 48 (`experiments/fhp/dream_steinberger_reference_72h`) ports the
released DREAM FHP configuration and learner from Eric Steinberger's repository:

- Repository: https://github.com/EricSteinberger/DREAM
- Revision: `d2c5e31da09b26103051c58f5040399987668bbd`, including its bundled PokerRL.
- Entry point: `FHP_DREAM.py`; additional defaults: `HYPERS.py` and
  `DREAM_and_DeepCFR/TrainingProfile.py`.
- Paper: Steinberger, Lerer and Brown (2020), *DREAM: Deep Regret minimization
  with Advantage baselines and Model-free learning*, https://arxiv.org/abs/2006.10410.
- The experiment's `author_source_manifest.json` records the SHA-256 hashes
  of the relevant original source files.

The FHP networks retain the released card embeddings, residual layers, custom
normalization, legal-action dueling heads and scalar Adam equations. The port
reuses the validated DREAM Leduc network primitives, importance weighting and
learned-baseline traversal. It preserves twelve independent logical learners'
replay stores and averages their gradients before clipping and each central
optimizer step. The logical learners execute sequentially on one machine;
the experiment does not reproduce the author's original distributed hardware
or random-number stream ordering. Full checkpoints additionally preserve
state needed for continuation that the released serializer omitted.

The game remains the thesis's established OpenSpiel FHP variant, with a
100-chip raise size and three voluntary BET_RAISE actions on each street.
The original DREAM Flop3Holdem game uses 100/200-chip betting increments and
allows an additional flop BET_RAISE action. The port retains the author's
79-value public observation, including its unused extra flop history slots,
2000-chip virtual starting stack and 400-chip internal normalization.
These game adaptations are explicit; this is a configuration reference on
the thesis game, not a numerical replication of the paper's different game.

The released FHP experiment uses SINGLE evaluation: the complete archive of
historical regret networks, sampled once per player per hand with linear
iteration weights. The first archived member behaves as a uniform legal
policy in the author's sampled-action API; this experiment preserves that
convention. This differs from the exact-best-response API convention used by
the Leduc reference experiment. No average-policy network is trained here.

The compact replay, immutable archive chunks, recording schedule, checkpoint
runner, Batch conventions and duplicate-deal evaluator adapt this project's
existing FHP SD-CFR reference experiment (Experiment 11) in
`fhp-deep-cfr-experiments`. Its previous upstream SD-CFR architecture and
historical optimizer are not substituted for DREAM's newer implementation.
Rule-agent source attribution and local corrections are retained in the
vendored evaluator. Evaluation is head-to-head winnings in milli-big-blinds
per hand, not the paper's RL best-response estimate or global exploitability.

## License

DREAM and its bundled PokerRL are MIT licensed. The copyright and permission
notice below applies to their adapted portions; individual source modules
also retain notices.

Copyright (c) 2019--2020 Eric Steinberger

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
