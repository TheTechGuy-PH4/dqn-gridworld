# Reserved final assessment — implementation protocol

## Inputs remain frozen

This implements the final phase already specified in docs/SEED_STUDY_PLAN.md and
configs/seed-study.json. Training source commit:
34ccde04c8055db091bd01cabab981a4d8380acc. The training index is
results/seed-study/331c7a4d84f2f033/index.json.

Use the ten preselected best-monitoring checkpoints from that index. Preserve
all five training seeds for each learner. No retraining, reselection, seed choice,
or hyperparameter change is performed in this phase. Newly calculated exact-model
audit results do not alter the selected checkpoints.

Reserve movement seeds 900000 through 904999, 5,000 fresh episodes for each frozen
selected policy, fixed start (2, 0), original stochastic dynamics, cap 200,
gamma 0.99. These were reserved before full training. The training and monitoring
runners did not simulate this set. The development tests for this package use
small explicit fixture seeds 10 through 12, not the real reserved set.

## Checkpoint and policy verification

The read-only training audit verifies the registered source/configuration hashes,
training-index artifact hashes, all 12,000 monitoring episode records, reward and
timeout accounting, histories, update counts, selection maximum/earliest ties,
checkpoint metadata and restoration, and all nine exported decision-state actions.

A development CPU audit of the uploaded checkpoint snapshot retained all actions
from the saved CUDA/NumPy policy exports; maximum action-value roundoff was about
1.19e-7. The desktop actual final entry point restores DQN checkpoints on the
registered CUDA device and tabular checkpoints on CPU. It validates their actions
against the saved policy exports before using a stationary action lookup.

A finite one-hot observation uniquely identifies a grid state, and these models
have no recurrent hidden state or stochastic greedy inference. The validated
lookup therefore executes the same deterministic greedy policy. Simulation uses
fresh environments and the reserved movement seeds. It does not benchmark neural
forward-pass latency or deployment hardware inference performance.

## Two distinct forms of evidence

1. Sampled reserved assessment: observed goal arrivals, negative-terminal arrivals,
   timeouts, collected/discounted reward, all-outcome steps, successful-route steps,
   and blocked moves for the 5,000 declared movement scenarios.
2. Exact-model expectations: outcomes calculated by summing the known stochastic
   model for the selected stationary policy, plus its stationary discounted value.
   These are not additional sampled episodes or new-layout generalization.

The model-derived planning reference optimizes discounted reward, not success
probability alone. A stationary value gap is the planning reference's expected
future discounted score from the start minus the learned policy's corresponding
score. It is not a distance, a success percentage, or the neural training loss.
Tiny negative gaps from numerical roundoff are retained raw and clipped only for
display; values exceeding numerical tolerance stop the audit.

All selected models achieved 30/30 monitoring goal arrivals, but the known-model
audit found expected goal rates from 96.33% to 98.63%. The monitoring set was
finite and reused for selection; it is not final reliability evidence.

## Once-only assessment records and resumption

The actual entry point first requires the reviewed assessment tools, their protocol,
the training index and all indexed training artifacts committed and unchanged.
It also requires the registered runtime/hardware. The input fingerprint binds
plan, training-index bytes, selected checkpoint hashes, evaluation code/protocol
and reserved assessment settings.

Results are stored under results/final-assessment/331c7a4d84f2f033/:

- One JSON report per selected model, including raw sampled episode outcomes,
  exact-model expectations, frozen checkpoint identity, and policy lookup actions.
- summary.json with every seed and algorithm means/sample standard deviations.
- assessment-index.json with the input fingerprint, per-report hashes, completion
  state and interruption records.

A repeated invocation verifies completed results and returns without simulating
the reserved scenarios again. An interrupted execution can reuse verified completed
policy reports and finish missing ones under the same fingerprint. An unindexed
or modified report stops execution for inspection instead of being overwritten.
A policy interrupted before a complete report was saved may restart its fixed
scenario list; there is no data-dependent choice of policies or seeds.

The original training run.json and metrics.json files remain byte-preserved. Their
final-assessment flag describes the training phase at creation. The separate final
assessment ledger records completion of this phase; no training artifact is
rewritten to update a historical flag.

## Interpretation

Report all five training seeds per learner. Mean and sample standard deviation
across those seeds describe variation of learned policies, not confidence intervals.
Shared movement seeds do not create independent data sets for each policy; identical
policies will produce identical outcomes under those same scenarios. Do not pool
all policy episodes as independent evidence of broad environment generalization.

Keep conditional successful-route length alongside all-outcome length and failure
rates. If a seed has no successes, its successful-route length is undefined; the
aggregate does not silently average only the remaining successful seeds.

The model is one small, known GridWorld. Conclusions do not establish unseen-grid,
robot-hardware or general deep-RL performance. Historical class plots without raw
logs/checkpoints cannot support a direct numerical original-versus-revised gain.

## Commands

After installation, verify the suite and dry-run:

```bash
CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python scripts/run_final_assessment.py --dry-run
```

Expected: 62 passing tests, ten listed frozen policies, no reserved scenarios
simulated. The dry-run uses a CPU checkpoint audit. Actual execution uses the
registered CUDA device for DQN extraction and requires committed evidence/tools:

```bash
PYTHONPATH=src python -u scripts/run_final_assessment.py
```

Do not edit the frozen selections or study settings after seeing the assessment.
A material implementation defect requires a documented protocol amendment rather
than silently replacing results.
