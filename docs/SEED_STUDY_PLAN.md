# Fixed five-seed navigation study — version 1

Prepared: 2026-12-28 (America/Phoenix), after audit and pipeline smoke checks,
before full revised comparative training results were observed. The reviewed
plan becomes registered through its Git commit; the execution runner requires
that commit and unchanged frozen files. This is an internal experiment protocol,
not a claim of external preregistration.

## Research question

On the fixed stochastic 3 by 4 GridWorld, how reliably and efficiently do DQN and
tabular Q-learning reach the rewarding terminal after the same number of sampled
environment transitions? How close are their learned stationary policies to the
known-model discounted-reward planning reference?

The project originated as Phillip Hogan's self-written assignment for
Reinforcement Learning in Robotics. Historical plots informed the audit, and
short revised smoke outputs were inspected during debugging. That prior inspection
is disclosed. The full revised training outcomes were not used to choose this
plan's seeds or hyperparameters.

## Fixed task and settings

- Same grid, wall, start (2, 0), positive terminal (0, 3), negative terminal (1, 3).
- Movement probabilities: intended 0.8, relative-left 0.1, relative-right 0.1.
- Nonterminal transition cost -0.04; terminal arrival +1/-1 without extra cost.
- Observations: 12-entry one-hot vector; nine nonterminal decision states.
- Stationary discounted-reward objective with gamma 0.99. Time caps truncate;
  they do not turn nonterminal arrival states into terminal learning targets.
- 40,000 training transitions per learner per seed. No early stopping.
- Exploration: 1.0 to 0.05 over 30,000 transitions, then 0.05.
- Training and monitoring episode cap: 200 steps.
- DQN: original 12 -> 64 -> 64 -> 4 architecture, 5,252 parameters, Adam 0.0003,
  batch 64, replay 50,000, 200 warmup steps, target sync every 200 steps,
  39,800 updates. Float32, deterministic algorithms requested, one CPU thread,
  CUDA on NVIDIA GeForce RTX 4080 SUPER.
- Tabular: zero-initialized float64 table, alpha 0.1, direct online updates,
  40,000 updates, CPU. This is a standard reference, not an isolated comparison
  of neural approximation alone: optimizer, precision, replay and update count differ.
- Environment-step budgets match. Wall-clock time, updates and compute do not.
- Runtime: Python 3.12.3; torch 2.14.1+cu126; NumPy 2.6.0; Matplotlib 3.11.2.
- DQN study configurations explicitly choose CUDA, overriding the base config's
  CPU default. This choice follows successful GPU verification and smoke checks;
  no comparative full-run performance or device benchmark informed it.

## Seeds and execution

Five training seeds: 7, 21, 42, 84, 2026. For each seed, run DQN then tabular
learning, sequentially. Both learners use the documented root-to-stream seed
derivation. DQN also has private replay and initialization streams. Equal root
seeds do not make the learned trajectories identical.

Do not select the best training seed as the algorithm result. Preserve all five,
including weaker results. Stop for failed/running/ambiguous matching runs and
record a protocol deviation before deciding how to proceed. Automatic retry or
silent exclusion is not permitted by this runner.

## Monitoring and selection

Every 1,000 training steps, evaluate 30 episodes using movement seeds 100000
through 100029, fresh evaluation environments, and greedy actions. Select the
checkpoint with maximum monitoring mean discounted episode reward; retain the
earliest checkpoint on an exact tie. Select independently within each training
run. Preserve the last checkpoint too, but do not choose between it and the
selected checkpoint using final performance.

Monitoring is used for selection. Its results are not independent final evidence.
Using the same movement seeds across policies does not force identical visited
states or identical outcome sequences. Goal rate is reported separately from
reward because a discounted-reward policy can trade arrival risk against route cost.

## Reserved final assessment — not executed by the study runner

Movement seeds 900000 through 904999: 5,000 episodes per selected policy, cap 200,
original fixed start and stochastic dynamics. This set does not overlap monitoring.
Use only the ten declared selected checkpoints. Do not tune, change selection,
choose a favorable seed, or retrain in response to final outcomes. A material bug
requires a documented protocol amendment and new version rather than silent replacement.

The final evaluator will be implemented/audited after training. These seed IDs
are reserved now; the training runner does not call that evaluator or generate
final outcomes. Prior known-model reference calculations used zero sampled episodes.

Since the learned policies are stationary on a finite, fully observed grid, a
verified lookup table exported from each selected checkpoint can reproduce its
greedy actions for sampled final assessment. Before using such a table, verify
all nine decision-state actions against the restored checkpoint. Record extraction
precision/device. This speeds assessment without turning it into a new policy.

Also evaluate each frozen learned policy using the exact known transition model:
report finite-cap expected navigation metrics and stationary discounted value.
These are model-derived expectations, not additional sampled episodes or new-grid
generalization. Compare the stationary value with the numerically solved planning
reference; quantify numerical tolerance. The planning reference is not an upper
bound on goal-arrival probability alone and has access to the full model.

## Outcomes and interpretation

Report goal-arrival rate, negative-terminal rate, timeout rate, mean collected
reward, discounted reward, all-outcome episode lengths, successful-episode lengths,
and blocked moves. Include unsuccessful episodes when reporting route efficiency.
A null successful length means no episode reached the goal.

Summarize each learner across the five training seeds with mean and sample standard
deviation; show every seed. These describe training variation and are not confidence
intervals. Keep sampled-final estimates and exact-model expectations distinct.
Known-model uniform-random and planning references are single fixed policies;
do not manufacture five independent training replicates for them.

Present monitoring curves as learning/selection diagnostics. Compare training loss
and tabular TD error only with their definitions stated; neither measures the
percentage of successful navigation. Do not rank algorithms by their loss scales.

Results concern one small fixed environment and initial state. They do not establish
new-layout, sim-to-real, robotics hardware or broad deep-RL generalization. Model
capacity, exploration, replay and optimizer changes are not separately controlled
ablations in this initial study.

## Provenance and execution safeguards

configs/seed-study.json freezes the source, ten full-run configurations, protocol
and runner by SHA-256. Actual execution also requires those exact files committed
in Git and the declared runtime/hardware. Each training run stores its own commit,
source hashes, resolved configuration, seeds, dependencies and device.

The runner saves an index under results/seed-study/<plan-hash-prefix>/index.json,
recording selected run paths and hashes of their checkpoints, histories and metrics.
It can reuse indexed completed runs and recover a completed active job after an
interruption. It rejects unregistered pre-existing full runs, duplicates, changed
artifacts and failed/running matches instead of choosing a favorable result.
All known completed entries remain in the index during resumption.

Raw outputs from preceding jobs can make Git status dirty. This is recorded;
frozen numerical files must still match their committed hashes. No code or
configuration is changed automatically during the study.

## Prior evidence

- DQN CUDA smoke: results/dqn/20261229T042754Z-smoke-a8e453e9; source 6eab64a.
- Known-model references: results/references/20261229T050302Z-exact-model-e79feb0d;
  source dd99fe1, zero sampled episodes.
- Tabular smoke: results/tabular/20261229T050320Z-smoke-f74c0796; source dd99fe1,
  256 transitions/updates, selected step 256. Diagnostic only.

Capture these records in Git with the protocol. The reference command reported
35.42% expected goal arrivals under uniform random movement and 98.63% for the
chosen discounted planning policy; those are known-model expectations, not learned
policy scores. The four-episode smoke outputs are not used to rank the learners.
