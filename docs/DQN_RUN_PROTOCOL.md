# Corrected DQN training and checkpoint protocol

## Scope

This revision integrates the corrected task/evaluation foundation with a PyTorch
plain-DQN agent, replay buffer, JSON configuration, training runner, and explicit
checkpoint evaluator. It preserves the original 12 -> 64 -> 64 -> 4 MLP with ReLU
hidden layers and 5,252 parameters. It does not implement Double DQN, dueling DQN,
prioritized replay, a recurrent network, or a Transformer.

A development parity diagnostic, using the same initialization seed and runtime,
matched every original/revised online-network parameter and all 12 one-hot input
outputs exactly. This confirms the supplied architecture and initialization
procedure under that runtime, not recovery of historical trained weights.

## What changes from the original code

| Area | Original | Corrected runner |
|---|---|---|
| Training/evaluation state | Same environment; cached observation can become stale | Separate environments; observation and RNG checks at each monitoring boundary |
| Randomness | Global NumPy sampling and fixed environment seed 0 | Separate PCG64 streams derived from a logged root seed; scoped CPU initialization seed |
| Greedy action | Uses global random draw even at epsilon zero | Pure argmax, earliest-action tie break; no exploration draw |
| Replay episode flags | Only done | Genuine terminal and time-limit truncation recorded separately |
| Terminal learning target | No bootstrap at genuine terminal | Preserved |
| Time-limit learning target | Bootstrap retained | Preserved, now explicit and tested; arrival observation stored before reset |
| Saved model | None | Best monitoring and last-step checkpoints; restoration verified |
| Evaluation entry point | Fresh untrained network | Requires a specified checkpoint and checks its configuration |
| Model selection | No persisted checkpoint selection | Highest monitoring discounted reward; earliest tie |
| Persistence | PNGs and in-memory logs | Resolved config, source hashes, package inventory, episode records, losses, monitoring outcomes, policies and checkpoints |
| Device selection | Automatic CUDA if available | Explicit CPU default; CUDA override recorded; unavailable CUDA is an error |

The seed derivation, RNG algorithm, isolated monitoring, and device default are
recorded changes. An equal root seed does not recreate the historical random
trajectory. Corrections have not been separated through controlled ablations.

## Learning objective and episode limits

DQN estimates stationary discounted action values for the stochastic grid.
The target is observed reward plus gamma times the target network's largest
next-state value, except for genuine terminal arrivals. Discount is 0.99 by default.
The 200-step cap limits data-collection episodes, not the definition of a terminal
state in this stationary objective. Time-limit transitions retain their next-state
bootstrap, and the true arrival observation is saved before resetting the simulator.
A finite-horizon reference with time remaining as a state feature would be a
separate task; any exact planning baseline must match the declared objective.

Replay samples uniformly with replacement, preserving the original sampling
strategy. One optimizer update is attempted per environment step after warmup
and once replay holds a full batch. Default update begins at step 201. Target
parameters synchronize every 200 environment steps. Loss remains squared error
between the predicted action value and the bootstrapped target. Learning rate,
40,000-step budget, network widths, replay size, and exploration schedule match
the original default configuration.

CPU is an explicit starting configuration for this small network. This is a
recorded implementation choice, not a claim that CPU has been benchmarked faster.
The first desktop CUDA smoke check verifies the optional GPU execution path.
Choose and record the full-study device before executing repeated experiments.

## Monitoring and model selection

The same 30 monitoring movement seeds (100000 through 100029) are used at each
full-run monitoring checkpoint. Fresh environments prevent those assessments
from advancing training RNGs or changing its live state. Different policies can
visit different states and therefore do not necessarily experience identical
trajectories despite sharing movement seeds.

Select the checkpoint with the largest monitoring mean discounted episode reward;
keep the earliest checkpoint on an exact tie. This aligns selection with the
stationary discounted training objective. Goal rate, negative-terminal rate,
timeout rate, undiscounted reward and route lengths remain separately reported.
A successful route with fewer steps does not itself establish greater reliability.
Monitoring results are used for selection and are not final independent assessment.

The runner evaluates again after reloading best.pt and verifies exact equality
with its saved monitoring report. This is a restoration check on the same scenarios,
not a new independent experiment. last.pt is retained separately. A completed run
exports actions and action values for all nine decision states.

## Outputs per run

- run.json: source commit, pre-run dirty status, source hashes, stream seeds,
  versions, device, timing, selection, restoration verification and completion/failure.
- config.json: all resolved settings, including smoke/device overrides.
- packages.txt: runtime package freeze.
- loss.csv: every optimizer update with environment step and exploration level.
- training-episodes.csv: completed training episodes, lengths, rewards and outcomes.
  A partial episode at the final budget is not mislabeled as a timeout; its
  remaining length is recorded in run.json.
- monitoring-evaluations.json: each monitoring checkpoint and raw episode outcomes.
- best.pt and last.pt: network, target, optimizer and primitive metadata.
- best-monitoring-evaluation.json, best-policy.json and metrics.json.

Checkpoints support trained-policy inference and retain optimizer state for audit.
Exact interrupted-training resume is not implemented: replay contents, live
trajectory and all runtime RNG states are not serialized for continuation.
A failed run retains its failure record; progress histories are flushed at
monitoring boundaries. Data since the last boundary may not survive a failure.

## Verification and smoke check

```bash
CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=src python -m unittest discover -s tests -v
python -m compileall -q src scripts tests
PYTHONPATH=src python -m dqn_gridworld.train --config configs/dqn.json --smoke --device cuda
```

Expected: 35 passing tests with PyTorch installed. During development, all passed
on CPU, and a CLI smoke check completed with 256 transitions and 224 updates.
Development versions/device are recorded in DQN_DEVELOPMENT_VALIDATION.json.
Desktop CUDA training verification is pending. The smoke configuration changes
batch size, warmup, evaluation budget, cap and schedules to exercise the pipeline;
its scores do not establish full-training performance or hyperparameter quality.

Capture a source commit before interpreting experiments. The run records dirty
status and source hashes so diagnostic runs on uncommitted code remain traceable.
No full experiment is required at this installation step.

## Explicit saved-policy diagnostic

The evaluator requires a checkpoint; substitute an actual run folder:

```bash
PYTHONPATH=src python -m dqn_gridworld.evaluate_checkpoint \
  --checkpoint results/dqn/RUN_ID/best.pt \
  --device cpu --episodes 30 --seed-start 100000 \
  --output results/dqn/RUN_ID/checkpoint-diagnostic.json
```

This is explicitly labeled diagnostic, not the final study assessment. For a
smoke checkpoint, its saved cap is smaller than the full-run cap; the evaluator
uses the checkpoint's settings. Output files cannot silently overwrite a previous
assessment. Cross-device inference is recorded and may differ numerically.

## Next research stages

Implement random-policy, tabular-learning and a matching exact-planning reference.
Freeze the repeated-seed plan, study device, tuning rules and final movement-seed
set before full comparisons. Reserve the final set from tuning and checkpoint
selection. Evaluate all declared selected models according to that frozen plan;
do not choose a favorable seed from final assessment. Then create project-facing
results, figures and the MotherLand IEEE paper from the saved numerical evidence.
