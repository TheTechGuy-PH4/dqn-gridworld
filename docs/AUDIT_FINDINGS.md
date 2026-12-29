# Original DQN GridWorld audit

Audit date: 2026-12-28 (America/Phoenix).
Working title: Stochastic GridWorld Navigation with Deep Q-Learning.
Provisional repository slug: dqn-gridworld.

## Evidence and scope

The supplied ZIP contains 26 original files: 11 Python files, 12 PNG plots,
a README, requirements.txt, and VS Code launch configuration. All 26 files
matched the supplied SHA-256 manifest and byte counts. No trained checkpoints,
raw run logs, numerical sweep exports, reports, notebooks, or historical package
freeze were included. Absence from this archive does not establish that they
never existed elsewhere. The original plots are historical image evidence;
exact underlying measurements and their provenance remain unverified.

This audit read all text source files and inspected selected return/loss plots.
It exercised the original environment and extracted original evaluation method
without installing PyTorch or training a model. Historical curves were not
reproduced, and no revised model performance has been measured.

## Verified implementation

- Framework: PyTorch; conventional DQN with a replay buffer and synchronized
  target network. This is neither Double DQN nor a dueling network.
- Task: fully observed navigation in a fixed 3 by 4 grid, one blocked cell,
  a positive terminal at (0, 3), negative terminal at (1, 3), start (2, 0).
- Observation: 12-entry one-hot cell vector; the blocked-cell slot exists but
  should not be visited. There are nine nonterminal navigable decision states.
- Actions: up, right, down, left. Intended action probability 0.8, relative
  left/right slips 0.1 each. Invalid movement stays in place.
- Reward: +1 or -1 on entering a terminal; -0.04 on nonterminal transitions,
  including blocked moves. Terminal arrival does not also incur the step cost.
- Default network: 12 -> 64 -> 64 -> 4, ReLU hidden layers, 5,252 parameters.
- Defaults: 40,000 environment steps; Adam learning rate 0.0003; discount 0.99;
  batch 64; replay capacity 50,000; 200 warmup steps; target sync every 200 steps.
- Exploration decreases from 1.0 to 0.05 over 30,000 steps. Episodes capped at
  200 steps. Evaluation every 1,000 training steps, 30 episodes, greedy actions.
- Configured seed is 7. Gridworld3x4 separately hardcodes its RNG seed to 0.
- Six historical sweep families: batch size, exploration decay, discount,
  hidden-layer widths, learning rate, and training-step budget.

## Findings requiring correction or explicit documentation

### A01: evaluation changes the live training environment (critical)

Trainer.evaluate_greedy resets and steps self.env. Trainer.run retains its
pre-evaluation obs and episode_steps after that call. The next training action
can therefore use an observation for one cell while stepping from a different
cell; if evaluation ends at a terminal, the next stored transition may also be
invalid for the retained observation. Replay can be contaminated at evaluation
boundaries. This affects interpretation of the original sweeps.

A diagnostic using the original method, deterministic movements and a fixed-UP
policy started with cached observation (2, 0), then left the environment at
(0, 0) while the cached observation still represented (2, 0). No model training
was needed to demonstrate the state mismatch. This diagnostic does not measure
its numerical impact on the historical plots.

### A02: standalone evaluation uses an untrained network (critical)

src/evaluate.py constructs a new DQNAgent and never loads a checkpoint.
The training runner does not save one. Its printed 'learned' policy and the
README's 'optimal-path rollout' description are therefore unsupported.
A revised evaluator must require a specified saved checkpoint and configuration.

### A03: declared evaluation controls are unused (high)

use_eval_env and eval_slip_probs are never used by the training evaluator.
Despite the declared deterministic evaluation setting, the supplied training
code evaluates on the same stochastic environment used for learning. Separate
stochastic task evaluation from any clearly labeled deterministic diagnostic.

### A04: insufficient persistent experimental evidence (high)

Training and sweep runners retain numeric logs only in memory and save PNGs.
They do not persist weights, full resolved configurations, episode outcomes,
source identity, run IDs, package versions, or per-evaluation returns. A plotted
score alone cannot establish a goal-reaching probability or reproduce a policy.
Exact historical commands and environment are unknown.

### A05: random streams are coupled (high)

The environment RNG is always RandomState(0), independently of Config.seed.
Evaluation advances that training environment RNG. Greedy agent.act calls also
consume the shared NumPy random stream even when eps=0, perturbing subsequent
exploration and replay sampling. Use explicit separate training, replay, action,
and evaluation RNG streams; log their seeds and determinism settings.

### A06: configuration serialization can silently omit important settings

Several Config attributes lack dataclass field annotations. dataclasses.asdict
omits hidden_sizes, slip_probs, eval_slip_probs, start_pos, wall_pos, and terminal
positions. Annotate and validate all experiment settings before relying on JSON
configuration capture. Grid dimensions, positions, actions and probabilities
also need validation in the revised environment.

### A07: tooling and reporting defects

- sweep.parse_pair uses Python eval for tuples; replace it with a safe parser.
- Trainer.save_curves(outdir) ignores its argument when calling plot_curves.
- VS Code uses file execution while the source uses package-relative imports;
  update launch configurations to module execution.
- README references plots not included in this archive and overstates policy
  evaluation. Historical source and documentation must remain byte-preserved.

### A08: historical comparisons do not establish a best configuration

Available PNGs show noisy single-curve-per-setting comparisons without recorded
independent seed repetitions or uncertainty. Longer training variants visibly
overlap over shared portions, which is consistent with a repeated trajectory;
exact equality cannot be established from images alone. Do not count those
prefixes as independent evidence. Changing discount changes the agent's future
reward objective as well as its learning behavior. Define the comparison question
and selection rule before conducting a revised sweep.

## Project-facing interpretation

The research question is whether DQN learns to reach the rewarding cell reliably
and efficiently despite unintended movements. Mean episode reward combines
positive arrivals, negative arrivals, and costs accumulated while moving or
getting stuck; it is not a percentage of successful episodes. For example, a
five-move successful episode receives +1 minus four nonterminal costs, or 0.84.
That example describes reward accounting, not an observed historical result.

Report goal-arrival rate, negative-terminal rate, timeout rate, mean episode
reward, successful-episode lengths, and unconditional capped episode lengths.
Keep unsuccessful episodes visible when reporting path efficiency. Wall bumps
are blocked moves, not physical collisions. Report stochastic slips separately
from intended actions where useful.

DQN loss measures disagreement between the network's action-value estimates and
bootstrapped training targets. Low loss does not by itself show that the agent
reaches the goal or follows an optimal route.

## Planned revised protocol (not executed)

1. Preserve the original source and plots; commit this audit first.
2. Correct environment/evaluation separation, RNG ownership, checkpoint loading,
   configuration completeness, safe parsing, and persistent experiment records.
3. Test movement/reward semantics, probabilities, terminal handling, timeout
   semantics, observation alignment, replay integrity, and checkpoint restoration.
4. Retain the original DQN architecture as the revised reference implementation.
5. Add random-policy and tabular-learning baselines. Use the known transition
   model for an exact planning reference matched to the declared discount and
   horizon objective. A single visually attractive route is not an optimality test.
6. Freeze independent training seeds and tuning/evaluation scenario seeds before
   full experiments. Separate monitoring/selection from final policy assessment.
7. Record run-level uncertainty and computational budgets. Treat simultaneous
   corrections as a revised protocol; use controlled ablations to attribute effects.
8. Generate project-facing figures, reproducible docs, and a white-background
   MotherLand Technologies IEEE conference paper after revised results exist.

## Open provenance questions

Authorship, course/assignment origin, use of external starter code or AI tools,
reference materials, original sweep commands, and existence of additional run
artifacts remain unverified for this project. LFP project provenance does not
transfer automatically to this project.
