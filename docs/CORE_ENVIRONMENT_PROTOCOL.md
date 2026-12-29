# Corrected environment and evaluation foundation

## Scope of this revision

This package adds src/dqn_gridworld/environment.py and evaluation.py, an environment
audit script, and 19 core tests. The new package name separates the corrected
implementation from the unchanged original src/ files in the local archive.
There is no neural training runner or learned-policy result in this package.

The WSL environment was verified with Python 3.12.3, PyTorch 2.14.1+cu126,
NumPy 2.6.0, and Matplotlib 3.11.2. Basic GPU computation and noninteractive
plotting passed, and pip check reported no broken requirements. This is a revised
research environment; historical project package versions are not established.

## Preserved task semantics

The default grid, wall, terminals, starting position, action ordering, one-hot
observation length, terminal-arrival rewards, nonterminal step cost, and 0.8/0.1/0.1
relative slip probabilities match the original source. A development parity check
compared the full exact movement/reward distributions with the original helper
methods for all 36 nonterminal state-action pairs and passed. That check does not
reproduce historical training trajectories or certify historical plot values.

An arrival at a terminal on the last allowed step is a terminal outcome, not a
timeout. Already-terminal stepping remains absorbing with zero reward, matching
the original behavior; a proper training runner must still reset before collecting
a new episode. The environment rejects invalid actions, cells and settings.

## Deliberate changes

| Area | Original | Corrected foundation |
|---|---|---|
| Environment randomness | RandomState/MT19937 fixed at seed 0 | Owned Generator/PCG64 with an explicit seed |
| Evaluation environments | Reuses and changes the live training environment | Constructs a fresh environment for each scenario seed |
| Greedy action selection | Draws from global NumPy RNG even at epsilon zero | Pure argmax adapter, deterministic first-action tie break |
| Task configuration | Some attributes absent from dataclass serialization | All eight grid settings are typed, validated and serialized |
| Outcome accounting | Average return only | Goal, negative terminal, timeout, lengths, reward and blocked moves |
| Time limit | Reset in caller | Explicitly reported as truncation, distinct from terminal arrival |
| Transition model | Sampled stepping only | Exact distribution API plus sampled stepping |

Changing RNG algorithm means equal numeric seeds do not reproduce the old random
movement sequences. Record this change; do not attribute future performance
changes solely to evaluation isolation. The eventual corrected DQN must call the
new evaluator rather than importing the old Trainer.

## Evaluation contract

- evaluate_policy accepts an immutable GridSpec and a list of unique scenario
  seeds. It does not accept or access a live training environment.
- Supply a pure observation-to-action policy for greedy evaluation. For a neural
  agent, inference mode and absence of parameter/RNG changes must also be checked
  when the neural adapter is implemented. The core tests do not yet validate a
  neural training loop.
- Each evaluation episode creates a new environment. Seeds control movement
  randomness. They do not imply that different policies will see identical
  state-action trajectories; that depends on policy behavior.
- A random baseline must own and record its separate policy RNG.
- gamma controls the reported discounted reward, while episode_return is the
  undiscounted sum. These are distinct objectives and should be labeled.
- The 200-step default is a caller-enforced cap. The intended future DQN objective
  is stationary discounted action value with bootstrap across time-limit resets;
  genuine terminal arrivals must disable bootstrap. Replay tests for that behavior
  belong to the upcoming agent/trainer revision. No claim about their implementation
  is made here.
- Monitoring scenarios and final assessment scenarios will be predeclared before
  full neural experiments. The hand-coded test policies are diagnostic fixtures,
  not DQN results or a final experimental benchmark.

## Project-facing metrics

- goal_arrival_rate: fraction of episodes reaching the +1 cell before the cap.
- negative_terminal_rate: fraction ending at the -1 cell.
- timeout_rate: fraction reaching neither terminal within the allowed steps.
  These three rates sum to one.
- mean_episode_return: mean collected terminal reward and movement costs. It is
  neither a success percentage nor the DQN training loss.
- mean_discounted_return: reward weighted by gamma according to arrival time.
- mean_episode_steps_all_outcomes: steps across every episode, including failures
  and timeouts. This prevents failed long routes from disappearing from the report.
- mean_steps_successful_episodes: steps only for goal arrivals; null when none
  succeed. A short successful route alone is insufficient evidence of reliability.
- mean_blocked_moves_per_episode: boundary/wall bumps, where the agent stays put.
  These are blocked moves in a simulator, not physical robot collisions.

## Verification in WSL

From the repository root with its .venv active:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python scripts/audit_environment.py
python -m compileall -q src scripts tests
```

All 19 tests passed during package development. Repeat them in the verified WSL
environment before committing. The environment audit enumerates nine decision
states and 36 state-action pairs. It computes a deterministic transition-table
hash, not a learned-policy score. Basic GPU verification does not replace the
upcoming network training-step and checkpoint round-trip tests.
