# Navigation baselines and planning reference

## Purpose

Determine whether a learned policy reaches the +1 goal reliably and efficiently,
while keeping negative-terminal arrivals and failures to finish visible. This
revision adds three references. It does not alter the verified DQN numerical code.

| Reference | Information available | How it is evaluated |
|---|---|---|
| Uniform random movement | No learned action values | Exact expected outcomes of selecting each intended action with probability 1/4 |
| Tabular Q-learning | Sampled transitions from the same task | Learned action-value table; independent monitoring and saved checkpoints |
| Discounted planning reference | Full known transition/reward model | Value iteration to declared numerical tolerance; exact-model policy evaluation |

The planning reference has more information than either learner. It is not an
equal-budget trained competitor. It optimizes stationary infinite-horizon
DISCOUNTED reward, not goal-arrival probability alone, shortest route alone,
or the optimal finite-horizon policy with remaining time as a state variable.
Do not call its goal-arrival rate a universal success-rate ceiling.

## Exact-model calculations

The grid has nine nonterminal decision states and four actions each. The
transition model includes slip probabilities, blocked moves, terminal arrivals
and rewards. It has the same transition-table hash as the audited task.

Value iteration stops when the largest value change is at most 1e-12 by default;
the actual Bellman residual and its discounted value-error bound are also saved.
The word exact refers to summing all modeled outcomes instead of sampling
episodes. Float64 arithmetic still has numerical error; this is not a symbolic
proof or a claim about a physical environment.

For any stationary policy, dynamic programming computes expected outcomes under
the 200-step episode cap: goal arrival, negative-terminal arrival, timeout,
undiscounted/discounted reward, all-outcome length, successful length and blocked
moves. Infinite-horizon discounted value is separately computed by a linear solve.
A policy that can loop forever still has finite capped metrics and a finite
discounted value when gamma < 1. No inverse assuming eventual absorption is used
for capped episode-length or outcome calculations.

Uniform random movement is evaluated as a stochastic action-probability matrix,
not as a finite Monte Carlo experiment. Report its values as known-model
expectations, with zero sampled episodes. A development test independently
enumerates all short trajectories and checks every reported finite-cap measure.
The planning policy's finite-cap outcomes are also known-model expectations.
Neither reference calculation is a learned-policy final assessment.

## Tabular learning settings

Default configuration: configs/tabular.json.

- Same grid, rewards, one-hot observations, gamma 0.99, start position, 200-step cap,
  40,000 environment steps, exploration schedule and monitoring scenarios as DQN.
- Q table initialized to zero; float64; 12 by 4 stored entries, with only nine
  nonterminal navigable states supplying 36 decision-state action values.
- Learning rate alpha 0.1, fixed in advance. Alpha controls how strongly one new
  observed move changes the stored estimate for that cell and intended action.
- One direct Q-learning update per sampled transition, starting at step 1.
  DQN instead performs 39,800 replay updates after 200 warmup steps under defaults.
  Match environment-step budgets; do not claim equal update counts or computation.
- No replay buffer or neural target network is needed for this tabular reference.
- Environment and exploration stream seeds use the same derivation positions as
  DQN. Different learned policies can follow different trajectories.
- Greedy first-action tie breaking, time-limit bootstrap and terminal target
  handling match the declared DQN objective. Arrival is updated before resetting.
- Select the highest monitoring discounted reward, retaining the earliest tie.
- Save best.npz and last.npz, resolved config, package/source records, every online
  TD error, completed training episodes, monitoring episode outcomes and policies.
- Reload the best table and require its monitoring report to reproduce exactly.
  Checkpoints load with allow_pickle=False. Interrupted-training resume is not
  implemented because full RNG/live-state continuation is not serialized.

Training TD error describes how surprising the newly observed reward/next cell is
relative to the table's estimate. It is not a success percentage. For performance,
look at actual navigation outcomes and route lengths.

## Verification and use

```bash
CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=src python -m unittest discover -s tests -v
python -m compileall -q src scripts tests
```

Expected with PyTorch installed: 47 passing tests. Development checks passed on
CPU. A short tabular test and reference calculations are diagnostics, not full
learning comparisons. Desktop verification remains pending at installation.

After committing the verified source, compute the references:

```bash
PYTHONPATH=src python -m dqn_gridworld.baselines --config configs/baselines.json
```

Then exercise the tabular runner with a smoke check:

```bash
PYTHONPATH=src python -m dqn_gridworld.tabular --config configs/tabular.json --smoke
```

The tabular smoke uses 256 transitions and 256 online updates. Its schedule,
monitoring count and step cap are reduced. Do not interpret its rates as full-run
performance. Source hashes and the pre-run Git status are recorded for each run.
Uncommitted outputs from a preceding run may appear in that status even when
numerical source files are unchanged; inspect source hashes rather than hiding
that condition.

## Next step before full experiments

Freeze a repeated-seed study covering both learning algorithms, full-run device,
monitoring selection rule and separate final assessment scenarios. Preserve failed
and duplicated runs. Do not choose a favorable seed after seeing final outcomes.
The known model also allows later exact-model evaluation of each learned stationary
policy, clearly distinguished from sampled final assessment and new-grid
performance. No such learned-policy comparison is performed by this package.
