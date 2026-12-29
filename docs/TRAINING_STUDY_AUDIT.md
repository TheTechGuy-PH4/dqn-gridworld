# Completed training study audit

Registered source commit: `34ccde04c8055db091bd01cabab981a4d8380acc`.

All 194 exported files matched the review manifest. All ten selected checkpoints, source/configuration hashes, selection decisions, update histories and 12,000 raw monitoring episode records were verified. The selected policies reproduced their saved monitoring episodes.

The CPU checkpoint audit preserved all nine greedy actions from each saved CUDA/NumPy policy export. Small cross-device action-value roundoff was within the declared tolerance.

## Known-model expectations for the frozen selected policies

These values sum the known transition model; they are not results from the reserved final movement seeds. Across-seed variation describes the five learned policies, not uncertainty in model-derived probabilities.

| Learner | Expected goal arrivals, mean ± sample SD | Expected mean episode reward, mean ± sample SD |
|---|---:|---:|
| DQN | 97.58% ± 0.59 percentage points | 0.7334 ± 0.0068 |
| TABULAR | 97.20% ± 0.48 percentage points | 0.7247 ± 0.0086 |

| Learner | Training seed | Selected step | Monitoring goal arrivals | Model-derived goal arrivals |
|---|---:|---:|---:|---:|
| DQN | 7 | 2000 | 100% | 98.63% |
| TABULAR | 7 | 1000 | 100% | 96.33% |
| DQN | 21 | 2000 | 100% | 97.28% |
| TABULAR | 21 | 1000 | 100% | 97.41% |
| DQN | 42 | 3000 | 100% | 97.41% |
| TABULAR | 42 | 1000 | 100% | 97.41% |
| DQN | 84 | 2000 | 100% | 97.28% |
| TABULAR | 84 | 1000 | 100% | 97.41% |
| DQN | 2026 | 2000 | 100% | 97.28% |
| TABULAR | 2026 | 2000 | 100% | 97.41% |

## Interpretation

All selected checkpoints reached the goal in their 30 reused monitoring episodes. Their model-derived goal probabilities range from 96.33% to 98.63%, so those monitoring results do not establish perfect navigation. The monitoring set was finite and reused for selection.

The policies agree in seven decision states and differ in recovery actions at lower-row cells (2, 1) and (2, 3). DQN seed 7 matches the computed planning reference actions in all nine states. This is a result for this fixed task and objective, not proof of general deep-RL or robotics superiority.

All runs trained for 40,000 transitions even when an early checkpoint was selected. Keep the predeclared selected checkpoint for every seed. This audit is not permission to choose a different checkpoint using the newly calculated model expectations.

The known-model planning policy optimizes stationary discounted reward and is not a universal upper bound on goal-arrival rate alone. Its own goal probability is approximately 98.63% under this task. Raw stationary value gaps and numerical-roundoff handling are retained in the JSON report.

No reserved final episodes have been simulated at the time of this audit. The next assessment uses the already reserved 5,000 movement seeds for each frozen selected policy.

Historical assignment plots remain separate. Their missing raw logs and trained checkpoints prevent a defensible numerical before/after performance percentage against the original coursework.
