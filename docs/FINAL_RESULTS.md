# Verified final navigation results

Each selected policy was assessed on 5,000 reserved movement seeds, 900000 through 904999, under the original stochastic grid and 200-step cap. All ten predeclared policies were retained.

| Measure | DQN: mean ± sample SD | Tabular: mean ± sample SD |
|---|---:|---:|
| Goal arrivals (%) | 97.7920 ± 0.5922 | 97.4480 ± 0.5188 |
| Negative-terminal arrivals (%) | 2.2080 ± 0.5922 | 2.5520 ± 0.5188 |
| Timeouts (%) | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| Collected reward per episode | 0.7385 ± 0.0067 | 0.7300 ± 0.0089 |
| Discounted reward per episode | 0.6933 ± 0.0053 | 0.6859 ± 0.0078 |
| Attempted moves per episode, all outcomes | 6.4331 ± 0.1420 | 6.4730 ± 0.0380 |
| Attempted moves on successful episodes | 6.4273 ± 0.1333 | 6.4377 ± 0.0642 |
| Blocked moves per episode | 0.9082 ± 0.0635 | 1.0000 ± 0.0160 |

The observed mean goal-arrival difference is 0.344 percentage points. It is a descriptive result on this fixed grid, not a claim of statistically established or general DQN superiority.

## What the numbers mean

- Goal arrivals count episodes ending at the +1 cell. A 97.79% rate means approximately 98 goal arrivals per 100 attempts in these scenarios. It does not measure action-label accuracy.
- Negative-terminal arrivals are failures ending at the -1 cell. No timeouts were observed, but that does not prove timeouts impossible under every movement sequence.
- Collected reward combines the terminal outcome with -0.04 costs on nonterminal moves. A reward of 0.7385 is not a 73.85% success rate.
- Route lengths count attempted actions, including slips and blocked moves. Successful-route length conditions on success; all-outcome length keeps failures visible.
- Discounted reward values earlier outcomes more strongly according to gamma 0.99. It is the checkpoint selection objective, distinct from success probability alone.

## Evidence types and limitations

Sample standard deviations describe variation among five trained policies. They are not confidence intervals. Movement seed IDs are shared across policies, so the 50,000 policy-episode evaluations are not 50,000 independent task/scenario draws. Identical policies produce identical outcomes on the same movement seeds.

Known-model expected goal arrivals are 97.58% for the five DQN policies and 97.20% for the five tabular policies on average. These are calculations from the transition model, not the sampled final rates above. The uniform-random and planning references are also model-derived expectations, not learned-model test results.

The 30 reused monitoring episodes produced 100% goal arrivals for every selected checkpoint; the reserved assessment exposed nonzero failure rates. Keep the registered selections unchanged.

Equal 40,000-transition budgets do not imply equal computation: DQN used 39,800 replay updates on CUDA, while tabular learning used 40,000 direct updates on CPU. Architecture, precision and optimization also differ.

Historical coursework has no supplied raw numerical logs or trained checkpoint. No original-versus-revised percentage improvement is claimed. Results cover one small fixed grid and start state, not unseen layouts or robot hardware.
