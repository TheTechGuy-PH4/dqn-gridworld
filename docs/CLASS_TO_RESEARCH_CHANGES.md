# Coursework-to-research changes

Original: self-written Reinforcement Learning in Robotics assignment. Revised source and outcomes are recorded in the research log; original files remain byte-preserved.

| Area | Historical implementation/evidence | Revised implementation/evidence |
|---|---|---|
| Task and network | Stochastic 3×4 grid; 12→64→64→4 DQN | Same task, rewards, observations and 5,252-parameter architecture |
| Evaluation state | Moves the live training environment while cached observation is retained | Fresh evaluation environments; live-state/RNG/parameter checks |
| Standalone assessment | Creates an untrained network; no checkpoint loaded | Explicit saved checkpoint and configuration identity |
| Randomness | Fixed environment RandomState(0); global exploration/replay state | Private explicitly seeded PCG64 streams and scoped initialization |
| Configuration | Important attributes omitted by dataclass serialization | Typed, validated and fully serialized settings |
| Terminal handling | Terminal bootstrap masked; cap bootstrap retained but implicit | Same learning semantics, with distinct terminal/truncation records and arrival-before-reset tests |
| Model selection | No persisted trained checkpoint | Best monitoring discounted reward, earliest tie; best and last retained |
| Dependencies/device | Exact historical versions unverified; automatic device | Frozen WSL inventory; explicit CUDA DQN/CPU tabular study |
| Comparative evidence | Six sweep families as 12 PNGs; raw values unavailable | Five training seeds per learner, fixed budgets and raw histories |
| Baselines | No saved baseline result in supplied archive | Random expectations, tabular learning and discounted planning reference |
| Final assessment | No supplied independent policy assessment | 5,000 reserved movement seeds per selected policy; hashed final ledger |
| Reporting | Plots and in-memory data; learned/optimal wording unsupported by evaluator | Project-facing outcomes, every seed, audit trail, manuscript and limitations |
| Historical preservation | One local project folder | Untouched archive plus 26 organized, hash-verified original artifacts |

Corrections changed several factors together. This release does not isolate each correction through ablations or claim a numerical improvement over historical plots. The new exact-model expectations and reserved sampled results are separate evidence types.
