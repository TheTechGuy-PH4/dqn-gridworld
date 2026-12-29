# Reading the GridWorld navigation experiment

The question is whether an agent can reach a goal reliably without wasting moves when its intended movement sometimes slips sideways. The agent starts at the same cell in a small grid. Reaching the goal pays +1, reaching the negative terminal pays -1, and every move that remains outside those terminal cells costs 0.04.

## What the reported numbers mean

| Measurement | Navigation meaning | How to read it |
|---|---|---|
| Goal-arrival rate | Share of attempts ending at the rewarding goal | Higher means more reliable goal reaching |
| Negative-terminal rate | Share ending at the cell that pays -1 | Lower means fewer failures |
| Timeout rate | Share reaching neither terminal within 200 attempted moves | Lower means fewer stalled attempts |
| Collected reward | Terminal reward plus movement costs | Higher usually means a better combination of outcome and route effort; it is not a success percentage |
| Discounted reward | Reward with later events weighted less strongly | Used to select the saved policy; encourages earlier reward |
| Attempted moves, all outcomes | Moves consumed by successful, failed, and timed-out attempts | Read alongside outcome rates; a quick failure is not efficient success |
| Attempted moves, successful episodes | Moves consumed only when the goal was reached | Describes successful-route effort while excluding failures |
| Blocked moves | Attempted moves that leave the agent in its current cell | A grid boundary/wall effect, not a measured physical collision |
| Mean plus/minus sample standard deviation | Average and spread across five independently trained runs | Describes training variation, not a confidence interval |

A five-move successful route receives four costs of -0.04 and then +1, totaling 0.84. It is one success, not an 84% success rate.

## Why the training settings matter

| Term | Meaning in this project |
|---|---|
| Episode | One navigation attempt from the start until a terminal arrival or the 200-move limit |
| State | The agent's current cell |
| Action | Intended up, right, down, or left move, before any sideways slip |
| Policy | Rule choosing an action from each cell |
| Action value, Q | Learned score estimating how rewarding an intended move and its later consequences will be |
| DQN | Deep Q-network estimating those scores with a neural network |
| Tabular Q-learning | Learner storing those scores directly in a table |
| Random seed | Label making random choices repeatable; five seeds test sensitivity to training randomness |
| Exploration probability, epsilon | Chance of trying a random move while learning; falls from 100% to 5% |
| Discount factor, gamma | Future-reward weighting: 0.99 gives reward one move later 99% of its present weight |
| Tabular step size, alpha | Update fraction: 0.1 moves a stored score 10% toward its new learning target |
| Replay buffer | Stored movement examples that DQN samples again for learning |
| Target network | Periodically refreshed network copy used to calculate learning targets |
| Checkpoint | Saved learned table or network weights |
| Monitoring scenarios | 30 movement seeds reused to compare checkpoints during training |
| Reserved final scenarios | 5,000 movement seeds per selected policy, kept separate from checkpoint selection |
| Known-model planning | Reference policy calculated using the full movement/reward model rather than learning through experience |

## Main finding

DQN reaches the goal in 97.792% of final episodes on average across five training seeds; tabular Q-learning reaches it in 97.448%. Both are about 98 successes in 100 attempts. The 0.344-percentage-point difference is descriptive and does not establish general DQN superiority. All selected policies had scored 30/30 successes on the much smaller monitoring set, showing why that apparent perfection needed a separate final assessment.

Ten policies were each assessed on the same 5,000 movement seed IDs. Those 50,000 saved policy-episode records are not 50,000 independent task draws. Identical policies have identical outcomes under the same movement seeds.
