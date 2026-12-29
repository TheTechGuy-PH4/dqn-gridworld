# Stochastic GridWorld Navigation with Deep Q-Learning

A reproducible PyTorch DQN project developed from Phillip Hogan's self-written **Reinforcement Learning in Robotics** course assignment. The revised study compares DQN with tabular Q-learning on a stochastic 3×4 grid, preserves the original work, and audits policy selection and final outcomes.

**Project question:** Can the agent reach the rewarding cell reliably and with few unnecessary moves when its intended action sometimes slips sideways?

[MotherLand IEEE manuscript](paper/manuscript.pdf) · [Final results](docs/FINAL_RESULTS.md) · [Registered protocol](docs/SEED_STUDY_PLAN.md) · [Coursework-to-research changes](docs/CLASS_TO_RESEARCH_CHANGES.md) · [Reproduction](docs/REPRODUCIBILITY.md)

## Verified results

Five training seeds per learner, 40,000 environment transitions per seed, and 5,000 reserved movement scenarios per selected policy. Entries below are means ± sample standard deviations across the five trained policies; they are not confidence intervals.

| Navigation outcome | DQN | Tabular Q-learning |
|---|---:|---:|
| Reached the +1 goal | **97.792% ± 0.592 percentage points** | **97.448% ± 0.519 percentage points** |
| Entered the -1 terminal | 2.208% ± 0.592 percentage points | 2.552% ± 0.519 percentage points |
| Timed out in assessed episodes | 0% | 0% |
| Collected reward per episode | 0.7385 ± 0.0067 | 0.7300 ± 0.0089 |
| Attempted moves, all outcomes | 6.433 ± 0.142 | 6.473 ± 0.038 |
| Attempted moves on successful episodes | 6.427 ± 0.133 | 6.438 ± 0.064 |

The observed mean goal-arrival difference is **0.344 percentage points** on this fixed task. Both methods reach the goal in roughly 98 of 100 episodes. This is a bounded comparison, not evidence of general or statistically established DQN superiority.

![All training seeds and reserved navigation outcomes](docs/figures/final-navigation-outcomes.png)

The 50,000 policy-episode evaluations use 5,000 movement seed IDs shared across policies. Identical policies produce identical outcomes under those scenarios; do not treat every policy evaluation as an independent task draw. No observed timeout does not prove timeouts impossible under every random movement sequence.

## Task and learning methods

- Grid: 3 rows × 4 columns; wall `(1,1)`; start `(2,0)`; goal `(0,3)`; negative terminal `(1,3)`.
- Actions: up, right, down, left. The intended move occurs with probability 0.8; relative-left and relative-right slips each occur with probability 0.1.
- Boundary/wall attempts stay in place. Nonterminal transitions cost -0.04; entering a terminal gives +1 or -1 without an additional step cost.
- Observation: 12-entry one-hot cell vector; nine nonterminal decision states.
- **DQN:** original 12 → 64 → 64 → 4 MLP, ReLU, **5,252 parameters**, Adam, replay and a target network. The experiment uses ordinary DQN.
- **Tabular Q-learning:** zero-initialized float64 table, alpha 0.1, direct online updates.
- Both use discount 0.99 and the same transition budget and exploration schedule. DQN uses CUDA and 39,800 replay updates; tabular uses CPU and 40,000 direct updates. Compute, precision and optimizer are not matched.

Known-model expectations are a separate evidence type: uniform random movement reaches the goal with probability about 35.42%; the discounted planning reference reaches it with probability about 98.63%. Planning has the full transition model and optimizes discounted reward, not success probability alone. These reference values are not sampled learned-policy final results.

![Four distinct stationary policies covering all ten selected models](docs/figures/selected-policy-groups.png)

## Why the audit matters

The original evaluator moved the live training environment while the training loop retained a previous observation. Its standalone evaluation script also created a new network without loading trained weights. The revision isolates evaluation environments/RNGs, checks observation alignment, saves/restores selected checkpoints, and retains raw outcomes and source identities.

Every selected model reached the goal in all 30 reused monitoring scenarios, yet final assessment exposed nonzero failure. The [training audit](docs/TRAINING_STUDY_AUDIT.md) and [final results guide](docs/FINAL_RESULTS.md) separate monitoring, reserved assessment and exact-model expectations. Missing historical raw logs/checkpoints prevent a numerical original-versus-revised improvement claim.

## Inspect the saved evidence

Run from the repository root in its activated environment:

```bash
python -m pip install -e . --no-deps
CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python -m dqn_gridworld.publishing --verify-only
```

Expected: 62 passing tests with PyTorch installed, then verification of all ten policies and 50,000 saved final episodes. Verification reads artifacts; it does not train or resimulate reserved scenarios.

Rebuild derived reports and figures:

```bash
PYTHONPATH=src python -m dqn_gridworld.publishing
PYTHONPATH=src python scripts/build_publication_figures.py
```

Open [the results explorer](notebooks/01_results_explorer.ipynb) for an optional notebook view. It reads saved results and figures rather than running training.

## Environment and independent retraining

The registered GPU study used Python 3.12.3, PyTorch 2.14.1+cu126, NumPy 2.6.0, Matplotlib 3.11.2 and an NVIDIA GeForce RTX 4080 SUPER. [Environment records](docs/environment/) contain the actual inventory. The CPU CI environment tests software and saved evidence; it does not reproduce the CUDA training experiment.

For a new environment, install the GPU build explicitly before the editable package:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install "torch==2.14.1" --index-url https://download.pytorch.org/whl/cu126
python -m pip install "numpy==2.6.0" "matplotlib==3.11.2"
python -m pip install -e . --no-deps
```

The completed study scripts preserve indexed results. For independent retraining, create a separate workspace:

```bash
PYTHONPATH=src python scripts/create_reproduction_workspace.py \
    --destination ../dqn-gridworld-reproduction
```

The helper prints the next command, reuses the active interpreter, and copies source/configuration plus prior smoke/reference evidence. It creates a new Git repository with no full-study or final-assessment results. The original workspace remains the evidence release. See [reproduction details](docs/REPRODUCIBILITY.md).

## Repository map

| Path | Contents |
|---|---|
| `src/dqn_gridworld/` | Corrected task, learners, planning, study execution, assessment and reporting |
| `configs/` | Base configurations, five-seed plan and ten fixed full-run configurations |
| `tests/` | 62 environment, learning, provenance and assessment tests |
| `results/` | Raw run histories, checkpoints, monitoring and reserved final reports |
| `docs/` | Audit, provenance, stage protocols, change ledger, summaries and figures |
| `paper/` | Branded manuscript, unbranded IEEE layout, LaTeX, logo and figures |
| `notebooks/` | Read-only results explorer |
| `artifacts/original/` | Byte-preserved original assignment files after organization |
| `archive/` | Local untouched working archive; excluded from Git |

## Scope, provenance and citation

Phillip Hogan wrote the original course implementation. ChatGPT assisted with revised code, tests, audits, documentation and manuscript preparation. The [provenance record](docs/PROJECT_PROVENANCE.md) documents that distinction. No external training dataset is needed.

The manuscript is an independent research work, not a peer-reviewed publication or IEEE endorsement. The branded edition uses IEEEtran conference typography and a white MotherLand header; the [unbranded layout](paper/ieee-submission-layout.pdf) removes that branding. A specific venue's instructions still govern submission.

The project currently has no selected distribution license. Citation metadata is provided in [CITATION.cff](CITATION.cff). No paper DOI or publication acceptance is claimed.


## Reading the experiment

Start with the [plain-language reader guide](docs/READER_GUIDE.md) for the project question, measurement meanings, training settings, and limits of the findings.
