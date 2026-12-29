# DQN GridWorld research development record

Revision started: 2026-12-28 (America/Phoenix).
Working title: Stochastic GridWorld Navigation with Deep Q-Learning.

## Historical baseline

The original project is preserved locally in archive/original-project/.
Its 26 files match docs/original-artifacts-manifest.json. Historical evidence
includes source code and 12 PNG sweep plots; checkpoints and raw run logs were
not present in the supplied archive. No exact historical numerical result has
been reconstructed from a plot. No revised training has occurred.

## Initial audit evidence

- PyTorch DQN; default 12 -> 64 -> 64 -> 4 network, 5,252 parameters.
- Evaluation mutates the training environment without synchronizing the cached
  training observation. Confirmed by an original-method diagnostic without training.
- Standalone evaluation constructs a fresh untrained network and loads no weights.
- Declared separate/deterministic evaluation controls are unused.
- Config.seed does not seed the environment's hardcoded RandomState(0).
- Evaluation and training share random streams; full configuration is not captured.
- Full findings and metric explanations: docs/AUDIT_FINDINGS.md.

## Revision ledger

Every row below is planned, not implemented or experimentally validated.

| ID | Planned change | Why it matters |
|---|---|---|
| R01 | Separate training and evaluation environments and random streams | Preserve valid replay transitions and independent assessment |
| R02 | Validate environment semantics and complete typed configurations | Make the task and settings explicit |
| R03 | Save/load checkpoints, logs, policies and resolved run metadata | Evaluate the trained agent and reproduce results |
| R04 | Add goal, failure, timeout, reward and episode-length metrics | Explain navigation behavior directly |
| R05 | Add random, tabular and matched exact-planning references | Establish whether DQN improves and how far it is from a known reference |
| R06 | Freeze repeated-seed study and evaluation selection rules | Quantify training variation and reduce selection bias |
| R07 | Correct parsing, plot paths, launch settings and documentation | Make the project usable and accurate |
| R08 | Write the research paper and publish an audited repository | Communicate supported findings and limitations |

## Required experiment records

- Unique run ID; UTC timestamp; local date if used for narrative records.
- Git commit; dirty status; hashes of relevant source and configuration files.
- Environment layout, transition probabilities, reward rules, horizon/timeout
  semantics, observation encoding, and training/evaluation initial states.
- All training, replay, exploration, evaluation, and framework seeds.
- Architecture, optimizer, loss, discount, exploration schedule, replay settings,
  target-sync cadence, update ratio, training budget and checkpoint selection rule.
- Package versions, Python, hardware, device, determinism settings and duration.
- Raw episode outcomes and lengths, evaluation episode/scenario identifiers,
  histories, checkpoints, learned policies, and failure/deviation notes.

## Comparison rules

- Keep historical plots separate from revised measurements.
- Do not present an untrained network as a learned policy.
- Do not equate average reward or training loss with goal-reaching probability.
- Match task dynamics and declared objectives for comparisons.
- Separate stochastic deployment-task results from deterministic diagnostics.
- Use independent evaluation streams and predeclared selection/final assessment.
- Repeated training seeds measure initialization/training variation, not
  generalization to new grid layouts unless those layouts are actually tested.
- Attribute effects to individual changes only through controlled comparisons.
- Preserve failed runs and explain deviations instead of selectively omitting them.

## Paper direction

Study reliable and efficient navigation under stochastic movement using an audited
DQN implementation and matched baselines. Determine the final claims from revised
evidence. Preserve the white-background MotherLand Technologies IEEE conference
format used for the LFP paper. Do not claim publication, optimality, robustness,
or a performance improvement before supporting results exist.

## Environment verification and corrected task foundation — 2026-12-28

- WSL verification passed: Python 3.12.3, PyTorch 2.14.1+cu126, NumPy 2.6.0,
  Matplotlib 3.11.2, CUDA runtime 12.6, NVIDIA GeForce RTX 4080 SUPER.
- Explicit GPU matrix multiplication produced finite results; plot rendering
  passed; pip check reported no broken requirements. Package freeze saved under
  docs/environment/. These are revised versions, not historical versions.
- Added a validated immutable grid specification and an exact transition model.
- Added independent per-scenario evaluation environments and a pure argmax
  policy adapter; outcomes distinguish goal, negative terminal and timeout.
- Preserved task movement/reward probabilities. Development parity verification
  passed all 36 nonterminal state-action pairs against original source helpers.
- Changed the environment RNG from fixed-seed RandomState/MT19937 to explicitly
  seeded Generator/PCG64. Equal numeric seeds do not reproduce old trajectories.
- Added 19 core tests, including isolation of live training state, observations,
  and RNG state from evaluation. All passed during package development; WSL
  execution of this package remains pending at installation.
- R01/R02/R04 are partially implemented at the core level. The old archived
  trainer remains unchanged; integration into a corrected DQN runner is pending.
- No revised neural training or learned-policy assessment has occurred.

## DQN agent and runner implementation — 2026-12-28

- Desktop core verification passed all 19 tests. The environment audit verified
  nine decision states, 36 state-action pairs, and transition-table SHA-256
  5e326d30f2a636bd1e23a23ebb971192fbf6c214525b51a4e2fac45c2f4f0bd3.
- Added the original 12 -> 64 -> 64 -> 4 PyTorch MLP architecture (5,252 parameters)
  with plain DQN, Adam, squared TD error, uniform replay and a target network.
- Development parity check matched the supplied original network's seeded
  initialization and all one-hot outputs exactly under the development runtime.
- Added separately seeded exploration/replay streams and scoped initialization.
  Stream seeds are derived from the root seed and saved; historical random
  trajectories are not reproduced by reusing the same numeric root seed.
- Retained bootstrap at time-limit cutoffs; disabled it for genuine terminal
  arrivals. Replay stores the arrival observation before an episode reset.
- Integrated monitoring into the corrected runner with runtime checks that live
  training state, cached observation, RNGs, replay cursor and online parameters
  remain unchanged during assessment.
- Added best-monitoring and final-step checkpoints, package/source/configuration
  records, raw monitoring outcomes, episode logs, update losses and policy export.
- Best checkpoint is selected by monitoring discounted reward, earliest tie;
  this introduces selection absent from the original checkpoint-free workflow.
- The standalone diagnostic evaluator now requires a saved checkpoint and
  verifies the stored configuration. Exact interrupted-training resume is not
  implemented, despite retaining optimizer state for auditing.
- Explicit CPU default replaces automatic device selection; CUDA is an explicit
  recorded override. Full-study device selection remains pending.
- Development: all 35 tests passed on CPU; a 256-transition CLI smoke check
  completed 224 optimizer updates and restored its saved monitoring assessment.
- Development smoke scores are diagnostic only. Desktop runner tests and CUDA
  smoke verification are pending at installation. No full revised DQN experiment,
  final independent policy assessment or baseline comparison has occurred.

## Desktop DQN runner verification — 2026-12-28

- All 35 tests passed in the WSL PyTorch environment.
- Source, scripts, and tests compiled successfully.
- Tests verified checkpoint restoration, terminal versus timeout handling,
  and isolation of training state and random streams during monitoring.
- Desktop CUDA training smoke check remains pending.
- No full revised training experiment or final policy assessment has occurred.

## CUDA smoke outcome — 20261229T042754Z-smoke-a8e453e9

- Source commit: 6eab64a; working tree clean before execution.
- CUDA training completed 256 transitions and 224 updates.
- Network: 5,252 trainable parameters.
- Selected checkpoint: training step 256.
- Checkpoint restoration reproduced its monitoring assessment.
- Saved source hashes match the current implementation.
- This was a diagnostic smoke run, not a performance experiment.
- Final independent policy assessment was not performed.

## Provenance confirmation and navigation baselines — 2026-12-28

- Author confirmed that the original project was a Reinforcement Learning in
  Robotics course assignment and that he wrote the Python implementation himself.
- Desktop CUDA smoke run 20261229T042754Z-smoke-a8e453e9 was verified against
  source commit 6eab64a and recorded in commit dfe7a42. It remains diagnostic only.
- Added a known-model transition representation, discounted value iteration with
  recorded numerical residual, and exact-model expected outcomes under a step cap.
- Added uniform-random movement expectations without sampling evaluation episodes.
- Added a tabular Q-learning baseline with alpha 0.1 and zero-initialized float64
  table. It shares task settings, monitoring seeds and environment-step budget with
  DQN, but updates from step 1 without replay or a neural target network.
- Tabular best checkpoint selection matches DQN's monitoring discounted-reward
  criterion, with earliest tie. Goal, failure, timeout and route measures remain
  separate from that selection score.
- The planning reference sees the full model; learners see sampled transitions.
  Its discounted-reward objective does not imply a goal-rate upper bound.
- Existing DQN source files and historical archive remain unchanged.
- All 47 tests passed during development on CPU, including exhaustive short-path
  checks of analytical episode metrics. Desktop execution of the new tests remains
  pending at installation. Full comparative training and final assessment have not
  occurred; the repeated-seed protocol is the next research milestone.

## Desktop baseline verification — 2026-12-28

- All 47 tests passed in the WSL environment.
- Source, scripts, and tests compiled successfully.
- Verified analytical navigation outcomes, tabular learning updates,
  checkpoint restoration, and evaluation isolation.
- Standalone reference calculation and tabular smoke execution remain pending.
- No full comparative training or final policy assessment has occurred.

## Reference outcomes and five-seed study preparation — 2026-12-28

- Source commit dd99fe1 produced model-reference run
  20261229T050302Z-exact-model-e79feb0d and tabular smoke run
  20261229T050320Z-smoke-f74c0796. No full comparative runs were performed.
- Known-model expectations under the 200-step cap: uniform random goal arrivals
  35.42%, negative terminal 64.52%, timeout approximately 0.06%, mean reward
  -1.5466; discounted planning policy goal arrivals 98.63%, negative terminal
  1.37%, timeout approximately zero, mean reward 0.7453. These use zero sampled
  episodes and are not learned-policy final measurements.
- Tabular smoke completed 256 transitions/updates and restored the checkpoint
  selected at step 256. Its four-episode scores are diagnostic only and are not
  compared against the DQN smoke to rank algorithms.
- Prepared a fixed study with five training seeds (7, 21, 42, 84, 2026), DQN and
  tabular learning, 40,000 transitions each, interleaved sequential execution.
- DQN full-study device is explicitly CUDA; tabular uses CPU. Environment-step
  budgets match, but update counts, precision, hardware and algorithms differ.
- Monitoring: 30 movement seeds beginning at 100000, every 1000 steps; select
  maximum mean discounted reward, earliest tie. All five selected runs retained.
- Final movement seeds 900000 through 904999 are reserved now; the study runner
  does not evaluate them. Sampled final assessment and exact-model evaluation of
  frozen learned policies remain future work under the written protocol.
- Added frozen file hashes, committed-plan enforcement, run indexing and artifact
  hashes. Failed/running, duplicate, changed or unregistered matching runs stop
  execution rather than being silently omitted or selected by score.
- The plan becomes registered when reviewed files are committed to Git. No claim
  of external preregistration is made. Prior archival and smoke inspection is
  disclosed in the protocol.
- Development: all 55 tests passed on CPU, including fixture-based orchestration
  and resumption checks. No full training jobs or reserved final assessments were
  executed during package development. Desktop tests and dry-run remain pending
  at installation.

## Desktop study-plan verification — 2026-12-28

- All 55 tests passed in WSL; compilation completed successfully.
- Dry-run verified ten sequential full-run commands.
- Five seeds: 7, 21, 42, 84, 2026; DQN and tabular learning.
- Each run receives 40,000 environment transitions.
- Full training has not started at this verification point.
- Reserved final-assessment scenarios remain unevaluated.

## Full training audit and reserved-assessment preparation — 2026-12-28

- All ten 40,000-transition training/monitoring runs completed under registered
  source commit 34ccde04c8055db091bd01cabab981a4d8380acc. Training index:
  results/seed-study/331c7a4d84f2f033/index.json.
- Independently verified all 194 files in the uploaded review snapshot, all ten
  selected checkpoints and artifact identities, source/configuration records,
  complete update/episode histories, checkpoint selection, and 12,000 raw
  monitoring episode records. Selected policies reproduced saved monitoring.
- CPU checkpoint extraction preserved all nine actions from each saved policy
  export. Maximum action-value difference was approximately 1.19e-7.
- All selected checkpoints reached the goal in 30/30 monitoring episodes. Newly
  calculated known-model expected goal rates range from 96.33% to 98.63%; no
  checkpoint was changed in response to this audit.
- Across-seed known-model goal expectation: DQN 97.58% (sample SD 0.59 percentage
  points), tabular 97.20% (SD 0.48 percentage points). These are model-derived
  expectations, not reserved sampled-final outcomes or confidence intervals.
- Added the planned reserved assessment for movement seeds 900000 through 904999,
  5,000 episodes per selected policy, cap 200, original dynamics and start.
- The evaluator verifies checkpoint actions before lookup-based simulation and
  requires the reviewed code, protocol and frozen training evidence committed.
- A separate hashed ledger stores final outputs, preserves training artifacts,
  verifies completed reports, and avoids resimulating completed assessments.
- Development: all 62 tests passed using CPU and explicit small fixture seed
  sets. The actual reserved final scenario set has not been simulated during
  development. Desktop tests, dry-run and final execution remain pending.

## Desktop final-assessment verification — 2026-12-29

- All 62 tests passed in WSL; compilation completed successfully.
- Dry-run verified all ten frozen selected checkpoints and monitoring records.
- Confirmed 5,000 reserved episodes per selected policy.
- No reserved scenarios were simulated during this verification.
- Checkpoint selections remain unchanged following the model-based audit.

## Final results and repository publication package — 2026-12-29

- Reserved final assessment completed from source commit 600bc95.
- Independently verified ten selected policies and 50,000 saved final episodes;
  no assessment simulation was repeated during publication preparation.
- Goal-arrival rate across five training seeds: DQN 97.792% +/- 0.592
  percentage points; tabular Q-learning 97.448% +/- 0.519 percentage points.
- Variation denotes sample standard deviation across training seeds.
- The 0.344-percentage-point difference is descriptive; no significance or
  broad superiority claim is made. Shared scenario seeds and repeated policies
  do not constitute 50,000 independent task draws.
- Added results reports, white-background figures, a results-exploration
  notebook, software packaging, CI configuration, and reproduction guidance.
- Prepared five-page MotherLand Technologies IEEE conference manuscripts,
  with branded and unbranded layouts. These are research drafts, not accepted
  or peer-reviewed IEEE publications.
- Added an organizer for byte-identical copies of all 26 original artifacts.
- Publication validation: 62 CPU tests passed; report evidence verified;
  wheel built; notebook code syntax checked; isolated reproduction workspace
  creation and ten-job dry run passed without training.
- Frozen training configurations, source, checkpoints, assessment records,
  and original archive remain unchanged.
- Desktop package verification and GitHub CI remain pending at this entry.

## Desktop publication-package verification — 2026-12-29

- Installed all 46 publication files successfully.
- Preserved and organized all 26 original course artifacts.
- Editable package installation completed.
- All 62 tests passed in the desktop WSL environment.
- Verified ten selected policies and 50,000 saved assessment episodes.
- Source, scripts, and tests compiled successfully.
- No training or final-assessment simulation was repeated.
- GitHub publication and CI verification remain pending.


## Paper readability and release-status revision — 2026-12-29

- Audited the current paper and README against natural prose, beginner-accessible
  variable explanations, and removal of active draft status.
- Added project-specific explanations of inputs, outputs, random seeds, model
  checkpoints, learning settings, and the meaning of reported outcomes.
- Added a worked cursor-error or navigation-reward example and a reader guide.
- Changed active paper status to RESEARCH REPORT, retaining the white MotherLand
  IEEEtran conference layout and the unbranded layout reference.
- Preserved numerical results, study limitations, assistance disclosures,
  historical artifacts, training source, configurations, and saved assessments.
- Added a read-only public-readiness scanner covering reachable Git history.
- A completed independent report does not imply peer review or IEEE acceptance.
- Final desktop history screening, CI, and visibility confirmation are recorded
  separately after the repository update.
