# Inspecting and reproducing the study

## Inspect saved evidence without generating new outcomes

From the repository root in an activated compatible environment:

```bash
python -m pip install -e . --no-deps
CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python -m dqn_gridworld.publishing --verify-only
```

The tests include short synthetic/fixture training diagnostics. Evidence verification reads raw saved episodes, configurations, policy identities and checksums; it does not execute reserved movement scenarios.

Rebuild derived reports and white-background figures:

```bash
PYTHONPATH=src python -m dqn_gridworld.publishing
PYTHONPATH=src python scripts/build_publication_figures.py
```

Derived figures may have different export timestamps under a different plotting runtime. Their numerical inputs remain the saved frozen reports; no bit-identical graphics claim is made.

## Registered runtime versus inspection runtime

Full registered training used Python 3.12.3, torch 2.14.1+cu126, NumPy 2.6.0, Matplotlib 3.11.2, an RTX 4080 SUPER, one configured CPU thread and requested deterministic algorithms. Exact package inventory is under `docs/environment/` and in each run's `packages.txt`.

CPU verification/CI uses a CPU torch build and can inspect the saved evidence. It is not a replacement GPU experiment or a promise of bit-identical training across hardware and dependency versions. The study executor checks the registered versions/hardware before executing real full jobs.

## Independent full-training reproduction

The evidence release already contains completed study indices. Re-running its study command is designed to reuse indexed runs, not silently replace them. To perform new training, use a separate workspace:

```bash
PYTHONPATH=src python scripts/create_reproduction_workspace.py \
    --destination ../dqn-gridworld-reproduction
```

The destination must not exist. The helper verifies the current evidence, copies source/configuration and the necessary prior diagnostic/reference records, creates a new Git repository, and commits the unchanged training plan. It omits full-run, study-index and final-assessment outputs. It never deletes or changes the original study evidence.

Run the printed dry-run command from the new directory, using the original activated verified interpreter. Then execute the printed full-study command if retraining is intended. New runs receive their own IDs, source commit and index. A missing Git author identity stops the commit; configure it in that new repository before proceeding.

This helper supports training reproduction. Audit newly trained checkpoints before assessing them. Reusing the published reserved seeds is a reproducibility check, not a fresh independent validation set. Changed task/hyperparameter/device experiments require a new documented protocol version; do not edit the completed evidence release in place.

## Paper rebuild

The Overleaf-ready project lives under `paper/`. Compile `main.tex` for the MotherLand research edition or `submission.tex` for the unbranded IEEE conference layout. The source uses `IEEEtran` with Letter paper, two columns and 10-point body text. Branding does not alter the class geometry.

The delivered PDFs were compiled and inspected with Tectonic. Standard pdfLaTeX/Overleaf-compatible source is supplied; no claim of a particular venue's submission approval or peer review is made. Venue-specific page limits, anonymity, headers and metadata must be matched separately.

## Preserved original project

`python scripts/organize_originals.py` verifies and copies all 26 original artifacts to `artifacts/original/`. Source bytes are preserved; copied file permissions are normalized to ordinary nonexecutable files. The untouched local `archive/original-project/` remains excluded from Git. The organized manifest records every mapping and hash.

Historical images have no supplied raw numerical logs/checkpoints. Re-running historical code would be a new reproduction attempt, not recovery of missing original measurements. The corrected implementation and its results remain separate.
