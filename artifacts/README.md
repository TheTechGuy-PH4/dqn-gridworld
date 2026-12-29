# Original assignment artifacts

Run `python scripts/organize_originals.py` from the repository root to organize all 26 archived course files under `original/`. It verifies their hashes first and preserves file bytes. The editor launch JSON is mapped to `original/editor/launch.json`; its original path is retained in the organized manifest.

The original README and code remain historical artifacts, including audited limitations. Their old evaluation commands do not load a trained checkpoint and should not be used as the revised workflow. Use the root README and `dqn_gridworld` package instead.

The twelve PNG plots are historical images. No raw numerical sweep log or trained model was supplied, so the revision does not infer exact original scores from them or attach historical outputs to revised code.
