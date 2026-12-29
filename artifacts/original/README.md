# DQN on 3×4 Gridworld (PyTorch, VS Code-ready)

This is a clean, class-based template to train a Deep Q-Network (DQN) on the classic 3×4 Gridworld
with stochastic transitions (intended=0.8, left=0.1, right=0.1), terminal rewards +1/-1 and per-step cost -0.04.

## Quickstart

```bash
# 1) Create a virtual environment (Windows PowerShell)
python -m venv .venv
. .venv/Scripts/Activate.ps1

# macOS/Linux
python3 -m venv .venv
source .venv/bin/activate

# 2) Install deps
pip install -r requirements.txt

# 3) Train
python -m src.main

# 4) See plots
# - plots/loss_curve.png
# - plots/return_curve.png

# 5) Evaluate greedy policy & save an optimal-path rollout
python -m src.evaluate
```

Open this folder in VS Code, select the `.venv` Python interpreter, and press F5 (Python debug) to run `src/main.py`,
or use the Run/Debug configuration in `.vscode/launch.json`.

## Files
- `src/gridworld.py` — 3×4 Gridworld env (stochastic).
- `src/networks.py` — Q-network (MLP).
- `src/replay_buffer.py` — Experience replay.
- `src/agent.py` — DQNAgent (ε-greedy, target net, updates).
- `src/trainer.py` — Training loop, evaluation, logging.
- `src/config.py` — Centralized hyperparameters.
- `src/utils.py` — Seeding, plotting, epsilon schedules.
- `src/main.py` — Entry point for training.
- `src/evaluate.py` — Rollouts with greedy policy, prints policy arrows and a sample path.
- `requirements.txt` — Minimal deps.
- `.vscode/launch.json` — Debug config for VS Code.

## Notes
- Grid coordinates: rows 0..2 (top to bottom), cols 0..3 (left to right).
- Terminal states: (0,3)=+1, (1,3)=-1. Wall at (1,1). Start default (2,0).
- Actions: 0=UP, 1=RIGHT, 2=DOWN, 3=LEFT.
- Stochastic slips: left/right are relative to intended action.
