from dataclasses import dataclass

@dataclass
class Config:
    # Env (Zero-Based Indexing)
    rows: int = 3
    cols: int = 4
    step_cost: float = -0.04
    terminal_pos_rew = (0, 3)  # +1 terminal at top-right
    terminal_pos_pen = (1, 3)  # -1 terminal just below it
    wall_pos = (1, 1)  # wall in the middle row, 2nd column
    start_pos = (2, 0)  # start at bottom-left
    slip_probs = (0.8, 0.1, 0.1)  # intended, left, right
    max_steps_per_episode: int = 200

    # Training
    total_steps: int = 40000
    warmup_steps: int = 200
    gamma: float = 0.99
    lr: float = 3e-4
    batch_size: int = 64
    target_sync_every: int = 200
    replay_capacity: int = 50000
    eval_every: int = 1000
    eval_episodes: int = 30

    # Exploration
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 30000

    # Network
    hidden_sizes = (64, 64)

    # Evaluation Controls
    use_eval_env: bool = True
    eval_slip_probs = (1.0, 0.0, 0.0)  # no slip during eval

    # Repro
    seed: int = 7
