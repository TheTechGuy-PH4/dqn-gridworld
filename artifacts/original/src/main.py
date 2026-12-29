from __future__ import annotations
import numpy as np
from .config import Config
from .gridworld import Gridworld3x4, GridSpec
from .trainer import Trainer
from .agent import DQNAgent

def build_env(cfg: Config):
    spec = GridSpec(
        rows=cfg.rows, cols=cfg.cols, step_cost=cfg.step_cost,
        terminal_pos_rew=cfg.terminal_pos_rew,
        terminal_pos_pen=cfg.terminal_pos_pen,
        wall_pos=cfg.wall_pos,
        slip_probs=cfg.slip_probs,
        start_pos=cfg.start_pos,
    )
    return Gridworld3x4(spec)

def main():
    cfg = Config()
    env = build_env(cfg)
    def make_agent():
        return DQNAgent(
            obs_dim=env.n_states,
            n_actions=env.n_actions,
            hidden_sizes=cfg.hidden_sizes,
            lr=cfg.lr,
            gamma=cfg.gamma,
        )
    trainer = Trainer(env, cfg, make_agent)
    logs = trainer.run()
    trainer.save_curves("plots")
    print("Done. Plots saved under plots/.")

if __name__ == "__main__":
    main()
