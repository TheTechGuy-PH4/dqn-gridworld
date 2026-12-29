from __future__ import annotations
import numpy as np
from .config import Config
from .gridworld import Gridworld3x4, GridSpec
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

def print_policy(env, agent):
    arrows = env.render_policy(lambda pos: agent.q_for_pos(env, pos))
    print("Greedy policy (learned):")
    for row in arrows:
        print(" ".join(row))

def rollout(env, agent, max_steps=100):
    s = env.reset()
    path = [env.state]
    done = False
    steps = 0
    total = 0.0
    while not done and steps < max_steps:
        a = agent.act(s, eps=0.0)
        s, r, done, _ = env.step(a)
        path.append(env.state)
        total += r
        steps += 1
    return path, total

def main():
    cfg = Config()
    env = build_env(cfg)
    agent = DQNAgent(obs_dim=env.n_states, n_actions=env.n_actions,
                     hidden_sizes=cfg.hidden_sizes, lr=cfg.lr, gamma=cfg.gamma)
    # NOTE: For a real evaluation after training, load saved weights here if you saved them.
    # agent.q.load_state_dict(torch.load("models/dqn.pt"))

    print_policy(env, agent)
    path, ret = rollout(env, agent)
    print("Sample greedy rollout (positions):", path)
    print("Return:", ret)

if __name__ == "__main__":
    main()
