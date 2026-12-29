from __future__ import annotations
import numpy as np
import torch
from dataclasses import dataclass
from typing import Callable, Dict, Any

from .replay_buffer import ReplayBuffer
from .utils import LinearEpsilon, set_seed, plot_curves
from .agent import DQNAgent

@dataclass
class TrainLogs:
    steps: list
    losses: list
    eval_returns: list
    eval_steps: list

class Trainer:
    def __init__(self, env, cfg, make_agent: Callable[[], DQNAgent]):
        set_seed(cfg.seed)
        self.env = env
        self.cfg = cfg
        self.agent = make_agent()

        self.replay = ReplayBuffer(cfg.replay_capacity, env.n_states)
        self.eps_sched = LinearEpsilon(cfg.eps_start, cfg.eps_end, cfg.eps_decay_steps)

        self.logs = TrainLogs(steps=[], losses=[], eval_returns=[], eval_steps=[])

    def run(self):
        obs = self.env.reset()
        done = False
        episode_steps = 0
        total_reward = 0.0

        for step in range(1, self.cfg.total_steps + 1):
            eps = self.eps_sched.value(step)
            action = self.agent.act(obs, eps)
            next_obs, reward, done, _ = self.env.step(action)
            self.replay.add(obs, action, reward, next_obs, float(done))

            obs = next_obs
            episode_steps += 1
            total_reward += reward

            if done or episode_steps >= self.cfg.max_steps_per_episode:
                obs = self.env.reset()
                done = False
                episode_steps = 0
                total_reward = 0.0

            # train
            if step > self.cfg.warmup_steps and len(self.replay) >= self.cfg.batch_size:
                batch = self.replay.sample(self.cfg.batch_size)
                loss = self.agent.train_step(batch, self.agent.target, self.cfg.gamma)
                self.logs.steps.append(step)
                self.logs.losses.append(loss)

            # target sync
            if step % self.cfg.target_sync_every == 0:
                self.agent.sync_target()

            # evaluate
            if step % self.cfg.eval_every == 0:
                avg_ret = self.evaluate_greedy(self.cfg.eval_episodes)
                self.logs.eval_steps.append(step)
                self.logs.eval_returns.append(avg_ret)
                print(f"Step {step:6d} | Eval avg return: {avg_ret:.3f}")

        return self.logs

    def evaluate_greedy(self, episodes: int):
        total = 0.0
        for _ in range(episodes):
            obs = self.env.reset()
            done = False
            ep_ret = 0.0
            steps = 0
            while not done and steps < self.cfg.max_steps_per_episode:
                a = self.agent.act(obs, eps=0.0)
                obs, r, done, _ = self.env.step(a)
                ep_ret += r
                steps += 1
            total += ep_ret
        return total / episodes

    def save_curves(self, outdir: str):
        plot_curves(self.logs)
