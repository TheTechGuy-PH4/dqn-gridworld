from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .networks import QNetwork

class DQNAgent:
    def __init__(self, obs_dim: int, n_actions: int, hidden_sizes=(128,128), lr=1e-3, gamma=0.99, device=None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.gamma = gamma
        self.n_actions = n_actions

        self.q = QNetwork(obs_dim, n_actions, hidden_sizes).to(self.device)
        self.target = QNetwork(obs_dim, n_actions, hidden_sizes).to(self.device)
        self.target.load_state_dict(self.q.state_dict())
        self.target.eval()

        self.optim = optim.Adam(self.q.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()

    @torch.no_grad()
    def act(self, obs, eps: float):
        if np.random.rand() < eps:
            return np.random.randint(0, self.n_actions)
        obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        q = self.q(obs_t)
        return int(torch.argmax(q, dim=1).item())

    def train_step(self, batch, target_net, gamma: float):
        obs, actions, rewards, next_obs, dones = batch
        obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device)
        act_t = torch.tensor(actions, dtype=torch.int64, device=self.device).unsqueeze(1)
        rew_t = torch.tensor(rewards, dtype=torch.float32, device=self.device).unsqueeze(1)
        next_t = torch.tensor(next_obs, dtype=torch.float32, device=self.device)
        done_t = torch.tensor(dones, dtype=torch.float32, device=self.device).unsqueeze(1)

        # Q(s,a)
        q_sa = self.q(obs_t).gather(1, act_t)

        # y = r + gamma*(1-done)*max_a' Q_target(s',a')
        with torch.no_grad():
            max_next = target_net(next_t).max(dim=1, keepdim=True)[0]
            y = rew_t + gamma * (1.0 - done_t) * max_next

        loss = self.loss_fn(q_sa, y)

        self.optim.zero_grad()
        loss.backward()
        self.optim.step()
        return float(loss.item())

    def sync_target(self):
        self.target.load_state_dict(self.q.state_dict())

    @torch.no_grad()
    def q_for_pos(self, env, pos):
        obs = env._state_to_obs(pos)
        obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        q = self.q(obs_t).cpu().numpy().squeeze(0)
        return q
