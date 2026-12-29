"""Original plain-DQN architecture with isolated exploration and saved state."""
from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import json
import numpy as np
import torch
from torch import nn
from .environment import checked_integer


class QNetwork(nn.Module):
    def __init__(self, obs_dim=12, n_actions=4, hidden_sizes=(64, 64)):
        super().__init__()
        layers = []
        width = obs_dim
        for hidden in hidden_sizes:
            layers.extend((nn.Linear(width, hidden), nn.ReLU()))
            width = hidden
        layers.append(nn.Linear(width, n_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, observations):
        return self.net(observations)


def bellman_targets(rewards, terminated, next_values, gamma):
    """Time-limit truncations bootstrap; genuine terminal arrivals do not."""
    return rewards + gamma * (~terminated.bool()).to(rewards.dtype) * next_values


class DQNAgent:
    def __init__(self, obs_dim=12, n_actions=4, hidden_sizes=(64, 64), *,
                 lr=0.0003, gamma=0.99, init_seed=0, action_seed=1, device='cpu'):
        self.obs_dim = checked_integer(obs_dim, 'obs_dim', 1)
        self.n_actions = checked_integer(n_actions, 'n_actions', 1)
        self.hidden_sizes = tuple(checked_integer(n, 'hidden width', 1) for n in hidden_sizes)
        if not self.hidden_sizes or not 0 <= gamma < 1 or not np.isfinite(lr) or lr <= 0:
            raise ValueError('Invalid architecture, discount or learning rate.')
        self.lr, self.gamma = float(lr), float(gamma)
        if device not in ('cpu', 'cuda'):
            raise ValueError('device must be cpu or cuda.')
        if device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable; no silent CPU fallback.')
        self.device = torch.device(device)
        self.action_rng = np.random.default_rng(checked_integer(action_seed, 'action_seed'))
        # Linear weights initialize on CPU. Fork and seed only the CPU generator;
        # do not perturb callers' CPU or CUDA random streams.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(checked_integer(init_seed, 'init_seed'))
            self.q = QNetwork(obs_dim, n_actions, self.hidden_sizes)
        self.q = self.q.to(self.device)
        self.target = deepcopy(self.q).to(self.device).eval()
        self.target.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.q.parameters(), lr=self.lr)
        self.updates = 0

    def _observation(self, observation):
        observation = np.asarray(observation, dtype=np.float32)
        if observation.shape != (self.obs_dim,) or not np.isfinite(observation).all():
            raise ValueError('Agent observation is malformed.')
        return observation

    @torch.inference_mode()
    def q_values(self, observation):
        observation = self._observation(observation)
        tensor = torch.as_tensor(observation, device=self.device).unsqueeze(0)
        values = self.q(tensor).squeeze(0).cpu().numpy().copy()
        if not np.isfinite(values).all():
            raise FloatingPointError('Non-finite action values.')
        return values

    def greedy_action(self, observation):
        return int(self.q_values(observation).argmax())

    def act(self, observation, epsilon):
        if not np.isfinite(epsilon) or not 0 <= epsilon <= 1:
            raise ValueError('epsilon must lie in [0, 1].')
        self._observation(observation)
        if epsilon > 0 and self.action_rng.random() < epsilon:
            return int(self.action_rng.integers(self.n_actions))
        return self.greedy_action(observation)

    def train_step(self, batch):
        obs = torch.as_tensor(batch['observations'], dtype=torch.float32, device=self.device)
        nxt = torch.as_tensor(batch['next_observations'], dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(batch['actions'], dtype=torch.long, device=self.device)
        rewards = torch.as_tensor(batch['rewards'], dtype=torch.float32, device=self.device)
        terminal = torch.as_tensor(batch['terminated'], dtype=torch.bool, device=self.device)
        self.q.train()
        prediction = self.q(obs).gather(1, actions[:, None]).squeeze(1)
        with torch.no_grad():
            next_values = self.target(nxt).max(dim=1).values
            targets = bellman_targets(rewards, terminal, next_values, self.gamma)
        loss = nn.functional.mse_loss(prediction, targets)
        if not torch.isfinite(loss).item():
            raise FloatingPointError('Non-finite DQN training loss.')
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all().item()
               for p in self.q.parameters()):
            raise FloatingPointError('Non-finite DQN gradients.')
        self.optimizer.step()
        self.updates += 1
        return float(loss.item())

    def sync_target(self):
        self.target.load_state_dict(self.q.state_dict())

    def save_checkpoint(self, path, *, metadata):
        # JSON normalization prevents non-primitive metadata from entering pickle.
        metadata = json.loads(json.dumps(metadata, allow_nan=False))
        content = {
            'schema_version': 1, 'obs_dim': self.obs_dim, 'n_actions': self.n_actions,
            'hidden_sizes': list(self.hidden_sizes), 'lr': self.lr, 'gamma': self.gamma,
            'online_state': self.q.state_dict(), 'target_state': self.target.state_dict(),
            'optimizer_state': self.optimizer.state_dict(), 'updates': self.updates,
            'metadata': metadata,
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + '.tmp')
        torch.save(content, temporary)
        temporary.replace(path)

    @classmethod
    def load_checkpoint(cls, path, *, device='cpu'):
        content = torch.load(path, map_location=device, weights_only=True)
        if content.get('schema_version') != 1:
            raise ValueError('Unsupported checkpoint schema.')
        agent = cls(content['obs_dim'], content['n_actions'], tuple(content['hidden_sizes']),
                    lr=content['lr'], gamma=content['gamma'], device=device)
        agent.q.load_state_dict(content['online_state'], strict=True)
        agent.target.load_state_dict(content['target_state'], strict=True)
        agent.optimizer.load_state_dict(content['optimizer_state'])
        agent.updates = checked_integer(content['updates'], 'updates')
        agent.q.eval()
        return agent, content['metadata']
