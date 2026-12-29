"""Replay with a private RNG and distinct terminal/truncation flags."""
import numpy as np
from .environment import checked_integer


class ReplayBuffer:
    def __init__(self, capacity, obs_dim, *, seed, n_actions=4):
        self.capacity = checked_integer(capacity, 'capacity', 1)
        self.obs_dim = checked_integer(obs_dim, 'obs_dim', 1)
        self.n_actions = checked_integer(n_actions, 'n_actions', 1)
        self.rng = np.random.default_rng(checked_integer(seed, 'replay_seed'))
        self.observations = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_observations = np.zeros_like(self.observations)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.terminated = np.zeros(capacity, dtype=bool)
        self.truncated = np.zeros(capacity, dtype=bool)
        self.position = 0
        self.size = 0

    def __len__(self):
        return self.size

    def _observation(self, value):
        array = np.asarray(value, dtype=np.float32)
        if array.shape != (self.obs_dim,) or not np.isfinite(array).all():
            raise ValueError('Replay observation has invalid shape or non-finite values.')
        return array

    def add(self, observation, action, reward, next_observation, *, terminated, truncated):
        observation = self._observation(observation)
        next_observation = self._observation(next_observation)
        action = checked_integer(action, 'action')
        if action >= self.n_actions or not np.isfinite(reward):
            raise ValueError('Replay action or reward is invalid.')
        if not isinstance(terminated, bool) or not isinstance(truncated, bool):
            raise ValueError('Episode flags must be booleans.')
        if terminated and truncated:
            raise ValueError('A terminal arrival at the cap is terminal, not truncated.')
        i = self.position
        self.observations[i] = observation
        self.next_observations[i] = next_observation
        self.actions[i], self.rewards[i] = action, reward
        self.terminated[i], self.truncated[i] = terminated, truncated
        self.position = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        batch_size = checked_integer(batch_size, 'batch_size', 1)
        if not self.size:
            raise ValueError('Cannot sample empty replay.')
        indices = self.rng.integers(0, self.size, size=batch_size)
        return {name: getattr(self, name)[indices].copy() for name in (
            'observations', 'actions', 'rewards', 'next_observations', 'terminated', 'truncated')}
