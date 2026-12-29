"""Explicit, JSON-serializable DQN experiment configuration."""
from dataclasses import asdict, dataclass, field, fields, replace
from numbers import Real
import math
from .environment import GridSpec, checked_integer


@dataclass(frozen=True)
class TrainConfig:
    grid: GridSpec = field(default_factory=GridSpec)
    seed: int = 7
    total_steps: int = 40000
    warmup_steps: int = 200
    gamma: float = 0.99
    lr: float = 0.0003
    batch_size: int = 64
    target_sync_every: int = 200
    replay_capacity: int = 50000
    eval_every: int = 1000
    eval_episodes: int = 30
    evaluation_seed_start: int = 100000
    max_steps_per_episode: int = 200
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 30000
    hidden_sizes: tuple[int, ...] = (64, 64)
    device: str = 'cpu'
    torch_num_threads: int = 1
    deterministic: bool = True

    def __post_init__(self):
        if not isinstance(self.grid, GridSpec):
            raise ValueError('grid must be a GridSpec.')
        for name in ('seed', 'warmup_steps', 'evaluation_seed_start'):
            object.__setattr__(self, name, checked_integer(getattr(self, name), name))
        for name in ('total_steps', 'batch_size', 'target_sync_every', 'replay_capacity',
                     'eval_every', 'eval_episodes', 'max_steps_per_episode',
                     'eps_decay_steps', 'torch_num_threads'):
            object.__setattr__(self, name, checked_integer(getattr(self, name), name, 1))
        if self.replay_capacity < self.batch_size:
            raise ValueError('replay_capacity must be at least batch_size.')
        if self.warmup_steps >= self.total_steps:
            raise ValueError('total_steps must exceed warmup_steps.')
        if self.eval_every > self.total_steps:
            raise ValueError('At least one monitoring evaluation must occur.')
        for name in ('gamma', 'lr', 'eps_start', 'eps_end'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f'{name} must be finite.')
            object.__setattr__(self, name, float(value))
        if not 0 <= self.gamma < 1 or self.lr <= 0:
            raise ValueError('Require 0 <= gamma < 1 and lr > 0.')
        if not 0 <= self.eps_end <= self.eps_start <= 1:
            raise ValueError('Require 0 <= eps_end <= eps_start <= 1.')
        if not isinstance(self.hidden_sizes, tuple) or not self.hidden_sizes:
            raise ValueError('hidden_sizes must be a nonempty tuple.')
        object.__setattr__(self, 'hidden_sizes', tuple(
            checked_integer(n, 'hidden layer width', 1) for n in self.hidden_sizes))
        if self.device not in ('cpu', 'cuda'):
            raise ValueError('device must be cpu or cuda.')
        if not isinstance(self.deterministic, bool):
            raise ValueError('deterministic must be boolean.')

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, values):
        if not isinstance(values, dict):
            raise ValueError('Training configuration must be a JSON object.')
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f'Unknown training settings: {sorted(unknown)}')
        values = dict(values)
        if 'grid' in values:
            values['grid'] = GridSpec.from_dict(values['grid'])
        if isinstance(values.get('hidden_sizes'), list):
            values['hidden_sizes'] = tuple(values['hidden_sizes'])
        return cls(**values)

    def smoke(self):
        return replace(self, total_steps=256, warmup_steps=32, batch_size=16,
                       replay_capacity=512, target_sync_every=64, eval_every=128,
                       eval_episodes=4, max_steps_per_episode=50, eps_decay_steps=200)

    def epsilon(self, step):
        step = checked_integer(step, 'step')
        fraction = min(step / self.eps_decay_steps, 1.0)
        return self.eps_start + fraction * (self.eps_end - self.eps_start)
