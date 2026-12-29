"""GridWorld task semantics preserved from the original project.

The environment owns a NumPy Generator. It never changes global RNG state.
Episode limits are imposed by the caller, not encoded as terminal states.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass, fields
from numbers import Integral, Real
import math
import numpy as np

UP, RIGHT, DOWN, LEFT = range(4)
ACTION_VECTORS = ((-1, 0), (0, 1), (1, 0), (0, -1))


def checked_integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}.')
    return int(value)


@dataclass(frozen=True)
class GridSpec:
    rows: int = 3
    cols: int = 4
    step_cost: float = -0.04
    terminal_pos_rew: tuple[int, int] = (0, 3)
    terminal_pos_pen: tuple[int, int] = (1, 3)
    wall_pos: tuple[int, int] = (1, 1)
    start_pos: tuple[int, int] = (2, 0)
    slip_probs: tuple[float, float, float] = (0.8, 0.1, 0.1)

    def __post_init__(self):
        object.__setattr__(self, 'rows', checked_integer(self.rows, 'rows', 1))
        object.__setattr__(self, 'cols', checked_integer(self.cols, 'cols', 1))
        if (isinstance(self.step_cost, bool) or not isinstance(self.step_cost, Real)
                or not math.isfinite(self.step_cost) or self.step_cost > 0):
            raise ValueError('step_cost must be finite and nonpositive.')
        names = ('terminal_pos_rew', 'terminal_pos_pen', 'wall_pos', 'start_pos')
        positions = []
        for name in names:
            pos = getattr(self, name)
            if not isinstance(pos, tuple) or len(pos) != 2:
                raise ValueError(f'{name} must be a pair of integer coordinates.')
            r, c = pos
            checked_integer(r, name + '[0]')
            checked_integer(c, name + '[1]')
            if r >= self.rows or c >= self.cols:
                raise ValueError(f'{name} lies outside the grid.')
            pos = (int(r), int(c))
            object.__setattr__(self, name, pos)
            positions.append(pos)
        if len(set(positions)) != len(positions):
            raise ValueError('Start, wall and the two terminals must be distinct.')
        p = self.slip_probs
        if not isinstance(p, tuple) or len(p) != 3:
            raise ValueError('slip_probs must have intended, left, right probabilities.')
        if any(isinstance(x, bool) or not isinstance(x, Real) or
               not math.isfinite(x) or x < 0 or x > 1 for x in p):
            raise ValueError('Each slip probability must be finite and in [0, 1].')
        if not math.isclose(sum(p), 1.0, abs_tol=1e-12, rel_tol=0):
            raise ValueError('Slip probabilities must sum to one.')
        object.__setattr__(self, 'step_cost', float(self.step_cost))
        object.__setattr__(self, 'slip_probs', tuple(float(x) for x in p))

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, values):
        if not isinstance(values, dict):
            raise ValueError('Grid specification must be an object.')
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f'Unknown grid settings: {sorted(unknown)}')
        converted = dict(values)
        for name in ('terminal_pos_rew', 'terminal_pos_pen', 'wall_pos', 'start_pos', 'slip_probs'):
            if isinstance(converted.get(name), list):
                converted[name] = tuple(converted[name])
        return cls(**converted)


class GridWorld:
    def __init__(self, spec: GridSpec | None = None, *, seed: int = 0):
        self.spec = spec if spec is not None else GridSpec()
        if not isinstance(self.spec, GridSpec):
            raise ValueError('spec must be a validated GridSpec.')
        self.rng = np.random.default_rng(checked_integer(seed, 'seed'))
        self.state = self.spec.start_pos

    @property
    def n_states(self):
        return self.spec.rows * self.spec.cols

    @property
    def n_actions(self):
        return 4

    @property
    def decision_states(self):
        return tuple((r, c) for r in range(self.spec.rows) for c in range(self.spec.cols)
                     if (r, c) != self.spec.wall_pos and not self.is_terminal((r, c)))

    def is_terminal(self, pos):
        return pos in (self.spec.terminal_pos_rew, self.spec.terminal_pos_pen)

    def _validate_position(self, pos):
        if not isinstance(pos, tuple) or len(pos) != 2:
            raise ValueError('Position must be a pair of integer coordinates.')
        r, c = pos
        checked_integer(r, 'row')
        checked_integer(c, 'column')
        if r >= self.spec.rows or c >= self.spec.cols or pos == self.spec.wall_pos:
            raise ValueError('Position must be a navigable grid cell.')

    def observation(self, pos=None):
        pos = self.state if pos is None else pos
        self._validate_position(pos)
        obs = np.zeros(self.n_states, dtype=np.float32)
        obs[pos[0] * self.spec.cols + pos[1]] = 1.0
        return obs

    def reset(self, *, start_pos=None):
        start = self.spec.start_pos if start_pos is None else start_pos
        self._validate_position(start)
        if self.is_terminal(start):
            raise ValueError('An episode must start in a nonterminal cell.')
        self.state = start
        return self.observation()

    def _validate_action(self, action):
        action = checked_integer(action, 'action')
        if action >= self.n_actions:
            raise ValueError('Action must be 0, 1, 2 or 3.')
        return action

    def move(self, pos, action):
        self._validate_position(pos)
        action = self._validate_action(action)
        if self.is_terminal(pos):
            return pos
        dr, dc = ACTION_VECTORS[action]
        candidate = (pos[0] + dr, pos[1] + dc)
        r, c = candidate
        if not (0 <= r < self.spec.rows and 0 <= c < self.spec.cols):
            return pos
        return pos if candidate == self.spec.wall_pos else candidate

    def reward_done(self, pos):
        self._validate_position(pos)
        if pos == self.spec.terminal_pos_rew:
            return 1.0, True
        if pos == self.spec.terminal_pos_pen:
            return -1.0, True
        return float(self.spec.step_cost), False

    def transition_distribution(self, pos, action):
        """Exact (probability, next-position, reward, terminal) outcomes.

        Duplicate outcomes (for example multiple blocked moves) are combined.
        This method consumes no RNG state and does not step the environment.
        """
        self._validate_position(pos)
        action = self._validate_action(action)
        if self.is_terminal(pos):
            return ((1.0, pos, 0.0, True),)
        outcomes = {}
        for probability, actual in zip(self.spec.slip_probs, (action, (action - 1) % 4, (action + 1) % 4)):
            if probability == 0:
                continue
            next_pos = self.move(pos, actual)
            reward, terminal = self.reward_done(next_pos)
            key = (next_pos, reward, terminal)
            outcomes[key] = outcomes.get(key, 0.0) + probability
        return tuple((float(p), pos2, rew, done)
                     for (pos2, rew, done), p in sorted(outcomes.items()))

    def step(self, action):
        action = self._validate_action(action)
        if self.is_terminal(self.state):
            return self.observation(), 0.0, True, {
                'already_terminal': True, 'intended_action': action,
                'actual_action': None, 'blocked_move': False,
            }
        sample = self.rng.random()
        p_intended, p_left, _ = self.spec.slip_probs
        actual = action if sample < p_intended else (
            (action - 1) % 4 if sample < p_intended + p_left else (action + 1) % 4)
        previous = self.state
        self.state = self.move(previous, actual)
        reward, terminal = self.reward_done(self.state)
        return self.observation(), reward, terminal, {
            'already_terminal': False, 'intended_action': action,
            'actual_action': actual, 'blocked_move': self.state == previous,
        }
