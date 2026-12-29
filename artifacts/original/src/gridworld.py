from __future__ import annotations
import numpy as np
from dataclasses import dataclass

UP, RIGHT, DOWN, LEFT = 0, 1, 2, 3
ACTIONS = (UP, RIGHT, DOWN, LEFT)
ACTION_VEC = {
    UP: (-1, 0),
    RIGHT: (0, 1),
    DOWN: (1, 0),
    LEFT: (0, -1),
}

@dataclass
class GridSpec:
    rows: int
    cols: int
    step_cost: float
    terminal_pos_rew: tuple[int,int]
    terminal_pos_pen: tuple[int,int]
    wall_pos: tuple[int,int]
    slip_probs: tuple[float,float,float]  # intended, left, right
    start_pos: tuple[int,int]

class Gridworld3x4:
    """3x4 stochastic Gridworld per R&N style.
    Coordinates: row 0 at top, col 0 at left.
    Terminal +1 at (0,3), terminal -1 at (1,3), wall at (1,1).
    """
    def __init__(self, spec: GridSpec):
        self.spec = spec
        self.rng = np.random.RandomState(0)
        self.state = spec.start_pos

        self.terminals = {
            spec.terminal_pos_rew: 1.0,
            spec.terminal_pos_pen: -1.0
        }

    @property
    def n_states(self) -> int:
        return self.spec.rows * self.spec.cols

    @property
    def n_actions(self) -> int:
        return 4

    def reset(self, start_pos=None):
        self.state = start_pos if start_pos is not None else self.spec.start_pos
        return self._state_to_obs(self.state)

    def step(self, action: int):
        # If in terminal, stay and return reward 0 (episode should be done externally)
        if self.is_terminal(self.state):
            obs = self._state_to_obs(self.state)
            return obs, 0.0, True, {}

        # Sample actual move from slip model
        a = self._slip(action)

        next_state = self._move(self.state, a)
        reward, done = self._reward_done(next_state)
        if not done:
            reward = reward + self.spec.step_cost  # per-step cost on nonterminal transitions

        self.state = next_state
        obs = self._state_to_obs(self.state)
        return obs, reward, done, {}

    def is_terminal(self, pos) -> bool:
        return pos in self.terminals

    def _reward_done(self, pos):
        if pos in self.terminals:
            return self.terminals[pos], True
        return 0.0, False

    def _inside(self, r, c):
        return (0 <= r < self.spec.rows) and (0 <= c < self.spec.cols) and (r, c) != self.spec.wall_pos

    def _move(self, pos, action):
        dr, dc = ACTION_VEC[action]
        r, c = pos
        r2, c2 = r + dr, c + dc
        if not self._inside(r2, c2):
            return (r, c)  # bump into wall; stay
        return (r2, c2)

    def _left_of(self, a):
        return {UP: LEFT, RIGHT: UP, DOWN: RIGHT, LEFT: DOWN}[a]

    def _right_of(self, a):
        return {UP: RIGHT, RIGHT: DOWN, DOWN: LEFT, LEFT: UP}[a]

    def _slip(self, intended):
        p_intended, p_left, p_right = self.spec.slip_probs
        r = self.rng.rand()
        if r < p_intended:
            return intended
        elif r < p_intended + p_left:
            return self._left_of(intended)
        else:
            return self._right_of(intended)

    def _state_to_obs(self, pos):
        # One-hot over valid cells excluding the wall position index
        idx = self._pos_to_index(pos)
        vec = np.zeros(self.n_states, dtype=np.float32)
        vec[idx] = 1.0
        return vec

    def _pos_to_index(self, pos):
        r, c = pos
        return r * self.spec.cols + c

    def render_policy(self, q_table_like):
        """Return a grid of arrows for greedy policy from q-values function f(pos)->list[4]."""
        glyph = {UP:'↑', RIGHT:'→', DOWN:'↓', LEFT:'←'}
        grid = []
        for r in range(self.spec.rows):
            row = []
            for c in range(self.spec.cols):
                if (r, c) == self.spec.wall_pos:
                    row.append('█')
                elif (r, c) in self.terminals:
                    row.append(f"{int(self.terminals[(r,c)]):+d}")
                else:
                    q = q_table_like((r,c))
                    a = int(np.argmax(q))
                    row.append(glyph[a])
            grid.append(row)
        return grid
