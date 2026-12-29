"""Known-model planning and exact finite-cap expectations for stationary policies.

'Exact' means summing the declared transition model, rather than estimating from
sampled episodes. Computation uses float64, not symbolic arithmetic.
"""
from dataclasses import dataclass
import math
from numbers import Real
import numpy as np
from .environment import GridSpec, GridWorld, checked_integer


def checked_discount(gamma):
    if isinstance(gamma, bool) or not isinstance(gamma, Real) or not math.isfinite(gamma) or not 0 <= gamma < 1:
        raise ValueError('Require finite 0 <= gamma < 1.')
    return float(gamma)


@dataclass(frozen=True)
class TransitionModel:
    spec: GridSpec
    states: tuple
    transitions: np.ndarray
    expected_rewards: np.ndarray
    goal_arrival: np.ndarray
    negative_arrival: np.ndarray
    blocked_moves: np.ndarray


def build_model(spec=None):
    spec = GridSpec() if spec is None else spec
    env = GridWorld(spec)
    states = env.decision_states
    indices = {state: i for i, state in enumerate(states)}
    count = len(states)
    transitions = np.zeros((count, 4, count), dtype=np.float64)
    rewards = np.zeros((count, 4), dtype=np.float64)
    goals, negatives, blocked = (np.zeros_like(rewards) for _ in range(3))
    for i, position in enumerate(states):
        for action in range(4):
            for probability, nxt, reward, terminal in env.transition_distribution(position, action):
                rewards[i, action] += probability * reward
                blocked[i, action] += probability * (nxt == position)
                if terminal:
                    if nxt == spec.terminal_pos_rew:
                        goals[i, action] += probability
                    else:
                        negatives[i, action] += probability
                else:
                    transitions[i, action, indices[nxt]] += probability
    if not np.allclose(transitions.sum(axis=2) + goals + negatives, 1., atol=1e-14, rtol=0):
        raise RuntimeError('Transition model does not conserve probability.')
    # Protect the returned model against accidental in-place mutation.
    for array in (transitions, rewards, goals, negatives, blocked):
        array.flags.writeable = False
    return TransitionModel(spec, states, transitions, rewards, goals, negatives, blocked)


def policy_probabilities(model, policy):
    """Accept nine deterministic actions, or a state-by-action probability matrix."""
    candidate = np.asarray(policy)
    n = len(model.states)
    if candidate.shape == (n,):
        if not np.issubdtype(candidate.dtype, np.integer) or np.issubdtype(candidate.dtype, np.bool_):
            raise ValueError('Deterministic policies must contain integer actions.')
        if np.any(candidate < 0) or np.any(candidate > 3):
            raise ValueError('Actions must lie in [0, 3].')
        return np.eye(4, dtype=np.float64)[candidate]
    if candidate.shape != (n, 4):
        raise ValueError('Policy must contain one action or four probabilities per decision state.')
    probability = np.asarray(candidate, dtype=np.float64)
    if not np.isfinite(probability).all() or np.any(probability < 0) or np.any(probability > 1):
        raise ValueError('Policy probabilities must lie in [0, 1].')
    if not np.allclose(probability.sum(axis=1), 1., atol=1e-12, rtol=0):
        raise ValueError('Policy rows must sum to one.')
    return probability.copy()


def value_iteration(model, gamma=.99, *, tolerance=1e-12, max_iterations=100000):
    gamma = checked_discount(gamma)
    if not isinstance(tolerance, Real) or not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError('tolerance must be finite and positive.')
    max_iterations = checked_integer(max_iterations, 'max_iterations', 1)
    values = np.zeros(len(model.states), dtype=np.float64)
    for iteration in range(1, max_iterations + 1):
        action_values = model.expected_rewards + gamma * np.einsum('sak,k->sa', model.transitions, values)
        revised = action_values.max(axis=1)
        change = float(np.max(np.abs(revised - values)))
        values = revised
        if change <= tolerance:
            break
    else:
        raise RuntimeError('Value iteration did not converge within the declared iteration limit.')
    action_values = model.expected_rewards + gamma * np.einsum('sak,k->sa', model.transitions, values)
    residual = float(np.max(np.abs(values - action_values.max(axis=1))))
    return {
        'states': [list(s) for s in model.states], 'gamma': gamma,
        'iterations': iteration, 'tolerance': float(tolerance),
        'bellman_residual': residual,
        'value_error_bound_from_residual': residual / (1 - gamma),
        'values': values.tolist(), 'action_values': action_values.tolist(),
        'greedy_actions': action_values.argmax(axis=1).tolist(),
        'objective': 'stationary infinite-horizon discounted reward',
        'numeric_precision': 'float64',
    }


def evaluate_model_policy(model, policy, *, gamma=.99, max_steps=200):
    """Exact-model expected outcomes for a stationary policy under a step cap.

    Success-step averages condition on successful arrival. All-outcome episode
    lengths include timeouts. Infinite-horizon discounted value is also reported,
    even when a policy can remain in a nonterminal class forever.
    """
    gamma = checked_discount(gamma)
    max_steps = checked_integer(max_steps, 'max_steps', 1)
    pi = policy_probabilities(model, policy)
    matrix = np.einsum('sa,sak->sk', pi, model.transitions)
    reward = np.sum(pi * model.expected_rewards, axis=1)
    goal_one = np.sum(pi * model.goal_arrival, axis=1)
    negative_one = np.sum(pi * model.negative_arrival, axis=1)
    blocked_one = np.sum(pi * model.blocked_moves, axis=1)
    stationary_values = np.linalg.solve(np.eye(len(model.states)) - gamma * matrix, reward)
    goal, negative, length, success_length_mass, returns, discounted, blocked = (
        np.zeros(len(model.states), dtype=np.float64) for _ in range(7))
    survival = np.ones(len(model.states), dtype=np.float64)
    for _ in range(max_steps):
        success_length_mass = goal_one + matrix @ (success_length_mass + goal)
        goal = goal_one + matrix @ goal
        negative = negative_one + matrix @ negative
        length = 1 + matrix @ length
        returns = reward + matrix @ returns
        discounted = reward + gamma * matrix @ discounted
        blocked = blocked_one + matrix @ blocked
        survival = matrix @ survival
    start = model.states.index(model.spec.start_pos)
    probabilities = np.array([goal[start], negative[start], survival[start]])
    if (np.any(probabilities < -1e-12) or np.any(probabilities > 1 + 1e-12)
            or not np.isclose(probabilities.sum(), 1., atol=1e-10, rtol=0)):
        raise RuntimeError('Computed outcome probabilities are inconsistent.')
    probabilities = np.clip(probabilities, 0., 1.)
    summary = {
        'goal_arrival_rate': float(probabilities[0]),
        'negative_terminal_rate': float(probabilities[1]),
        'timeout_rate': float(probabilities[2]),
        'mean_episode_return': float(returns[start]),
        'mean_discounted_return': float(discounted[start]),
        'mean_episode_steps_all_outcomes': float(length[start]),
        'mean_steps_successful_episodes': float(success_length_mass[start] / goal[start]) if goal[start] > 0 else None,
        'mean_blocked_moves_per_episode': float(blocked[start]),
    }
    return {
        'calculation': 'exact-model expectation using float64; no sampled episodes',
        'sampled_episodes': 0, 'start_pos': list(model.spec.start_pos),
        'gamma': gamma, 'max_steps': max_steps, 'summary': summary,
        'stationary_discounted_value_from_start': float(stationary_values[start]),
        'stationary_discounted_values': stationary_values.tolist(),
    }


def policy_callback(model, policy):
    """Pure lookup policy for an explicitly deterministic action vector."""
    probabilities = policy_probabilities(model, policy)
    if not np.all((probabilities == 0) | (probabilities == 1)):
        raise ValueError('Lookup callback requires a deterministic policy.')
    action_by_cell = {r * model.spec.cols + c: int(probabilities[i].argmax())
                      for i, (r, c) in enumerate(model.states)}
    def act(observation):
        observation = np.asarray(observation)
        if (observation.shape != (model.spec.rows * model.spec.cols,)
                or not np.isfinite(observation).all() or np.count_nonzero(observation) != 1
                or observation.max() != 1):
            raise ValueError('Expected a one-hot grid observation.')
        index = int(observation.argmax())
        if index not in action_by_cell:
            raise ValueError('Policy requested for a terminal or wall cell.')
        return action_by_cell[index]
    return act
