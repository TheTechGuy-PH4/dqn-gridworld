"""Independent navigation evaluation; no live training environment is accepted."""
from __future__ import annotations
import math
from numbers import Real
import numpy as np
from .environment import GridSpec, GridWorld, checked_integer


def greedy_policy(q_function):
    """Wrap a pure obs -> four action values function; ties select first action.

    For a neural model, the caller must use inference/evaluation mode and avoid
    updating parameters or consuming a training exploration RNG in q_function.
    """
    def policy(observation):
        values = np.asarray(q_function(observation), dtype=np.float64)
        if values.shape != (4,) or not np.isfinite(values).all():
            raise ValueError('Policy must supply four finite action values.')
        return int(values.argmax())
    return policy


def summarize_episodes(episodes):
    if not episodes:
        raise ValueError('At least one episode is required.')
    valid = {'goal', 'negative_terminal', 'timeout'}
    if any(e['outcome'] not in valid for e in episodes):
        raise ValueError('Unknown episode outcome.')
    successful = [e['steps'] for e in episodes if e['outcome'] == 'goal']
    return {
        'episodes': len(episodes),
        'goal_arrival_rate': sum(e['outcome'] == 'goal' for e in episodes) / len(episodes),
        'negative_terminal_rate': sum(e['outcome'] == 'negative_terminal' for e in episodes) / len(episodes),
        'timeout_rate': sum(e['outcome'] == 'timeout' for e in episodes) / len(episodes),
        'mean_episode_return': float(np.mean([e['episode_return'] for e in episodes])),
        'mean_discounted_return': float(np.mean([e['discounted_return'] for e in episodes])),
        'mean_episode_steps_all_outcomes': float(np.mean([e['steps'] for e in episodes])),
        'mean_steps_successful_episodes': float(np.mean(successful)) if successful else None,
        'mean_blocked_moves_per_episode': float(np.mean([e['blocked_moves'] for e in episodes])),
    }


def evaluate_policy(policy, *, spec=None, scenario_seeds, max_steps=200,
                    gamma=0.99, record_trajectories=False):
    """Assess a policy using a fresh environment for each supplied scenario seed.

    Scenario seeds determine movement randomness, not policy exploration. Supply a
    pure policy for greedy evaluation. A random-policy baseline must own a separate
    explicitly recorded RNG. Episode time limits are truncations; they are not
    negative terminal states or new terminal transitions in the underlying task.
    """
    spec = GridSpec() if spec is None else spec
    max_steps = checked_integer(max_steps, 'max_steps', 1)
    if (isinstance(gamma, bool) or not isinstance(gamma, Real)
            or not math.isfinite(gamma) or not 0 <= gamma <= 1):
        raise ValueError('gamma must lie in [0, 1].')
    seeds = [checked_integer(s, 'scenario_seed') for s in scenario_seeds]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Provide at least one unique scenario seed; duplicates are not allowed.')
    episodes = []
    for index, seed in enumerate(seeds):
        env = GridWorld(spec, seed=seed)
        observation = env.reset()
        total = 0.0
        discounted = 0.0
        blocked = 0
        trajectory = []
        terminal = False
        for step in range(1, max_steps + 1):
            previous = env.state
            action = policy(observation)
            observation, reward, terminal, info = env.step(action)
            total += reward
            discounted += gamma ** (step - 1) * reward
            blocked += int(info['blocked_move'])
            if record_trajectories:
                trajectory.append({
                    'from': list(previous), 'to': list(env.state),
                    'intended_action': int(action), 'actual_action': info['actual_action'],
                    'reward': reward, 'terminal': terminal,
                })
            if terminal:
                break
        outcome = 'timeout'
        if terminal:
            outcome = 'goal' if env.state == spec.terminal_pos_rew else 'negative_terminal'
        record = {
            'episode_id': index, 'scenario_seed': seed,
            'start_pos': list(spec.start_pos), 'end_pos': list(env.state),
            'outcome': outcome, 'terminated': terminal,
            'truncated': not terminal, 'steps': step,
            'episode_return': total, 'discounted_return': discounted,
            'blocked_moves': blocked,
        }
        if record_trajectories:
            record['trajectory'] = trajectory
        episodes.append(record)
    return {
        'grid': spec.to_dict(), 'max_steps': max_steps, 'gamma': float(gamma),
        'scenario_seeds': seeds, 'episodes': episodes,
        'summary': summarize_episodes(episodes),
    }
