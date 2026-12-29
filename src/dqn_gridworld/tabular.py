"""Tabular Q-learning reference using direct online updates and private RNGs."""
from __future__ import annotations
import argparse
from copy import deepcopy
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import numpy as np
from .config import TrainConfig
from .environment import GridSpec, GridWorld, checked_integer
from .evaluation import evaluate_policy
from .records import initialize_run, json_digest, write_csv, write_json


@dataclass(frozen=True)
class TabularConfig:
    grid: GridSpec = field(default_factory=GridSpec)
    seed: int = 7
    total_steps: int = 40000
    alpha: float = 0.1
    gamma: float = 0.99
    eval_every: int = 1000
    eval_episodes: int = 30
    evaluation_seed_start: int = 100000
    max_steps_per_episode: int = 200
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 30000

    def __post_init__(self):
        # Reuse the already tested common-setting validation without any neural
        # framework import or unused network parameters in serialized baseline config.
        common = TrainConfig(grid=self.grid, seed=self.seed, total_steps=self.total_steps,
            warmup_steps=0, batch_size=1, replay_capacity=1, gamma=self.gamma,
            eval_every=self.eval_every, eval_episodes=self.eval_episodes,
            evaluation_seed_start=self.evaluation_seed_start,
            max_steps_per_episode=self.max_steps_per_episode,
            eps_start=self.eps_start, eps_end=self.eps_end, eps_decay_steps=self.eps_decay_steps)
        for name in ('seed', 'total_steps', 'gamma', 'eval_every', 'eval_episodes',
                     'evaluation_seed_start', 'max_steps_per_episode', 'eps_start',
                     'eps_end', 'eps_decay_steps'):
            object.__setattr__(self, name, getattr(common, name))
        if isinstance(self.alpha, bool) or not np.isfinite(self.alpha) or not 0 < self.alpha <= 1:
            raise ValueError('alpha must be finite and in (0, 1].')
        object.__setattr__(self, 'alpha', float(self.alpha))

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, values):
        if not isinstance(values, dict):
            raise ValueError('Configuration must be a JSON object.')
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f'Unknown tabular settings: {sorted(unknown)}')
        values = dict(values)
        if 'grid' in values:
            values['grid'] = GridSpec.from_dict(values['grid'])
        return cls(**values)

    def epsilon(self, step):
        checked_integer(step, 'step')
        return self.eps_start + min(step / self.eps_decay_steps, 1.) * (self.eps_end - self.eps_start)

    def smoke(self):
        return replace(self, total_steps=256, eval_every=128, eval_episodes=4,
                       max_steps_per_episode=50, eps_decay_steps=200)


class TabularAgent:
    def __init__(self, obs_dim=12, n_actions=4, *, alpha=.1, gamma=.99, action_seed=0):
        self.obs_dim = checked_integer(obs_dim, 'obs_dim', 1)
        self.n_actions = checked_integer(n_actions, 'n_actions', 1)
        if not np.isfinite(alpha) or not 0 < alpha <= 1 or not np.isfinite(gamma) or not 0 <= gamma < 1:
            raise ValueError('Invalid alpha or gamma.')
        self.alpha, self.gamma = float(alpha), float(gamma)
        self.q = np.zeros((obs_dim, n_actions), dtype=np.float64)
        self.action_rng = np.random.default_rng(checked_integer(action_seed, 'action_seed'))
        self.updates = 0

    def state_index(self, observation):
        obs = np.asarray(observation)
        if (obs.shape != (self.obs_dim,) or not np.isfinite(obs).all()
                or np.count_nonzero(obs) != 1 or obs.max() != 1):
            raise ValueError('Expected a one-hot grid observation.')
        return int(obs.argmax())

    def greedy_action(self, observation):
        return int(self.q[self.state_index(observation)].argmax())

    def act(self, observation, epsilon):
        self.state_index(observation)
        if not np.isfinite(epsilon) or not 0 <= epsilon <= 1:
            raise ValueError('epsilon must lie in [0, 1].')
        if epsilon > 0 and self.action_rng.random() < epsilon:
            return int(self.action_rng.integers(self.n_actions))
        return self.greedy_action(observation)

    def train_step(self, observation, action, reward, next_observation, *, terminated, truncated):
        state, nxt = self.state_index(observation), self.state_index(next_observation)
        action = checked_integer(action, 'action')
        if action >= self.n_actions or not np.isfinite(reward):
            raise ValueError('Invalid action or reward.')
        if not isinstance(terminated, bool) or not isinstance(truncated, bool) or (terminated and truncated):
            raise ValueError('Invalid episode flags.')
        target = float(reward) + (0. if terminated else self.gamma * self.q[nxt].max())
        td_error = float(target - self.q[state, action])
        self.q[state, action] += self.alpha * td_error
        if not np.isfinite(self.q[state, action]):
            raise FloatingPointError('Non-finite table value.')
        self.updates += 1
        return td_error

    def save_checkpoint(self, path, *, metadata):
        metadata = json.loads(json.dumps(metadata, allow_nan=False))
        path = Path(path)
        temporary = path.with_name(path.name + '.tmp')
        with temporary.open('wb') as output:
            np.savez_compressed(output, schema_version=np.array(1), q=self.q,
                alpha=np.array(self.alpha), gamma=np.array(self.gamma),
                updates=np.array(self.updates), metadata=np.array(json.dumps(metadata)))
        temporary.replace(path)

    @classmethod
    def load_checkpoint(cls, path):
        with np.load(path, allow_pickle=False) as saved:
            if saved['schema_version'].item() != 1:
                raise ValueError('Unsupported checkpoint schema.')
            q = saved['q'].copy()
            if q.ndim != 2 or not np.isfinite(q).all():
                raise ValueError('Malformed action-value table.')
            agent = cls(*q.shape, alpha=float(saved['alpha'].item()), gamma=float(saved['gamma'].item()))
            agent.q[:] = q
            agent.updates = checked_integer(saved['updates'].item(), 'updates')
            metadata = json.loads(saved['metadata'].item())
        return agent, metadata


def monitor(env, agent, observation, cfg):
    before = (env.state, deepcopy(env.rng.bit_generator.state),
              deepcopy(agent.action_rng.bit_generator.state), agent.updates)
    q, obs = agent.q.copy(), observation.copy()
    report = evaluate_policy(agent.greedy_action, spec=cfg.grid,
        scenario_seeds=range(cfg.evaluation_seed_start, cfg.evaluation_seed_start + cfg.eval_episodes),
        max_steps=cfg.max_steps_per_episode, gamma=cfg.gamma)
    after = (env.state, env.rng.bit_generator.state, agent.action_rng.bit_generator.state, agent.updates)
    if before != after or not np.array_equal(q, agent.q) or not np.array_equal(obs, observation):
        raise RuntimeError('Tabular monitoring changed training state.')
    if not np.array_equal(observation, env.observation()):
        raise RuntimeError('Cached training observation is inconsistent.')
    return report


def train_tabular(cfg, *, root, mode='full'):
    if mode not in ('smoke', 'full'):
        raise ValueError('mode must be smoke or full.')
    destination, record = initialize_run(root, 'tabular', cfg.to_dict(), mode)
    print(f'Run folder: {destination}', flush=True)
    begin = time.perf_counter()
    children = np.random.SeedSequence(cfg.seed).spawn(4)
    # Match DQN's environment and exploration seed derivation. Its other two
    # streams are absent because tabular Q-learning uses no replay/random weights.
    seeds = dict(zip(('environment', 'exploration'),
                     (int(child.generate_state(1)[0]) for child in children[:2])))
    record.update(training_seed=cfg.seed, stream_seeds=seeds, algorithm='online tabular Q-learning',
                  precision='float64', diagnostic_only=mode == 'smoke',
                  checkpoint_selection='maximum monitoring mean_discounted_return; earliest tie')
    write_json(destination / 'run.json', record)
    try:
        env = GridWorld(cfg.grid, seed=seeds['environment'])
        agent = TabularAgent(env.n_states, alpha=cfg.alpha, gamma=cfg.gamma,
                             action_seed=seeds['exploration'])
        observation, ep_steps, ep_return = env.reset(), 0, 0.
        episodes, updates, evaluations = [], [], []
        best_score, best_step, best_report = None, None, None
        for step in range(1, cfg.total_steps + 1):
            if not np.array_equal(observation, env.observation()):
                raise RuntimeError('Cached training observation is inconsistent.')
            action = agent.act(observation, cfg.epsilon(step))
            nxt, reward, terminal, _ = env.step(action)
            ep_steps += 1
            ep_return += reward
            truncated = not terminal and ep_steps >= cfg.max_steps_per_episode
            error = agent.train_step(observation, action, reward, nxt,
                                     terminated=terminal, truncated=truncated)
            updates.append({'step': step, 'td_error': error, 'epsilon': cfg.epsilon(step)})
            observation = nxt
            if terminal or truncated:
                outcome = ('goal' if env.state == cfg.grid.terminal_pos_rew else 'negative_terminal') if terminal else 'timeout'
                episodes.append({'end_step': step, 'steps': ep_steps, 'episode_return': ep_return, 'outcome': outcome})
                observation, ep_steps, ep_return = env.reset(), 0, 0.
            if step % cfg.eval_every == 0 or step == cfg.total_steps:
                report = monitor(env, agent, observation, cfg)
                summary = report['summary']
                evaluations.append({'training_step': step, 'evaluation': report})
                print(f'Step {step} | goal arrivals {summary["goal_arrival_rate"]:.1%} | '
                      f'mean reward {summary["mean_episode_return"]:.4f} | timeouts {summary["timeout_rate"]:.1%}', flush=True)
                score = summary['mean_discounted_return']
                if best_score is None or score > best_score:
                    best_score, best_step, best_report = score, step, report
                    agent.save_checkpoint(destination / 'best.npz', metadata={
                        'run_id': record['run_id'], 'mode': mode, 'training_step': step,
                        'training_config': cfg.to_dict(), 'config_sha256': record['config_sha256'],
                        'checkpoint_role': 'best_monitoring_mean_discounted_return'})
                write_json(destination / 'monitoring-evaluations.json', evaluations)
                write_csv(destination / 'updates.csv', updates, ('step', 'td_error', 'epsilon'))
                write_csv(destination / 'training-episodes.csv', episodes,
                          ('end_step', 'steps', 'episode_return', 'outcome'))
        agent.save_checkpoint(destination / 'last.npz', metadata={
            'run_id': record['run_id'], 'mode': mode, 'training_step': cfg.total_steps,
            'training_config': cfg.to_dict(), 'config_sha256': record['config_sha256'],
            'checkpoint_role': 'last_training_step'})
        restored, metadata = TabularAgent.load_checkpoint(destination / 'best.npz')
        if json_digest(metadata['training_config']) != record['config_sha256']:
            raise RuntimeError('Checkpoint configuration hash differs.')
        restored_report = monitor(env, restored, observation, cfg)
        if restored_report != best_report or metadata['training_step'] != best_step:
            raise RuntimeError('Checkpoint restoration does not reproduce the selected assessment.')
        write_json(destination / 'best-monitoring-evaluation.json', restored_report)
        write_json(destination / 'best-policy.json', [
            {'position': list(pos), 'action_values': restored.q[env.observation(pos).argmax()].tolist(),
             'greedy_action': restored.greedy_action(env.observation(pos))} for pos in env.decision_states])
        write_json(destination / 'metrics.json', {
            'mode': mode, 'selected_training_step': best_step,
            'assessment_role': 'monitoring_used_for_checkpoint_selection',
            'summary': best_report['summary'], 'final_assessment_performed': False,
            'diagnostic_only': mode == 'smoke'})
        record.update(status='completed', selected_training_step=best_step,
                      updates=agent.updates, monitoring_evaluations=len(evaluations),
                      completed_training_episodes=len(episodes), unfinished_training_episode_steps=ep_steps,
                      checkpoint_restoration_verified=True, elapsed_seconds=time.perf_counter()-begin,
                      completed_utc=datetime.now(timezone.utc).isoformat())
        write_json(destination / 'run.json', record)
        print(f'Selected training step: {best_step}', flush=True)
        print('Final policy assessment was not performed.', flush=True)
        print('TABULAR SMOKE CHECK PASSED; diagnostic only.' if mode == 'smoke' else 'Full tabular training and monitoring completed.', flush=True)
        return destination
    except Exception as error:
        record.update(status='failed', failure_type=type(error).__name__, failure=str(error),
                      elapsed_seconds=time.perf_counter()-begin)
        write_json(destination / 'run.json', record)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/tabular.json')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    cfg = TabularConfig.from_dict(json.loads(Path(args.config).read_text(encoding='utf-8')))
    if args.smoke:
        cfg = cfg.smoke()
    train_tabular(cfg, root=Path.cwd(), mode='smoke' if args.smoke else 'full')


if __name__ == '__main__':
    main()
