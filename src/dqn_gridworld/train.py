"""Logged plain-DQN training with independent monitoring environments."""
from __future__ import annotations
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
from copy import deepcopy
import csv
from datetime import datetime, timezone
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import subprocess
import time
from uuid import uuid4
import numpy as np
import torch
from .agent import DQNAgent
from .config import TrainConfig
from .environment import GridWorld
from .evaluation import evaluate_policy
from .replay import ReplayBuffer


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def csv_write(path, rows, columns):
    with Path(path).open('w', newline='', encoding='utf-8') as output:
        writer = csv.DictWriter(output, fieldnames=columns, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def source_record(root):
    def git(*arguments):
        result = subprocess.run(['git', *arguments], cwd=root, capture_output=True,
                                text=True, check=False)
        return result.stdout.strip() if result.returncode == 0 else None
    paths = sorted((root / 'src/dqn_gridworld').glob('*.py'))
    return {
        'git_commit': git('rev-parse', 'HEAD'),
        'git_status_before_run': git('status', '--porcelain'),
        'source_sha256': {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in paths},
    }


def collect_transition(env, agent, replay, observation, episode_steps, max_steps, epsilon):
    """Collect from the represented state; store arrival before an episode reset."""
    if not np.array_equal(observation, env.observation()):
        raise RuntimeError('Training observation and environment state are inconsistent.')
    action = agent.act(observation, epsilon)
    next_observation, reward, terminal, info = env.step(action)
    episode_steps += 1
    truncated = not terminal and episode_steps >= max_steps
    replay.add(observation, action, reward, next_observation,
               terminated=terminal, truncated=truncated)
    record = {
        'reward': reward, 'terminated': terminal, 'truncated': truncated,
        'episode_steps': episode_steps, 'end_position': env.state,
        'blocked_move': info['blocked_move'],
    }
    if terminal or truncated:
        return env.reset(), 0, record
    return next_observation, episode_steps, record


def monitoring_evaluation(env, agent, replay, observation, cfg):
    """Verify isolation at each monitoring boundary, not only in unit tests."""
    before = {
        'state': env.state, 'environment_rng': deepcopy(env.rng.bit_generator.state),
        'action_rng': deepcopy(agent.action_rng.bit_generator.state),
        'replay_rng': deepcopy(replay.rng.bit_generator.state),
        'replay_size': len(replay), 'replay_position': replay.position,
    }
    cached = observation.copy()
    weights = [p.detach().clone() for p in agent.q.parameters()]
    was_training = agent.q.training
    agent.q.eval()
    try:
        report = evaluate_policy(
            agent.greedy_action, spec=cfg.grid,
            scenario_seeds=range(cfg.evaluation_seed_start,
                                 cfg.evaluation_seed_start + cfg.eval_episodes),
            max_steps=cfg.max_steps_per_episode, gamma=cfg.gamma,
        )
    finally:
        agent.q.train(was_training)
    after = {
        'state': env.state, 'environment_rng': env.rng.bit_generator.state,
        'action_rng': agent.action_rng.bit_generator.state,
        'replay_rng': replay.rng.bit_generator.state,
        'replay_size': len(replay), 'replay_position': replay.position,
    }
    if before != after or not np.array_equal(observation, cached):
        raise RuntimeError('Monitoring changed live training state or random streams.')
    if not np.array_equal(observation, env.observation()):
        raise RuntimeError('Monitoring invalidated the cached training observation.')
    if any(not torch.equal(old, new) for old, new in zip(weights, agent.q.parameters())):
        raise RuntimeError('Monitoring changed the learned parameters.')
    return report


def train(cfg, *, root, mode='full', requested_config=None):
    root = Path(root).resolve()
    if mode not in ('full', 'smoke'):
        raise ValueError('mode must be full or smoke.')
    if cfg.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable.')
    torch.use_deterministic_algorithms(cfg.deterministic)
    torch.set_num_threads(cfg.torch_num_threads)
    source = source_record(root)
    started = datetime.now(timezone.utc)
    run_id = started.strftime('%Y%m%dT%H%M%SZ') + '-' + mode + '-' + uuid4().hex[:8]
    destination = root / 'results/dqn' / run_id
    destination.mkdir(parents=True, exist_ok=False)
    print(f'Run folder: {destination.relative_to(root)}', flush=True)
    children = np.random.SeedSequence(cfg.seed).spawn(4)
    stream_seeds = dict(zip(('environment', 'exploration', 'replay', 'initialization'),
                            (int(child.generate_state(1)[0]) for child in children)))
    config_hash = json_digest(cfg.to_dict())
    packages = {}
    for name in ('torch', 'numpy', 'matplotlib'):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    record = {
        'schema_version': 1, 'run_id': run_id, 'status': 'running', 'mode': mode,
        'started_utc': started.isoformat(), **source,
        'config_sha256': config_hash, 'training_seed': cfg.seed, 'stream_seeds': stream_seeds,
        'python': platform.python_version(), 'platform': platform.platform(),
        'packages': packages, 'device': str(cfg.device),
        'gpu': torch.cuda.get_device_name(0) if cfg.device == 'cuda' else None,
        'cuda_runtime': torch.version.cuda,
        'deterministic_algorithms_requested': cfg.deterministic,
        'torch_num_threads': cfg.torch_num_threads,
        'checkpoint_selection': 'maximum monitoring mean_discounted_return; earliest tie',
        'bootstrap_at_time_limit': True,
        'final_assessment_performed': False,
        'diagnostic_only': mode == 'smoke',
    }
    if requested_config is not None:
        requested_config = Path(requested_config)
        record['requested_config_sha256'] = hashlib.sha256(requested_config.read_bytes()).hexdigest()
    write_json(destination / 'config.json', cfg.to_dict())
    write_json(destination / 'run.json', record)
    package_inventory = subprocess.run([__import__('sys').executable, '-m', 'pip', 'freeze'],
                                       capture_output=True, text=True, check=False)
    if package_inventory.returncode != 0:
        record.update(status='failed', failure='Could not capture package inventory.')
        write_json(destination / 'run.json', record)
        raise RuntimeError(record['failure'])
    (destination / 'packages.txt').write_text(package_inventory.stdout, encoding='utf-8')
    begin = time.perf_counter()
    losses, episodes, evaluations = [], [], []
    try:
        env = GridWorld(cfg.grid, seed=stream_seeds['environment'])
        agent = DQNAgent(env.n_states, env.n_actions, cfg.hidden_sizes, lr=cfg.lr,
                         gamma=cfg.gamma, init_seed=stream_seeds['initialization'],
                         action_seed=stream_seeds['exploration'], device=cfg.device)
        replay = ReplayBuffer(cfg.replay_capacity, env.n_states, seed=stream_seeds['replay'])
        record['trainable_parameters'] = sum(p.numel() for p in agent.q.parameters())
        print(f'Trainable parameters: {record["trainable_parameters"]}', flush=True)
        observation, episode_steps, episode_return = env.reset(), 0, 0.0
        best_score, best_step, best_report = None, None, None
        for step in range(1, cfg.total_steps + 1):
            observation, episode_steps, transition = collect_transition(
                env, agent, replay, observation, episode_steps,
                cfg.max_steps_per_episode, cfg.epsilon(step))
            episode_return += transition['reward']
            if transition['terminated'] or transition['truncated']:
                outcome = 'timeout'
                if transition['terminated']:
                    outcome = 'goal' if transition['end_position'] == cfg.grid.terminal_pos_rew else 'negative_terminal'
                episodes.append({'end_step': step, 'steps': transition['episode_steps'],
                                 'episode_return': episode_return, 'outcome': outcome})
                episode_return = 0.0
            if step > cfg.warmup_steps and len(replay) >= cfg.batch_size:
                loss = agent.train_step(replay.sample(cfg.batch_size))
                losses.append({'step': step, 'loss': loss, 'epsilon': cfg.epsilon(step)})
            if step % cfg.target_sync_every == 0:
                agent.sync_target()
            if step % cfg.eval_every == 0 or step == cfg.total_steps:
                report = monitoring_evaluation(env, agent, replay, observation, cfg)
                evaluations.append({'training_step': step, 'evaluation': report})
                summary = report['summary']
                score = summary['mean_discounted_return']
                print(f'Step {step} | goal arrivals {summary["goal_arrival_rate"]:.1%} | '
                      f'mean reward {summary["mean_episode_return"]:.4f} | '
                      f'timeouts {summary["timeout_rate"]:.1%}', flush=True)
                if best_score is None or score > best_score:
                    best_score, best_step, best_report = score, step, report
                    agent.save_checkpoint(destination / 'best.pt', metadata={
                        'run_id': run_id, 'mode': mode, 'training_step': step,
                        'config_sha256': config_hash, 'training_config': cfg.to_dict(),
                        'checkpoint_role': 'best_monitoring_mean_discounted_return',
                    })
                # Persist progress at monitoring boundaries, including raw episode outcomes.
                write_json(destination / 'monitoring-evaluations.json', evaluations)
                csv_write(destination / 'loss.csv', losses, ('step', 'loss', 'epsilon'))
                csv_write(destination / 'training-episodes.csv', episodes,
                          ('end_step', 'steps', 'episode_return', 'outcome'))
        agent.save_checkpoint(destination / 'last.pt', metadata={
            'run_id': run_id, 'mode': mode, 'training_step': cfg.total_steps,
            'config_sha256': config_hash, 'training_config': cfg.to_dict(),
            'checkpoint_role': 'last_training_step',
        })
        selected, selected_metadata = DQNAgent.load_checkpoint(destination / 'best.pt', device=cfg.device)
        restored = evaluate_policy(
            selected.greedy_action, spec=cfg.grid,
            scenario_seeds=range(cfg.evaluation_seed_start, cfg.evaluation_seed_start + cfg.eval_episodes),
            max_steps=cfg.max_steps_per_episode, gamma=cfg.gamma)
        if restored != best_report or selected_metadata['training_step'] != best_step:
            raise RuntimeError('Restored checkpoint does not reproduce its saved monitoring assessment.')
        write_json(destination / 'best-monitoring-evaluation.json', restored)
        policy = [{'position': list(pos), 'action_values': selected.q_values(env.observation(pos)).tolist(),
                   'greedy_action': selected.greedy_action(env.observation(pos))}
                  for pos in env.decision_states]
        write_json(destination / 'best-policy.json', policy)
        write_json(destination / 'metrics.json', {
            'mode': mode, 'selected_training_step': best_step,
            'assessment_role': 'monitoring_used_for_checkpoint_selection',
            'summary': restored['summary'], 'final_assessment_performed': False,
            'diagnostic_only': mode == 'smoke',
        })
        record.update(status='completed', selected_training_step=best_step,
                      updates=agent.updates, completed_training_episodes=len(episodes),
                      unfinished_training_episode_steps=episode_steps,
                      monitoring_evaluations=len(evaluations), elapsed_seconds=time.perf_counter() - begin,
                      completed_utc=datetime.now(timezone.utc).isoformat(),
                      checkpoint_restoration_verified=True)
        write_json(destination / 'run.json', record)
        print(f'Selected training step: {best_step}', flush=True)
        print('Final policy assessment was not performed.', flush=True)
        print('SMOKE CHECK PASSED; diagnostic only.' if mode == 'smoke'
              else 'Full DQN training and monitoring completed.', flush=True)
        return destination
    except Exception as error:
        record.update(status='failed', elapsed_seconds=time.perf_counter() - begin,
                      failure_type=type(error).__name__, failure=str(error))
        write_json(destination / 'run.json', record)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/dqn.json')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--device', choices=('cpu', 'cuda'))
    args = parser.parse_args()
    cfg = TrainConfig.from_dict(json.loads(Path(args.config).read_text(encoding='utf-8')))
    if args.device:
        from dataclasses import replace
        cfg = replace(cfg, device=args.device)
    if args.smoke:
        cfg = cfg.smoke()
    train(cfg, root=Path.cwd(), mode='smoke' if args.smoke else 'full', requested_config=args.config)


if __name__ == '__main__':
    main()
