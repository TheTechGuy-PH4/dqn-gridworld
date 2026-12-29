"""Explicit checkpoint-backed diagnostic evaluation; not final study assessment."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import json
from pathlib import Path
import torch
from .agent import DQNAgent
from .config import TrainConfig
from .evaluation import evaluate_policy
from .train import json_digest


def assess_checkpoint(checkpoint, *, device='cpu', scenario_seeds, max_steps=None):
    agent, metadata = DQNAgent.load_checkpoint(checkpoint, device=device)
    cfg = TrainConfig.from_dict(metadata['training_config'])
    if json_digest(cfg.to_dict()) != metadata['config_sha256']:
        raise ValueError('Checkpoint configuration hash mismatch.')
    if (agent.obs_dim != cfg.grid.rows * cfg.grid.cols or agent.n_actions != 4
            or agent.hidden_sizes != cfg.hidden_sizes or agent.gamma != cfg.gamma
            or agent.lr != cfg.lr):
        raise ValueError('Checkpoint network and training configuration disagree.')
    torch.use_deterministic_algorithms(cfg.deterministic)
    torch.set_num_threads(cfg.torch_num_threads)
    report = evaluate_policy(agent.greedy_action, spec=cfg.grid, scenario_seeds=scenario_seeds,
                             max_steps=cfg.max_steps_per_episode if max_steps is None else max_steps,
                             gamma=cfg.gamma)
    report.update(checkpoint=str(checkpoint), checkpoint_metadata=metadata,
                  evaluation_device=device, purpose='diagnostic_only_not_final_study_assessment',
                  final_assessment_performed=False)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--episodes', type=int, default=30)
    parser.add_argument('--seed-start', type=int, default=100000)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    path = Path(args.output)
    if path.exists():
        raise SystemExit(f'Output already exists: {path}')
    if args.episodes <= 0 or args.seed_start < 0:
        raise SystemExit('Require episodes > 0 and seed-start >= 0.')
    report = assess_checkpoint(args.checkpoint, device=args.device,
                               scenario_seeds=range(args.seed_start, args.seed_start + args.episodes))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as output:
        output.write(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report['summary'], indent=2))
    print(f'Saved diagnostic checkpoint assessment: {path}')


if __name__ == '__main__':
    main()
