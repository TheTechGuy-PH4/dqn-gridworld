"""Compute uniform-random and planned-policy expectations from the known grid."""
from dataclasses import dataclass, field, fields
from datetime import datetime, timezone
import argparse
import hashlib
import json
import math
from numbers import Real
from pathlib import Path
import time
import numpy as np
from .environment import GridSpec, GridWorld, checked_integer
from .planning import build_model, checked_discount, evaluate_model_policy, value_iteration
from .records import initialize_run, write_json


@dataclass(frozen=True)
class ReferenceConfig:
    grid: GridSpec = field(default_factory=GridSpec)
    gamma: float = .99
    max_steps: int = 200
    tolerance: float = 1e-12
    max_iterations: int = 100000

    def __post_init__(self):
        if not isinstance(self.grid, GridSpec):
            raise ValueError('grid must be a GridSpec.')
        object.__setattr__(self, 'gamma', checked_discount(self.gamma))
        object.__setattr__(self, 'max_steps', checked_integer(self.max_steps, 'max_steps', 1))
        object.__setattr__(self, 'max_iterations', checked_integer(self.max_iterations, 'max_iterations', 1))
        if isinstance(self.tolerance, bool) or not isinstance(self.tolerance, Real) or not math.isfinite(self.tolerance) or self.tolerance <= 0:
            raise ValueError('tolerance must be finite and positive.')

    def to_dict(self):
        return {'grid': self.grid.to_dict(), 'gamma': self.gamma, 'max_steps': self.max_steps,
                'tolerance': self.tolerance, 'max_iterations': self.max_iterations}

    @classmethod
    def from_dict(cls, values):
        if not isinstance(values, dict):
            raise ValueError('Configuration must be an object.')
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f'Unknown reference settings: {sorted(unknown)}')
        values = dict(values)
        if 'grid' in values:
            values['grid'] = GridSpec.from_dict(values['grid'])
        return cls(**values)


def compute_references(cfg, *, root):
    destination, record = initialize_run(root, 'references', cfg.to_dict(), 'exact-model')
    begin = time.perf_counter()
    try:
        model = build_model(cfg.grid)
        planned = value_iteration(model, cfg.gamma, tolerance=cfg.tolerance, max_iterations=cfg.max_iterations)
        uniform = np.full((len(model.states), 4), .25)
        random_report = evaluate_model_policy(model, uniform, gamma=cfg.gamma, max_steps=cfg.max_steps)
        planned_report = evaluate_model_policy(model, planned['greedy_actions'], gamma=cfg.gamma, max_steps=cfg.max_steps)
        env = GridWorld(cfg.grid)
        table = [{'position': pos, 'action': action, 'outcomes': env.transition_distribution(pos, action)}
                 for pos in env.decision_states for action in range(4)]
        table_sha = hashlib.sha256(json.dumps(table, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
        write_json(destination / 'transition-table.json', table)
        write_json(destination / 'planned-policy.json', planned)
        write_json(destination / 'uniform-random-policy.json', {
            'states': [list(s) for s in model.states], 'action_probabilities': uniform.tolist()})
        write_json(destination / 'reference-metrics.json', {
            'transition_table_sha256': table_sha,
            'uniform_random': random_report, 'discounted_planning_reference': planned_report,
            'final_assessment_performed': False,
            'interpretation': 'Known-model expectations; not learned-model measurements or sampled episode results.'})
        record.update(status='completed', elapsed_seconds=time.perf_counter()-begin,
                      completed_utc=datetime.now(timezone.utc).isoformat(),
                      transition_table_sha256=table_sha, planning_bellman_residual=planned['bellman_residual'],
                      planning_value_error_bound=planned['value_error_bound_from_residual'],
                      model_training_performed=False, learned_policy_performance_evaluated=False,
                      sampled_episodes=0)
        write_json(destination / 'run.json', record)
        print(f'Saved reference run: {destination}', flush=True)
        for name, report in (('Uniform random movement', random_report),
                             ('Discounted planning reference', planned_report)):
            s = report['summary']
            print(f'{name}: expected goal arrivals {s["goal_arrival_rate"]:.2%}; '
                  f'negative terminal {s["negative_terminal_rate"]:.2%}; '
                  f'timeout {s["timeout_rate"]:.2%}; mean reward {s["mean_episode_return"]:.4f}', flush=True)
        print('Known-model expectations only; no sampled episodes or learned-model assessment.', flush=True)
        return destination
    except Exception as error:
        record.update(status='failed', failure_type=type(error).__name__, failure=str(error),
                      elapsed_seconds=time.perf_counter()-begin)
        write_json(destination / 'run.json', record)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/baselines.json')
    args = parser.parse_args()
    cfg = ReferenceConfig.from_dict(json.loads(Path(args.config).read_text(encoding='utf-8')))
    compute_references(cfg, root=Path.cwd())


if __name__ == '__main__':
    main()
