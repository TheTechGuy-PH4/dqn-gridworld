"""Write a deterministic task audit; does not train or assess a learned policy."""
from pathlib import Path
import argparse
import hashlib
import json
from dqn_gridworld.environment import GridSpec, GridWorld


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='docs/environment-audit.json')
    args = parser.parse_args()
    spec = GridSpec()
    env = GridWorld(spec, seed=0)
    transitions = []
    for position in env.decision_states:
        for action in range(env.n_actions):
            outcomes = env.transition_distribution(position, action)
            if abs(sum(item[0] for item in outcomes) - 1) > 1e-12:
                raise RuntimeError('Transition probabilities do not sum to one.')
            transitions.append({'position': position, 'action': action, 'outcomes': outcomes})
    encoded = json.dumps(transitions, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    report = {
        'grid_spec': spec.to_dict(),
        'observation': '12-entry one-hot vector, including an unused wall-cell slot',
        'actions': ['up', 'right', 'down', 'left'],
        'decision_states': [list(p) for p in env.decision_states],
        'state_action_pairs_checked': len(transitions),
        'transition_table_sha256': hashlib.sha256(encoded).hexdigest(),
        'reward_semantics': 'terminal arrival: +1 or -1, without step cost; nonterminal move: -0.04',
        'episode_limit': 'caller-enforced truncation, not a terminal state',
        'environment_rng': 'local NumPy Generator / PCG64 with explicit seed',
        'historical_rng_change': 'original used local RandomState / MT19937 with fixed seed 0',
        'evaluation_isolation': 'evaluation constructs fresh environments from the immutable specification',
        'model_training_performed': False,
        'learned_policy_performance_evaluated': False,
    }
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))
    print(f'Saved: {destination}')


if __name__ == '__main__':
    main()
