import copy
import json
import unittest
import numpy as np
from dqn_gridworld.environment import GridSpec, GridWorld, UP, RIGHT
from dqn_gridworld.evaluation import evaluate_policy, greedy_policy, summarize_episodes


DETERMINISTIC = GridSpec(slip_probs=(1., 0., 0.))


def safe_route(obs):
    row, col = divmod(int(obs.argmax()), 4)
    return UP if col == 0 and row > 0 else RIGHT


def failure_route(obs):
    row, col = divmod(int(obs.argmax()), 4)
    return RIGHT if col < 3 else UP


class EvaluationTests(unittest.TestCase):
    def test_successful_five_move_route_reward_and_trace(self):
        report = evaluate_policy(safe_route, spec=DETERMINISTIC,
                                 scenario_seeds=[100], gamma=.99, record_trajectories=True)
        episode = report['episodes'][0]
        self.assertEqual(episode['outcome'], 'goal')
        self.assertEqual(episode['steps'], 5)
        self.assertAlmostEqual(episode['episode_return'], .84)
        self.assertAlmostEqual(episode['discounted_return'],
                               sum(-.04 * .99**i for i in range(4)) + .99**4)
        self.assertEqual([e['to'] for e in episode['trajectory']],
                         [[1, 0], [0, 0], [0, 1], [0, 2], [0, 3]])
        self.assertEqual(report['summary']['goal_arrival_rate'], 1.)
        self.assertFalse(episode['truncated'])

    def test_negative_terminal_is_failure_and_ends_episode(self):
        e = evaluate_policy(failure_route, spec=DETERMINISTIC,
                            scenario_seeds=[0])['episodes'][0]
        self.assertEqual(e['outcome'], 'negative_terminal')
        self.assertEqual(e['steps'], 4)
        self.assertAlmostEqual(e['episode_return'], -1.12)
        self.assertTrue(e['terminated'])
        self.assertFalse(e['truncated'])

    def test_timeout_is_distinct_from_terminal_and_counts_blocked_moves(self):
        report = evaluate_policy(lambda obs: UP, spec=DETERMINISTIC,
                                 scenario_seeds=[0], max_steps=6)
        e = report['episodes'][0]
        self.assertEqual(e['outcome'], 'timeout')
        self.assertEqual(e['steps'], 6)
        self.assertEqual(e['blocked_moves'], 4)
        self.assertAlmostEqual(e['episode_return'], -.24)
        self.assertFalse(e['terminated'])
        self.assertTrue(e['truncated'])
        self.assertIsNone(report['summary']['mean_steps_successful_episodes'])

    def test_goal_on_last_allowed_step_is_not_a_timeout(self):
        report = evaluate_policy(safe_route, spec=DETERMINISTIC,
                                 scenario_seeds=[0], max_steps=5)
        self.assertEqual(report['summary']['goal_arrival_rate'], 1.)
        self.assertEqual(report['summary']['timeout_rate'], 0.)

    def test_evaluation_preserves_live_training_state_observation_and_rng(self):
        train, control = GridWorld(seed=7), GridWorld(seed=7)
        cached = train.reset()
        control.reset()
        before = copy.deepcopy(train.rng.bit_generator.state)
        evaluate_policy(safe_route, scenario_seeds=list(range(100, 130)))
        self.assertEqual(train.state, (2, 0))
        np.testing.assert_array_equal(cached, train.observation())
        self.assertEqual(before, train.rng.bit_generator.state)
        for action in (UP, RIGHT, UP, RIGHT):
            a, b = train.step(action), control.step(action)
            np.testing.assert_array_equal(a[0], b[0])
            self.assertEqual(a[1:], b[1:])

    def test_greedy_evaluation_does_not_consume_global_numpy_rng(self):
        before = copy.deepcopy(np.random.get_state())
        policy = greedy_policy(lambda obs: [1., 1., 0., 0.])
        self.assertEqual(policy(np.zeros(12)), UP)
        evaluate_policy(policy, scenario_seeds=[0, 1], max_steps=20)
        after = np.random.get_state()
        self.assertEqual(before[0], after[0])
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])

    def test_stochastic_evaluation_repeats_for_fixed_policy_and_scenario_seeds(self):
        a = evaluate_policy(safe_route, scenario_seeds=list(range(20)))
        b = evaluate_policy(safe_route, scenario_seeds=list(range(20)))
        self.assertEqual(a, b)
        json.dumps(a, allow_nan=False)

    def test_summary_keeps_failures_and_timeouts_visible(self):
        kwargs = {'spec': DETERMINISTIC, 'scenario_seeds': [0]}
        episodes = (evaluate_policy(safe_route, **kwargs)['episodes'] +
                    evaluate_policy(failure_route, **kwargs)['episodes'] +
                    evaluate_policy(lambda obs: UP, max_steps=10, **kwargs)['episodes'])
        summary = summarize_episodes(episodes)
        self.assertAlmostEqual(sum(summary[k] for k in
                               ('goal_arrival_rate', 'negative_terminal_rate', 'timeout_rate')), 1.)
        self.assertAlmostEqual(summary['goal_arrival_rate'], 1/3)
        self.assertEqual(summary['mean_steps_successful_episodes'], 5.)
        self.assertAlmostEqual(summary['mean_episode_steps_all_outcomes'], 19/3)
        self.assertAlmostEqual(summary['mean_episode_return'], (.84 - 1.12 - .4)/3)

    def test_invalid_evaluation_settings_and_q_values_are_rejected(self):
        for settings in ({'scenario_seeds': []}, {'scenario_seeds': [1, 1]},
                         {'scenario_seeds': [-1]}, {'scenario_seeds': [True]},
                         {'scenario_seeds': [0], 'max_steps': 0},
                         {'scenario_seeds': [0], 'gamma': float('nan')},
                         {'scenario_seeds': [0], 'gamma': 1.1}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                evaluate_policy(safe_route, **settings)
        for values in ([1., 2.], [0., 1., 2., float('nan')]):
            with self.assertRaises(ValueError):
                greedy_policy(lambda obs: values)(np.zeros(12))
        with self.assertRaises(ValueError):
            summarize_episodes([])


if __name__ == '__main__':
    unittest.main()
