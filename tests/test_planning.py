import unittest
import numpy as np
from dqn_gridworld.environment import GridSpec, GridWorld, UP, RIGHT, DOWN
from dqn_gridworld.planning import (build_model, evaluate_model_policy,
                                   policy_probabilities, value_iteration, policy_callback)


class PlanningTests(unittest.TestCase):
    def test_model_conserves_probability_and_is_immutable(self):
        model = build_model()
        self.assertEqual(model.transitions.shape, (9, 4, 9))
        total = model.transitions.sum(axis=2) + model.goal_arrival + model.negative_arrival
        np.testing.assert_allclose(total, 1., atol=1e-14, rtol=0)
        with self.assertRaises(ValueError):
            model.transitions[0, 0, 0] = 9

    def test_deterministic_shortest_route_matches_hand_computed_return(self):
        model = build_model(GridSpec(slip_probs=(1., 0., 0.)))
        plan = value_iteration(model)
        report = evaluate_model_policy(model, plan['greedy_actions'], max_steps=5)
        summary = report['summary']
        self.assertEqual(summary['goal_arrival_rate'], 1.)
        self.assertEqual(summary['timeout_rate'], 0.)
        self.assertEqual(summary['mean_episode_steps_all_outcomes'], 5.)
        self.assertEqual(summary['mean_steps_successful_episodes'], 5.)
        self.assertAlmostEqual(summary['mean_episode_return'], .84)
        expected = .99**4 - .04 * sum(.99**i for i in range(4))
        self.assertAlmostEqual(summary['mean_discounted_return'], expected)
        callback = policy_callback(model, np.array(plan['greedy_actions']))
        self.assertEqual(callback(GridWorld(model.spec).reset()), UP)

    def test_never_terminating_policy_has_finite_capped_metrics_and_discounted_value(self):
        model = build_model()
        report = evaluate_model_policy(model, np.full(9, DOWN), max_steps=17)
        summary = report['summary']
        self.assertAlmostEqual(summary['timeout_rate'], 1.)
        self.assertEqual(summary['goal_arrival_rate'], 0.)
        self.assertEqual(summary['negative_terminal_rate'], 0.)
        self.assertIsNone(summary['mean_steps_successful_episodes'])
        self.assertAlmostEqual(summary['mean_episode_steps_all_outcomes'], 17.)
        self.assertAlmostEqual(summary['mean_episode_return'], -.68)
        self.assertAlmostEqual(report['stationary_discounted_value_from_start'], -4.)

    def test_planning_residual_bounds_policy_value_difference(self):
        model = build_model()
        plan = value_iteration(model, tolerance=1e-12)
        report = evaluate_model_policy(model, np.array(plan['greedy_actions']))
        self.assertLessEqual(plan['bellman_residual'], 1e-12)
        difference = np.max(np.abs(np.array(plan['values']) - report['stationary_discounted_values']))
        self.assertLessEqual(difference, plan['value_error_bound_from_residual'] + 1e-12)
        self.assertEqual(len(plan['greedy_actions']), 9)
        self.assertLessEqual(abs(sum(report['summary'][k] for k in
            ('goal_arrival_rate', 'negative_terminal_rate', 'timeout_rate')) - 1.), 1e-12)

    def test_finite_cap_recursion_matches_independent_enumeration_of_all_short_paths(self):
        spec = GridSpec(start_pos=(0, 2))
        model, env = build_model(spec), GridWorld(spec)
        gamma, horizon = .9, 3
        totals = dict(goal=0., negative=0., timeout=0., reward=0., discounted=0.,
                      steps=0., successful_step_mass=0., blocked=0.)
        def enumerate_paths(pos, probability, step, total, discounted, blocked):
            if env.is_terminal(pos) or step == horizon:
                kind = ('goal' if pos == spec.terminal_pos_rew else 'negative') if env.is_terminal(pos) else 'timeout'
                totals[kind] += probability
                totals['reward'] += probability * total
                totals['discounted'] += probability * discounted
                totals['steps'] += probability * step
                totals['blocked'] += probability * blocked
                if kind == 'goal':
                    totals['successful_step_mass'] += probability * step
                return
            for action in range(4):
                for p, nxt, r, terminal in env.transition_distribution(pos, action):
                    enumerate_paths(nxt, probability * .25 * p, step + 1,
                        total + r, discounted + gamma**step * r, blocked + (nxt == pos))
        enumerate_paths(spec.start_pos, 1., 0, 0., 0., 0)
        summary = evaluate_model_policy(model, np.full((9, 4), .25), gamma=gamma, max_steps=horizon)['summary']
        comparisons = {
            'goal_arrival_rate': totals['goal'], 'negative_terminal_rate': totals['negative'],
            'timeout_rate': totals['timeout'], 'mean_episode_return': totals['reward'],
            'mean_discounted_return': totals['discounted'],
            'mean_episode_steps_all_outcomes': totals['steps'],
            'mean_steps_successful_episodes': totals['successful_step_mass']/totals['goal'],
            'mean_blocked_moves_per_episode': totals['blocked'],
        }
        for name, expected in comparisons.items():
            self.assertAlmostEqual(summary[name], expected, places=12, msg=name)

    def test_invalid_policies_and_nonconvergence_are_rejected(self):
        model = build_model()
        for policy in (np.full(9, 4), np.zeros(8, dtype=int), np.zeros(9),
                       np.zeros((9, 4)), np.full((9, 4), np.nan)):
            with self.assertRaises(ValueError):
                policy_probabilities(model, policy)
        with self.assertRaises(RuntimeError):
            value_iteration(model, max_iterations=1)
        for kwargs in ({'gamma': 1.}, {'max_steps': 0}):
            with self.assertRaises(ValueError):
                evaluate_model_policy(model, np.zeros(9, dtype=int), **kwargs)
        with self.assertRaises(ValueError):
            policy_callback(model, np.full((9, 4), .25))


if __name__ == '__main__':
    unittest.main()
