import copy
from dataclasses import FrozenInstanceError
import json
import unittest
import numpy as np
from dqn_gridworld.environment import GridSpec, GridWorld, UP, RIGHT, DOWN, LEFT


class EnvironmentTests(unittest.TestCase):
    def test_observation_encoding_and_navigable_states(self):
        env = GridWorld()
        obs = env.reset()
        self.assertEqual(obs.shape, (12,))
        self.assertEqual(obs.dtype, np.float32)
        self.assertEqual(float(obs.sum()), 1.0)
        self.assertEqual(int(obs.argmax()), 8)
        self.assertEqual(len(env.decision_states), 9)
        self.assertNotIn((1, 1), env.decision_states)
        self.assertNotIn((0, 3), env.decision_states)
        with self.assertRaises(ValueError):
            env.observation((1, 1))

    def test_blocked_moves_stay_and_incur_cost(self):
        env = GridWorld(GridSpec(slip_probs=(1., 0., 0.)))
        env.reset(start_pos=(1, 0))
        for action in (RIGHT, LEFT):
            obs, reward, done, info = env.step(action)
            self.assertEqual(env.state, (1, 0))
            self.assertEqual(int(obs.argmax()), 4)
            self.assertEqual(reward, -0.04)
            self.assertFalse(done)
            self.assertTrue(info['blocked_move'])

    def test_terminal_entry_reward_has_no_extra_step_cost(self):
        env = GridWorld(GridSpec(slip_probs=(1., 0., 0.)))
        for start, action, end, reward in (((0, 2), RIGHT, (0, 3), 1.),
                                           ((2, 3), UP, (1, 3), -1.)):
            env.reset(start_pos=start)
            _, actual_reward, done, _ = env.step(action)
            self.assertEqual(env.state, end)
            self.assertEqual(actual_reward, reward)
            self.assertTrue(done)

    def test_already_terminal_is_absorbing_without_rng_consumption(self):
        env = GridWorld(GridSpec(slip_probs=(1., 0., 0.)))
        env.reset(start_pos=(0, 2))
        env.step(RIGHT)
        before = copy.deepcopy(env.rng.bit_generator.state)
        _, reward, done, info = env.step(DOWN)
        self.assertEqual(env.state, (0, 3))
        self.assertEqual(reward, 0.)
        self.assertTrue(done)
        self.assertTrue(info['already_terminal'])
        self.assertEqual(before, env.rng.bit_generator.state)

    def test_left_and_right_slips_are_relative_to_intended_action(self):
        env = GridWorld(GridSpec(slip_probs=(0., 1., 0.)))
        env.step(RIGHT)
        self.assertEqual(env.state, (1, 0))
        env = GridWorld(GridSpec(slip_probs=(0., 0., 1.)))
        _, reward, done, info = env.step(RIGHT)
        self.assertEqual(env.state, (2, 0))
        self.assertEqual(info['actual_action'], DOWN)
        self.assertEqual(reward, -0.04)
        self.assertFalse(done)

    def test_exact_distribution_matches_start_and_combines_blocked_moves(self):
        env = GridWorld()
        before = copy.deepcopy(env.rng.bit_generator.state)
        dist = {pos: p for p, pos, r, d in env.transition_distribution((2, 0), UP)}
        self.assertEqual(dist, {(1, 0): 0.8, (2, 0): 0.1, (2, 1): 0.1})
        merged = env.transition_distribution((0, 0), UP)
        self.assertEqual(len(merged), 2)
        self.assertAlmostEqual(dict((pos, p) for p, pos, _, _ in merged)[(0, 0)], .9)
        for state in env.decision_states:
            for action in range(4):
                outcomes = env.transition_distribution(state, action)
                self.assertAlmostEqual(sum(x[0] for x in outcomes), 1.)
                self.assertTrue(all(x[0] > 0 and x[1] != (1, 1) for x in outcomes))
        self.assertEqual(before, env.rng.bit_generator.state)
        self.assertEqual(env.state, (2, 0))

    def test_sampled_slip_frequencies_agree_with_declared_probabilities(self):
        env = GridWorld(seed=483)
        counts = np.zeros(4, dtype=int)
        for _ in range(10000):
            env.reset()
            _, _, _, info = env.step(UP)
            counts[info['actual_action']] += 1
        self.assertEqual(counts[DOWN], 0)
        np.testing.assert_allclose(counts[[UP, LEFT, RIGHT]] / 10000,
                                   [.8, .1, .1], atol=.015, rtol=0)

    def test_seed_reproducibility_and_local_rng_ownership(self):
        a, b, c = GridWorld(seed=5), GridWorld(seed=5), GridWorld(seed=9)
        streams = []
        for env in (a, b, c):
            streams.append([env.step(UP)[3]['actual_action'] for _ in range(40)])
        self.assertEqual(streams[0], streams[1])
        self.assertNotEqual(streams[0], streams[2])

    def test_complete_json_round_trip_and_immutable_spec(self):
        spec = GridSpec()
        self.assertEqual(GridSpec.from_dict(json.loads(json.dumps(spec.to_dict()))), spec)
        self.assertEqual(set(spec.to_dict()), {
            'rows', 'cols', 'step_cost', 'terminal_pos_rew', 'terminal_pos_pen',
            'wall_pos', 'start_pos', 'slip_probs'})
        with self.assertRaises(FrozenInstanceError):
            spec.rows = 4
        with self.assertRaises(ValueError):
            GridSpec.from_dict({'unexpected': 1})

    def test_invalid_specs_actions_seeds_and_starts_are_rejected(self):
        for values in ({'rows': 0}, {'cols': True}, {'step_cost': float('nan')},
                       {'step_cost': .1}, {'slip_probs': (.8, .1, .2)},
                       {'slip_probs': (.8, -.1, .3)}, {'start_pos': (1, 1)},
                       {'start_pos': (3, 0)}, {'wall_pos': (0, 3)}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                GridSpec(**values)
        for seed in (-1, True, 2.5):
            with self.assertRaises(ValueError):
                GridWorld(seed=seed)
        env = GridWorld()
        for action in (-1, 4, True, 1.5):
            with self.assertRaises(ValueError):
                env.step(action)
        for start in ((0, 3), (1, 3), (1, 1), (9, 0)):
            with self.assertRaises(ValueError):
                env.reset(start_pos=start)


if __name__ == '__main__':
    unittest.main()
