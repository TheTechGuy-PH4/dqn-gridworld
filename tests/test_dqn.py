from copy import deepcopy
from dataclasses import replace
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
import numpy as np
from dqn_gridworld.config import TrainConfig
from dqn_gridworld.environment import GridSpec, GridWorld, UP, RIGHT
from dqn_gridworld.replay import ReplayBuffer
try:
    import torch
except ImportError:
    torch = None
if torch is not None:
    from dqn_gridworld.agent import DQNAgent, bellman_targets
    from dqn_gridworld.train import (collect_transition, monitoring_evaluation,
                                    train, json_digest)
    from dqn_gridworld.evaluate_checkpoint import assess_checkpoint


class ConfigurationTests(unittest.TestCase):
    def test_all_training_settings_round_trip_with_grid_and_hidden_layers(self):
        cfg = TrainConfig()
        saved = json.loads(json.dumps(cfg.to_dict()))
        self.assertEqual(TrainConfig.from_dict(saved), cfg)
        self.assertIn('hidden_sizes', saved)
        self.assertIn('slip_probs', saved['grid'])
        self.assertEqual(cfg.epsilon(0), 1.)
        self.assertAlmostEqual(cfg.epsilon(30000), .05)
        self.assertAlmostEqual(cfg.epsilon(99999), .05)

    def test_invalid_training_settings_fail_before_training(self):
        for values in ({'seed': True}, {'batch_size': 0}, {'gamma': 1.0},
                       {'lr': float('nan')}, {'hidden_sizes': (0, 64)},
                       {'eps_start': .1, 'eps_end': .2}, {'deterministic': 'false'},
                       {'eval_every': 50000}, {'device': 'magic'},
                       {'warmup_steps': 40000}, {'replay_capacity': 1}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                TrainConfig(**values)
        with self.assertRaises(ValueError):
            TrainConfig.from_dict({'typo_lr': .001})


class ReplayTests(unittest.TestCase):
    def test_ring_buffer_copies_inputs_and_preserves_both_episode_flags(self):
        replay = ReplayBuffer(2, 12, seed=1)
        obs = np.eye(12, dtype=np.float32)[8]
        nxt = np.eye(12, dtype=np.float32)[4]
        replay.add(obs, UP, -.04, nxt, terminated=False, truncated=True)
        obs.fill(0)
        nxt.fill(0)
        self.assertEqual(replay.observations[0].argmax(), 8)
        self.assertEqual(replay.next_observations[0].argmax(), 4)
        self.assertFalse(replay.terminated[0])
        self.assertTrue(replay.truncated[0])
        for reward in (1., 2.):
            replay.add(np.zeros(12), 0, reward, np.zeros(12), terminated=False, truncated=False)
        self.assertEqual(len(replay), 2)
        self.assertEqual(set(replay.rewards.tolist()), {1., 2.})

    def test_sampling_owns_rng_and_returns_independent_arrays(self):
        a, b = ReplayBuffer(8, 2, seed=3), ReplayBuffer(8, 2, seed=3)
        before = deepcopy(np.random.get_state())
        for r in (a, b):
            for i in range(8):
                r.add([i, 0], 0, i, [i + 1, 0], terminated=False, truncated=False)
        sample_a, sample_b = a.sample(16), b.sample(16)
        for name in sample_a:
            np.testing.assert_array_equal(sample_a[name], sample_b[name])
        sample_a['observations'].fill(-1)
        self.assertTrue((a.observations >= 0).all())
        after = np.random.get_state()
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])

    def test_malformed_transitions_and_empty_sampling_are_rejected(self):
        r = ReplayBuffer(2, 2, seed=0)
        with self.assertRaises(ValueError):
            r.sample(1)
        for obs, action, reward, terminal, truncated in (
                ([0], 0, 0., False, False), ([float('nan'), 0], 0, 0., False, False),
                ([0, 1], 4, 0., False, False), ([0, 1], 0, float('inf'), False, False),
                ([0, 1], 0, 0., True, True)):
            with self.assertRaises(ValueError):
                r.add(obs, action, reward, [1, 0], terminated=terminal, truncated=truncated)
        self.assertEqual(len(r), 0)


@unittest.skipIf(torch is None, 'PyTorch environment required')
class AgentTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def batch(self, *, truncated=False, terminated=False):
        return {
            'observations': np.eye(12, dtype=np.float32)[[8, 4, 0, 1]],
            'next_observations': np.eye(12, dtype=np.float32)[[4, 0, 1, 2]],
            'actions': np.array([UP, UP, RIGHT, RIGHT]),
            'rewards': np.full(4, -.04, dtype=np.float32),
            'terminated': np.full(4, terminated, dtype=bool),
            'truncated': np.full(4, truncated, dtype=bool),
        }

    def test_original_architecture_parameter_count_and_shape(self):
        agent = DQNAgent()
        self.assertEqual(sum(p.numel() for p in agent.q.parameters()), 5252)
        self.assertEqual(tuple(agent.q(torch.zeros(3, 12)).shape), (3, 4))
        self.assertTrue(all(not p.requires_grad for p in agent.target.parameters()))

    def test_initialization_and_greedy_action_preserve_external_random_streams(self):
        np_before = deepcopy(np.random.get_state())
        torch_before = torch.random.get_rng_state().clone()
        agent = DQNAgent(init_seed=19)
        self.assertTrue(torch.equal(torch_before, torch.random.get_rng_state()))
        state = deepcopy(agent.action_rng.bit_generator.state)
        for _ in range(5):
            agent.act(np.eye(12, dtype=np.float32)[8], epsilon=0)
        self.assertEqual(state, agent.action_rng.bit_generator.state)
        self.assertTrue(torch.equal(torch_before, torch.random.get_rng_state()))
        np.testing.assert_array_equal(np_before[1], np.random.get_state()[1])
        self.assertEqual(np_before[2:], np.random.get_state()[2:])

    def test_terminal_targets_stop_bootstrap(self):
        result = bellman_targets(torch.tensor([1., -1., -.04, -.04]),
                                 torch.tensor([True, True, False, False]),
                                 torch.tensor([5., 5., 2., 2.]), .9)
        torch.testing.assert_close(result, torch.tensor([1., -1., 1.76, 1.76]))

    def test_time_limit_flag_does_not_disable_bootstrap_in_actual_update(self):
        a, b, c = DQNAgent(init_seed=4), DQNAgent(init_seed=4), DQNAgent(init_seed=4)
        loss_a = a.train_step(self.batch(truncated=True))
        loss_b = b.train_step(self.batch(truncated=False))
        loss_c = c.train_step(self.batch(terminated=True))
        self.assertEqual(loss_a, loss_b)
        self.assertNotEqual(loss_a, loss_c)
        for x, y in zip(a.q.parameters(), b.q.parameters()):
            self.assertTrue(torch.equal(x, y))

    def test_training_changes_online_weights_and_target_only_changes_when_synced(self):
        agent = DQNAgent(init_seed=2)
        before = [p.clone() for p in agent.q.parameters()]
        target_before = [p.clone() for p in agent.target.parameters()]
        loss = agent.train_step(self.batch())
        self.assertTrue(np.isfinite(loss))
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(before, agent.q.parameters())))
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(target_before, agent.target.parameters())))
        self.assertTrue(all(p.grad is None for p in agent.target.parameters()))
        agent.sync_target()
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(agent.q.parameters(), agent.target.parameters())))

    def test_checkpoint_round_trip_preserves_values_metadata_and_optimizer_state(self):
        agent = DQNAgent(init_seed=8)
        agent.train_step(self.batch())
        observations = np.eye(12, dtype=np.float32)
        before = np.stack([agent.q_values(o) for o in observations])
        cfg = TrainConfig()
        metadata = {'run_id': 'unit-fixture', 'training_step': 1,
                    'training_config': cfg.to_dict(), 'config_sha256': json_digest(cfg.to_dict())}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'model.pt'
            agent.save_checkpoint(path, metadata=metadata)
            restored, saved = DQNAgent.load_checkpoint(path)
            after = np.stack([restored.q_values(o) for o in observations])
            np.testing.assert_array_equal(before, after)
            self.assertEqual(restored.updates, 1)
            self.assertEqual(saved['run_id'], 'unit-fixture')
            self.assertEqual(len(restored.optimizer.state), len(agent.optimizer.state))
            result = assess_checkpoint(path, scenario_seeds=[100000], max_steps=10)
            self.assertFalse(result['final_assessment_performed'])
            self.assertEqual(result['checkpoint_metadata']['run_id'], 'unit-fixture')
        with self.assertRaises(FileNotFoundError):
            DQNAgent.load_checkpoint('/nonexistent/dqn-checkpoint.pt')


@unittest.skipIf(torch is None, 'PyTorch environment required')
class TrainerTests(unittest.TestCase):
    def test_arrival_observation_is_stored_before_reset_for_terminal_and_timeout(self):
        class Stub:
            def act(self, observation, epsilon):
                return RIGHT
        env = GridWorld(GridSpec(slip_probs=(1., 0., 0.)))
        replay = ReplayBuffer(4, 12, seed=0)
        observation = env.reset(start_pos=(0, 2))
        new_obs, count, transition = collect_transition(env, Stub(), replay, observation, 0, 1, 0.)
        self.assertEqual(replay.observations[0].argmax(), 2)
        self.assertEqual(replay.next_observations[0].argmax(), 3)
        self.assertTrue(replay.terminated[0])
        self.assertFalse(replay.truncated[0])
        self.assertEqual(new_obs.argmax(), 8)
        self.assertEqual(count, 0)
        observation = env.reset()
        new_obs, count, transition = collect_transition(env, Stub(), replay, observation, 0, 1, 0.)
        self.assertEqual(replay.next_observations[1].argmax(), 9)
        self.assertFalse(replay.terminated[1])
        self.assertTrue(replay.truncated[1])
        self.assertEqual(new_obs.argmax(), 8)

    def test_inconsistent_cached_observation_is_rejected_before_collection(self):
        env = GridWorld()
        replay = ReplayBuffer(4, 12, seed=0)
        with self.assertRaisesRegex(RuntimeError, 'inconsistent'):
            collect_transition(env, DQNAgent(), replay, env.observation((0, 0)), 0, 200, 0.)
        self.assertEqual(len(replay), 0)

    def test_neural_monitoring_preserves_state_rng_parameters_and_training_mode(self):
        cfg = replace(TrainConfig(), eval_episodes=2, max_steps_per_episode=10)
        env, agent = GridWorld(seed=3), DQNAgent(init_seed=5)
        replay = ReplayBuffer(4, 12, seed=4)
        observation = env.reset()
        before = agent.q_values(observation)
        mode = agent.q.training
        report = monitoring_evaluation(env, agent, replay, observation, cfg)
        self.assertEqual(report['summary']['episodes'], 2)
        np.testing.assert_array_equal(agent.q_values(observation), before)
        self.assertEqual(agent.q.training, mode)
        self.assertEqual(env.state, (2, 0))
        self.assertEqual(len(replay), 0)

    def test_short_training_run_records_sources_restores_checkpoint_and_keeps_monitoring_label(self):
        cfg = replace(TrainConfig(), total_steps=64, warmup_steps=8, batch_size=8,
                      replay_capacity=128, eval_every=32, eval_episodes=2,
                      target_sync_every=16, max_steps_per_episode=10)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            shutil.copytree(Path(__file__).resolve().parents[1] / 'src', root / 'src',
                            ignore=shutil.ignore_patterns('__pycache__'))
            with redirect_stdout(io.StringIO()):
                run = train(cfg, root=root, mode='smoke')
            record = json.loads((run / 'run.json').read_text())
            metrics = json.loads((run / 'metrics.json').read_text())
            self.assertEqual(record['status'], 'completed')
            self.assertEqual(record['updates'], 56)
            self.assertEqual(record['trainable_parameters'], 5252)
            self.assertEqual(record['monitoring_evaluations'], 2)
            self.assertTrue(record['checkpoint_restoration_verified'])
            self.assertTrue(record['source_sha256'])
            self.assertFalse(record['final_assessment_performed'])
            self.assertTrue(metrics['diagnostic_only'])
            self.assertEqual(metrics['assessment_role'], 'monitoring_used_for_checkpoint_selection')
            for name in ('best.pt', 'last.pt', 'loss.csv', 'training-episodes.csv',
                         'monitoring-evaluations.json', 'best-policy.json', 'packages.txt'):
                self.assertTrue((run / name).is_file())

    def test_failed_training_run_retains_failure_record(self):
        from unittest.mock import patch
        cfg = replace(TrainConfig(), total_steps=4, warmup_steps=0, batch_size=1,
                      replay_capacity=4, eval_every=2, eval_episodes=1)
        with tempfile.TemporaryDirectory() as d:
            with patch('dqn_gridworld.train.DQNAgent.train_step', side_effect=RuntimeError('injected diagnostic failure')):
                with redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, 'injected'):
                    train(cfg, root=Path(d), mode='smoke')
            records = list(Path(d).glob('results/dqn/*/run.json'))
            self.assertEqual(len(records), 1)
            saved = json.loads(records[0].read_text())
            self.assertEqual(saved['status'], 'failed')
            self.assertEqual(saved['failure_type'], 'RuntimeError')


if __name__ == '__main__':
    unittest.main()
