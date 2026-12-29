from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import replace
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
import numpy as np
from dqn_gridworld.tabular import TabularAgent, TabularConfig, train_tabular, monitor
from dqn_gridworld.environment import GridWorld, UP
from dqn_gridworld.baselines import ReferenceConfig, compute_references
from dqn_gridworld.records import json_digest


class TabularTests(unittest.TestCase):
    def test_configuration_round_trip_and_invalid_alpha(self):
        cfg = TabularConfig()
        self.assertEqual(cfg, TabularConfig.from_dict(json.loads(json.dumps(cfg.to_dict()))))
        self.assertEqual(cfg.epsilon(0), 1.)
        self.assertAlmostEqual(cfg.epsilon(30000), .05)
        for alpha in (0., 1.1, float('nan'), True):
            with self.assertRaises(ValueError):
                TabularConfig(alpha=alpha)
        with self.assertRaises(ValueError):
            TabularConfig.from_dict({'typo_alpha': .1})

    def test_update_matches_hand_calculation_with_terminal_and_truncation(self):
        obs, nxt = np.eye(12)[8], np.eye(12)[4]
        agent = TabularAgent(alpha=.1, gamma=.9)
        agent.q[4, 0] = 2.
        error = agent.train_step(obs, UP, -.04, nxt, terminated=False, truncated=True)
        self.assertAlmostEqual(error, 1.76)
        self.assertAlmostEqual(agent.q[8, UP], .176)
        agent.q[8, UP] = 0.
        error = agent.train_step(obs, UP, -1., nxt, terminated=True, truncated=False)
        self.assertEqual(error, -1.)
        self.assertAlmostEqual(agent.q[8, UP], -.1)
        self.assertEqual(agent.updates, 2)

    def test_greedy_monitoring_preserves_rng_table_and_live_state(self):
        agent, env = TabularAgent(action_seed=3), GridWorld(seed=4)
        before = deepcopy(np.random.get_state())
        local = deepcopy(agent.action_rng.bit_generator.state)
        cfg = replace(TabularConfig(), eval_episodes=2, max_steps_per_episode=10)
        obs = env.reset()
        report = monitor(env, agent, obs, cfg)
        self.assertEqual(report['summary']['episodes'], 2)
        self.assertEqual(local, agent.action_rng.bit_generator.state)
        np.testing.assert_array_equal(before[1], np.random.get_state()[1])
        self.assertEqual(before[2:], np.random.get_state()[2:])
        self.assertEqual(agent.updates, 0)
        self.assertEqual(env.state, (2, 0))

    def test_checkpoint_preserves_table_values_and_metadata_without_pickle(self):
        agent = TabularAgent()
        agent.q[8, 0] = .42
        cfg = TabularConfig()
        metadata = {'training_config': cfg.to_dict(), 'config_sha256': json_digest(cfg.to_dict()), 'training_step': 1}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'saved.npz'
            agent.save_checkpoint(path, metadata=metadata)
            restored, saved = TabularAgent.load_checkpoint(path)
            np.testing.assert_array_equal(restored.q, agent.q)
            self.assertEqual(saved['config_sha256'], json_digest(cfg.to_dict()))
            self.assertEqual(restored.greedy_action(np.eye(12)[8]), 0)

    def test_short_run_restores_selected_policy_and_records_all_online_updates(self):
        cfg = replace(TabularConfig(), total_steps=32, eval_every=16,
                      eval_episodes=2, max_steps_per_episode=10)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            shutil.copytree(Path(__file__).resolve().parents[1]/'src', root/'src',
                            ignore=shutil.ignore_patterns('__pycache__'))
            with redirect_stdout(io.StringIO()):
                run=train_tabular(cfg,root=root,mode='smoke')
            record=json.loads((run/'run.json').read_text())
            self.assertEqual(record['status'],'completed')
            self.assertEqual(record['updates'],32)
            self.assertTrue(record['checkpoint_restoration_verified'])
            self.assertFalse(record['final_assessment_performed'])
            agent,meta=TabularAgent.load_checkpoint(run/'best.npz')
            self.assertEqual(meta['training_step'],record['selected_training_step'])
            self.assertTrue(record['source_sha256'])
            self.assertTrue((run/'updates.csv').is_file())

    def test_reference_runner_exports_model_expectations_and_matching_transition_hash(self):
        cfg=ReferenceConfig()
        with tempfile.TemporaryDirectory() as d:
            with redirect_stdout(io.StringIO()):
                run=compute_references(cfg,root=Path(d))
            record=json.loads((run/'run.json').read_text())
            self.assertEqual(record['status'],'completed')
            self.assertEqual(record['sampled_episodes'],0)
            self.assertFalse(record['model_training_performed'])
            self.assertEqual(record['transition_table_sha256'],
                             '5e326d30f2a636bd1e23a23ebb971192fbf6c214525b51a4e2fac45c2f4f0bd3')
            results=json.loads((run/'reference-metrics.json').read_text())
            self.assertEqual(results['uniform_random']['sampled_episodes'],0)
            self.assertFalse(results['final_assessment_performed'])


if __name__=='__main__':
    unittest.main()
