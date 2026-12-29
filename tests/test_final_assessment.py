"""Diagnostic fixtures only: no real reserved movement seeds are evaluated."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from dqn_gridworld.environment import GridSpec
from dqn_gridworld.planning import build_model,value_iteration,evaluate_model_policy
from dqn_gridworld.evaluation import evaluate_policy
from dqn_gridworld.study_audit import aggregate_metrics,verify_episode_report
from dqn_gridworld.final_assessment import (assess_selected_policy,validate_assessment_report,
                                           process_assessments)


class FinalAssessmentTests(unittest.TestCase):
    def fixture(self,family='dqn',seed=7):
        model=build_model(GridSpec(slip_probs=(1.,0.,0.)))
        actions=value_iteration(model)['greedy_actions']
        row={'key':f'{family}-fixture-{seed}','family':family,'seed':seed,
             'checkpoint_sha256':'f'*64,'states':[list(p) for p in model.states],
             'actions':actions,'exact_model':evaluate_model_policy(model,np.array(actions)),
             'stationary_value_gap_raw':0.}
        settings={'seed_start':10,'episodes':3,'max_steps':5,'gamma':.99}
        return model,row,settings

    def identity(self,rows,settings):
        return {'scope':'unit-test fixture, not registered final scenarios',
                'assessment_settings':settings,
                'selected_checkpoints':{r['key']:r['checkpoint_sha256'] for r in rows}}

    def test_lookup_assessment_has_expected_success_and_seed_identity(self):
        model,row,settings=self.fixture()
        report=assess_selected_policy(row,model,settings,'fixture-hash')
        validate_assessment_report(report,row,settings,'fixture-hash',model)
        self.assertEqual(report['sampled_final']['scenario_seeds'],[10,11,12])
        self.assertEqual(report['sampled_final']['summary']['goal_arrival_rate'],1.)
        self.assertAlmostEqual(report['sampled_final']['summary']['mean_episode_return'],.84)
        self.assertEqual(report['sampled_final']['summary']['mean_episode_steps_all_outcomes'],5.)

    def test_changed_report_identity_and_episode_reward_are_rejected(self):
        model,row,settings=self.fixture()
        report=assess_selected_policy(row,model,settings,'fixture-hash')
        bad=deepcopy(report);bad['checkpoint_sha256']='changed'
        with self.assertRaises(ValueError):validate_assessment_report(bad,row,settings,'fixture-hash',model)
        bad=deepcopy(report);bad['sampled_final']['episodes'][0]['episode_return']=99.
        with self.assertRaises(ValueError):validate_assessment_report(bad,row,settings,'fixture-hash',model)

    def test_completed_assessment_is_verified_without_resimulation(self):
        model,row,settings=self.fixture();identity=self.identity([row],settings)
        with tempfile.TemporaryDirectory() as d,redirect_stdout(io.StringIO()):
            path=process_assessments(Path(d)/'assessment',[row],settings,identity,model)
            before=path.read_bytes()
            with patch('dqn_gridworld.final_assessment.assess_selected_policy',side_effect=AssertionError('must not resimulate')):
                process_assessments(path.parent,[row],settings,identity,model)
            self.assertEqual(path.read_bytes(),before)

    def test_changed_input_identity_is_rejected(self):
        model,row,settings=self.fixture();identity=self.identity([row],settings)
        with tempfile.TemporaryDirectory() as d,redirect_stdout(io.StringIO()):
            path=process_assessments(Path(d)/'assessment',[row],settings,identity,model)
            altered=deepcopy(identity);altered['scope']='changed fixture protocol'
            with self.assertRaises(RuntimeError):process_assessments(path.parent,[row],settings,altered,model)

    def test_resume_preserves_first_completed_report_and_runs_only_missing_policy(self):
        model,a,settings=self.fixture();_,b,_=self.fixture('tabular',21)
        rows=[a,b];identity=self.identity(rows,settings)
        actual=assess_selected_policy;calls=[]
        def interrupted(row,*args):
            calls.append(row['key'])
            if len(calls)==2:raise RuntimeError('fixture interruption')
            return actual(row,*args)
        with tempfile.TemporaryDirectory() as d,redirect_stdout(io.StringIO()):
            destination=Path(d)/'assessment'
            with patch('dqn_gridworld.final_assessment.assess_selected_policy',side_effect=interrupted):
                with self.assertRaises(RuntimeError):process_assessments(destination,rows,settings,identity,model)
            first=(destination/(a['key']+'.json')).read_bytes()
            with patch('dqn_gridworld.final_assessment.assess_selected_policy',wraps=actual) as resumed:
                path=process_assessments(destination,rows,settings,identity,model)
            self.assertEqual(resumed.call_count,1)
            self.assertEqual(resumed.call_args.args[0]['key'],b['key'])
            self.assertEqual((destination/(a['key']+'.json')).read_bytes(),first)
            self.assertEqual(json.loads(path.read_text())['status'],'completed')

    def test_undefined_success_length_is_not_silently_averaged_over_successful_seeds(self):
        model,row,settings=self.fixture();bad=deepcopy(row)
        bad['exact_model']['summary']['mean_steps_successful_episodes']=None
        aggregate=aggregate_metrics([row,bad],'exact_model')['dqn']['mean_steps_successful_episodes']
        self.assertIsNone(aggregate['mean'])
        self.assertEqual(aggregate['defined_seeds'],1)
        self.assertEqual(aggregate['total_seeds'],2)

    def test_changed_completed_report_or_orphan_file_stops_execution(self):
        model,row,settings=self.fixture();identity=self.identity([row],settings)
        with tempfile.TemporaryDirectory() as d,redirect_stdout(io.StringIO()):
            path=process_assessments(Path(d)/'assessment',[row],settings,identity,model)
            (path.parent/(row['key']+'.json')).write_text('changed data')
            with self.assertRaises(RuntimeError):process_assessments(path.parent,[row],settings,identity,model)
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)/'assessment';folder.mkdir()
            (folder/(row['key']+'.json')).write_text('unindexed data')
            with self.assertRaises(RuntimeError):process_assessments(folder,[row],settings,identity,model)


if __name__=='__main__':
    unittest.main()
