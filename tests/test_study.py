from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from dqn_gridworld.study import validate_plan, matching_run, run_study, command_for
from dqn_gridworld.records import write_json


class StudyTests(unittest.TestCase):
    def fixture(self, directory, *, commit=False):
        root=Path(directory)
        source=Path(__file__).resolve().parents[1]
        plan=json.loads((source/'configs/seed-study.json').read_text())
        for name in list(plan['frozen_files_sha256'])+['configs/seed-study.json']:
            target=root/name
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(source/name,target)
        if commit:
            subprocess.run(['git','init','-b','main'],cwd=root,check=True,capture_output=True)
            subprocess.run(['git','add','.'],cwd=root,check=True,capture_output=True)
            subprocess.run(['git','-c','user.name=Study Test','-c','user.email=study-test@example.invalid',
                            'commit','-m','fixture protocol'],cwd=root,check=True,capture_output=True)
        return root

    def fake_run(self, root, job, plan, *, suffix='fixture', status='completed', mode='full'):
        folder=root/'results'/job['family']/(job['key']+'-'+suffix)
        folder.mkdir(parents=True,exist_ok=False)
        source={k:v for k,v in plan['frozen_files_sha256'].items() if k.startswith('src/')}
        record={'status':status,'mode':mode,'training_seed':job['seed'],
                'config_sha256':job['config_sha256'],'source_sha256':source,
                'updates':39800 if job['family']=='dqn' else 40000,
                'monitoring_evaluations':40,'device':'cuda' if job['family']=='dqn' else 'cpu',
                'checkpoint_restoration_verified':True,'final_assessment_performed':False,
                'selected_training_step':1000,'git_commit':'fixture-commit'}
        write_json(folder/'run.json',record)
        write_json(folder/'config.json',job['resolved_config'])
        write_json(folder/'metrics.json',{'assessment_role':'monitoring_used_for_checkpoint_selection',
                   'diagnostic_only':False,'selected_training_step':1000})
        names=['packages.txt','training-episodes.csv','monitoring-evaluations.json',
               'best-policy.json','best-monitoring-evaluation.json']
        names+=['best.pt','last.pt','loss.csv'] if job['family']=='dqn' else ['best.npz','last.npz','updates.csv']
        for name in names:(folder/name).write_bytes(b'orchestrator test fixture; not a trained model\n')
        return folder

    def test_plan_has_ten_ordered_jobs_and_dry_run_creates_no_results(self):
        with tempfile.TemporaryDirectory() as d:
            root=self.fixture(d)
            info=validate_plan(root)
            self.assertEqual(len(info['jobs']),10)
            self.assertEqual([j['seed'] for j in info['jobs']],[7,7,21,21,42,42,84,84,2026,2026])
            self.assertEqual([j['family'] for j in info['jobs']],['dqn','tabular']*5)
            self.assertTrue(all(j['resolved_config']['total_steps']==40000 for j in info['jobs']))
            command=command_for(root,info['jobs'][0])
            self.assertIn('dqn_gridworld.train',command)
            self.assertNotIn('--smoke',command)
            with redirect_stdout(io.StringIO()):run_study(root,dry_run=True)
            self.assertFalse((root/'results').exists())
            self.assertEqual(info['plan']['reserved_final_assessment']['episodes'],5000)

    def test_changed_source_and_configuration_are_rejected(self):
        for relative in ('src/dqn_gridworld/agent.py','configs/seed-study/dqn-seed-7.json'):
            with self.subTest(relative=relative),tempfile.TemporaryDirectory() as d:
                root=self.fixture(d)
                with (root/relative).open('a') as f:f.write('\nchanged')
                with self.assertRaisesRegex(RuntimeError,'Frozen file changed'):
                    validate_plan(root)

    def test_execution_requires_committed_protocol_files(self):
        with tempfile.TemporaryDirectory() as d:
            root=self.fixture(d,commit=True)
            info=validate_plan(root,require_committed=True)
            self.assertTrue(info['frozen_commit'])
            plan=root/'configs/seed-study.json'
            plan.write_text(plan.read_text()+'\n')
            with self.assertRaisesRegex(RuntimeError,'differs from HEAD'):
                validate_plan(root,require_committed=True)

    def test_smoke_runs_are_not_counted_as_full_study_results(self):
        with tempfile.TemporaryDirectory() as d:
            root=self.fixture(d)
            info=validate_plan(root);job=info['jobs'][0]
            self.fake_run(root,job,info['plan'],mode='smoke')
            self.assertIsNone(matching_run(root,job,info['plan']))

    def test_failed_and_duplicate_matching_runs_are_rejected(self):
        for problem in ('failed','duplicate'):
            with self.subTest(problem=problem),tempfile.TemporaryDirectory() as d:
                root=self.fixture(d);info=validate_plan(root);job=info['jobs'][0]
                self.fake_run(root,job,info['plan'],status='failed' if problem=='failed' else 'completed')
                if problem=='duplicate':self.fake_run(root,job,info['plan'],suffix='second')
                with self.assertRaises(RuntimeError):matching_run(root,job,info['plan'])

    def test_runner_reuses_only_indexed_runs_and_detects_changed_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            root=self.fixture(d,commit=True);info=validate_plan(root)
            def fake_launch(actual_root,job):self.fake_run(actual_root,job,info['plan'])
            with patch('dqn_gridworld.study.verify_runtime'),patch('dqn_gridworld.study.prior_evidence',return_value={}):
                with patch('dqn_gridworld.study.launch_job',side_effect=fake_launch) as launched,redirect_stdout(io.StringIO()):
                    index=run_study(root)
                self.assertEqual(launched.call_count,10)
                saved=json.loads(index.read_text())
                self.assertEqual(saved['status'],'completed')
                self.assertEqual(len(saved['completed_runs']),10)
                self.assertFalse(saved['final_assessment_performed'])
                with patch('dqn_gridworld.study.launch_job',side_effect=AssertionError('must not retrain')),redirect_stdout(io.StringIO()):
                    run_study(root)
                entry=saved['completed_runs'][0]
                (root/entry['run_path']/'best.pt').write_bytes(b'changed checkpoint')
                with self.assertRaisesRegex(RuntimeError,'changed or disappeared'):
                    run_study(root)

    def test_unregistered_existing_full_run_is_not_silently_selected(self):
        with tempfile.TemporaryDirectory() as d:
            root=self.fixture(d,commit=True);info=validate_plan(root)
            self.fake_run(root,info['jobs'][0],info['plan'])
            with patch('dqn_gridworld.study.verify_runtime'),patch('dqn_gridworld.study.prior_evidence',return_value={}):
                with self.assertRaisesRegex(RuntimeError,'Unregistered full run'):
                    run_study(root)

    def test_interruption_during_resume_keeps_all_previously_completed_entries(self):
        with tempfile.TemporaryDirectory() as d:
            root=self.fixture(d,commit=True);info=validate_plan(root)
            def fake_launch(actual_root,job):self.fake_run(actual_root,job,info['plan'])
            with patch('dqn_gridworld.study.verify_runtime'),patch('dqn_gridworld.study.prior_evidence',return_value={}):
                with patch('dqn_gridworld.study.launch_job',side_effect=fake_launch),redirect_stdout(io.StringIO()):
                    index=run_study(root)
                actual_validate=validate_plan
                calls=[0]
                def interrupt(actual_root,*args,**kwargs):
                    calls[0]+=1
                    if calls[0]==3:raise KeyboardInterrupt('resume interruption fixture')
                    return actual_validate(actual_root,*args,**kwargs)
                with patch('dqn_gridworld.study.validate_plan',side_effect=interrupt),redirect_stdout(io.StringIO()):
                    with self.assertRaises(KeyboardInterrupt):run_study(root)
                saved=json.loads(index.read_text())
                self.assertEqual(saved['status'],'stopped')
                self.assertEqual(len(saved['completed_runs']),10)


if __name__=='__main__':
    unittest.main()
