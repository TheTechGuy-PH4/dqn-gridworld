"""Frozen-config sequential study execution. No final assessment is run here."""
from __future__ import annotations
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import os
from .config import TrainConfig
from .tabular import TabularConfig
from .records import json_digest, write_json


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _git(root, *arguments):
    result = subprocess.run(['git', *arguments], cwd=root, capture_output=True, check=False)
    if result.returncode != 0:
        raise RuntimeError('Git check failed: ' + result.stderr.decode(errors='replace').strip())
    return result.stdout


def validate_plan(root, plan_path='configs/seed-study.json', *, require_committed=False):
    root = Path(root).resolve()
    path = root / plan_path
    plan = json.loads(path.read_text(encoding='utf-8'))
    if plan.get('schema_version') != 1 or plan.get('study_id') != 'gridworld-dqn-vs-tabular-v1':
        raise ValueError('Unsupported study plan.')
    seeds = plan['training_seeds']
    if (len(seeds) != 5 or len(set(seeds)) != 5
            or any(type(s) is not int or s < 0 for s in seeds)):
        raise ValueError('The study must declare five unique nonnegative integer seeds.')
    if plan['monitoring'] != {
            'seed_start': 100000, 'episodes': 30, 'every_training_steps': 1000,
            'max_steps': 200, 'gamma': .99,
            'selection_metric': 'mean_discounted_return', 'selection_direction': 'maximum',
            'tie_rule': 'earliest_checkpoint'}:
        raise ValueError('Monitoring protocol differs from this study version.')
    final = plan['reserved_final_assessment']
    if final != {'seed_start': 900000, 'episodes': 5000, 'max_steps': 200,
                 'status': 'reserved_not_executed_by_training_runner'}:
        raise ValueError('Final-assessment reservation differs from this study version.')
    if plan['devices'] != {'dqn': 'cuda', 'tabular': 'cpu'}:
        raise ValueError('Study devices must be explicit: DQN CUDA and tabular CPU.')
    source_names = ('__init__.py', 'environment.py', 'evaluation.py', 'config.py',
                    'agent.py', 'replay.py', 'train.py', 'evaluate_checkpoint.py',
                    'planning.py', 'records.py', 'baselines.py', 'tabular.py', 'study.py')
    required = {'src/dqn_gridworld/' + n for n in source_names}
    required.update(('scripts/run_seed_study.py', 'configs/dqn.json', 'configs/tabular.json',
                     'configs/baselines.json', 'docs/SEED_STUDY_PLAN.md'))
    expected_jobs = [(family, seed, f'configs/seed-study/{family}-seed-{seed}.json')
                     for seed in seeds for family in ('dqn', 'tabular')]
    if [(j['family'], j['seed'], j['config']) for j in plan['jobs']] != expected_jobs:
        raise ValueError('Job order or configurations differ from the declared interleaved study.')
    required.update(p for _, _, p in expected_jobs)
    hashes = plan['frozen_files_sha256']
    if not required <= set(hashes):
        raise ValueError('Study manifest omits required source, protocol or configuration files.')
    for relative, expected in hashes.items():
        safe = Path(relative)
        if safe.is_absolute() or '..' in safe.parts:
            raise ValueError('Invalid frozen-file path.')
        actual = root / safe
        if not actual.is_file() or digest(actual) != expected:
            raise RuntimeError(f'Frozen file changed or missing: {relative}')
    jobs = []
    for family, seed, relative in expected_jobs:
        raw = json.loads((root / relative).read_text(encoding='utf-8'))
        cls = TrainConfig if family == 'dqn' else TabularConfig
        cfg = cls.from_dict(raw)
        expected = TrainConfig(seed=seed, device='cuda') if family == 'dqn' else TabularConfig(seed=seed)
        if cfg != expected:
            raise ValueError(f'Full-run configuration differs from the fixed v1 settings: {relative}')
        normalized = json.loads(json.dumps(cfg.to_dict()))
        jobs.append({'key': f'{family}-seed-{seed}', 'family': family, 'seed': seed,
                     'config': relative, 'config_sha256': json_digest(normalized),
                     'resolved_config': normalized})
    info = {'plan': plan, 'jobs': jobs, 'plan_path': plan_path,
            'plan_file_sha256': digest(path), 'frozen_commit': None}
    if require_committed:
        committed = _git(root, 'show', f'HEAD:{plan_path}')
        if committed != path.read_bytes():
            raise RuntimeError('Study plan differs from HEAD; commit the reviewed protocol first.')
        tracked = set(_git(root, 'ls-tree', '-r', '--name-only', 'HEAD').decode().splitlines())
        if not required <= tracked:
            raise RuntimeError('Required study files are not all committed.')
        changed = _git(root, 'diff', '--name-only', 'HEAD', '--', *sorted(hashes)).decode().strip()
        if changed:
            raise RuntimeError('Frozen study files have uncommitted changes: ' + changed)
        info['frozen_commit'] = _git(root, 'log', '-1', '--format=%H', '--', plan_path).decode().strip()
    return info


def command_for(root, job):
    module = 'dqn_gridworld.train' if job['family'] == 'dqn' else 'dqn_gridworld.tabular'
    return [sys.executable, '-m', module, '--config', str(Path(root) / job['config'])]


def matching_run(root, job, plan):
    """Reject failed/ambiguous matches rather than silently selecting a good run."""
    candidates = []
    required_source = {k: v for k, v in plan['frozen_files_sha256'].items() if k.startswith('src/')}
    for meta_path in sorted((Path(root) / 'results' / job['family']).glob('*/run.json')):
        record = json.loads(meta_path.read_text(encoding='utf-8'))
        if record.get('mode') != 'full' or record.get('training_seed') != job['seed']:
            continue
        if record.get('config_sha256') != job['config_sha256']:
            continue
        for path, sha in required_source.items():
            if record.get('source_sha256', {}).get(path) != sha:
                raise RuntimeError(f'Matching configuration has different source: {meta_path}; inspect it.')
        if record.get('status') != 'completed':
            raise RuntimeError(f'Matching run is {record.get("status")}: {meta_path}; preserve and inspect it.')
        expected_updates = 39800 if job['family'] == 'dqn' else 40000
        if (record.get('updates') != expected_updates or record.get('monitoring_evaluations') != 40
                or record.get('device') != ('cuda' if job['family'] == 'dqn' else 'cpu')
                or record.get('checkpoint_restoration_verified') is not True
                or record.get('final_assessment_performed') is not False):
            raise RuntimeError(f'Completed run does not satisfy the frozen protocol: {meta_path}')
        folder = meta_path.parent
        cfg = json.loads((folder / 'config.json').read_text())
        if cfg != job['resolved_config'] or json_digest(cfg) != record['config_sha256']:
            raise RuntimeError(f'Resolved run configuration differs: {folder}')
        metrics = json.loads((folder / 'metrics.json').read_text())
        if (metrics.get('assessment_role') != 'monitoring_used_for_checkpoint_selection'
                or metrics.get('diagnostic_only') is not False
                or metrics.get('selected_training_step') != record.get('selected_training_step')):
            raise RuntimeError(f'Metrics have an unexpected assessment role: {folder}')
        best = 'best.pt' if job['family'] == 'dqn' else 'best.npz'
        last = 'last.pt' if job['family'] == 'dqn' else 'last.npz'
        history = 'loss.csv' if job['family'] == 'dqn' else 'updates.csv'
        artifacts = ('run.json', 'config.json', 'metrics.json', best, last, history,
                     'packages.txt', 'training-episodes.csv', 'monitoring-evaluations.json',
                     'best-policy.json', 'best-monitoring-evaluation.json')
        hashes = {}
        for name in artifacts:
            path = folder / name
            if not path.is_file() or path.stat().st_size == 0:
                raise RuntimeError(f'Missing or empty run artifact: {path}')
            hashes[name] = digest(path)
        candidates.append({'key': job['key'], 'family': job['family'], 'seed': job['seed'],
                           'run_path': folder.relative_to(root).as_posix(),
                           'config_sha256': job['config_sha256'],
                           'source_commit': record.get('git_commit'), 'artifact_sha256': hashes})
    if len(candidates) > 1:
        raise RuntimeError(f'Multiple matching completed runs for {job["key"]}; do not choose by score.')
    return candidates[0] if candidates else None


def prior_evidence(root, plan):
    """Capture prior reference/smoke artifact identity without using scores to select runs."""
    result = {}
    for kind, relative in plan['prior_evidence'].items():
        folder = Path(root) / relative
        record = json.loads((folder / 'run.json').read_text())
        if record.get('status') != 'completed' or record.get('final_assessment_performed') is not False:
            raise RuntimeError(f'Prior evidence record is not valid: {folder}')
        if kind == 'model_reference':
            if record.get('sampled_episodes') != 0 or record.get('transition_table_sha256') != plan['transition_table_sha256']:
                raise RuntimeError('Reference transition model differs.')
        elif record.get('mode') != 'smoke' or record.get('checkpoint_restoration_verified') is not True:
            raise RuntimeError(f'Prior diagnostic is not a completed smoke check: {folder}')
        result[kind] = {'run_path': relative,
                        'artifact_sha256': {p.name: digest(p) for p in sorted(folder.iterdir()) if p.is_file()}}
    return result


def verify_runtime(plan):
    expected = plan['runtime_versions']
    actual = {'python': platform.python_version(), **{p: version(p) for p in ('torch', 'numpy', 'matplotlib')}}
    if actual != expected:
        raise RuntimeError(f'Runtime differs from frozen study versions: {actual}')
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('The frozen DQN study requires CUDA.')
    if torch.cuda.get_device_name(0) != plan['expected_dqn_gpu']:
        raise RuntimeError('DQN GPU differs from the declared study hardware.')


def launch_job(root, job):
    environment = dict(os.environ, PYTHONPATH=str(Path(root) / 'src'))
    result = subprocess.run(command_for(root, job), cwd=root, env=environment, check=False)
    if result.returncode:
        raise RuntimeError(f'{job["key"]} stopped with exit code {result.returncode}; inspect saved failure records.')


def run_study(root, *, plan_path='configs/seed-study.json', dry_run=False):
    root = Path(root).resolve()
    info = validate_plan(root, plan_path, require_committed=not dry_run)
    jobs, plan = info['jobs'], info['plan']
    if dry_run:
        for job in jobs:
            print(f'{job["family"]}, seed {job["seed"]}: {shlex.join(command_for(root, job))}')
        print('Dry run: ten full experiments, sequentially; no training or final assessment performed.')
        print('Working files match the prepared plan; actual execution additionally requires committed files and matching runtime.')
        return None
    verify_runtime(plan)
    evidence = prior_evidence(root, plan)
    index_path = root / 'results/seed-study' / info['plan_file_sha256'][:16] / 'index.json'
    previous = json.loads(index_path.read_text()) if index_path.exists() else None
    if previous and previous.get('plan_file_sha256') != info['plan_file_sha256']:
        raise RuntimeError('Existing study index belongs to a different plan.')
    if previous and previous.get('prior_evidence') != evidence:
        raise RuntimeError('Previously indexed reference or smoke evidence changed.')
    previous_entries = {entry['key']: entry for entry in previous['completed_runs']} if previous else {}
    allowed_active = previous.get('active_job') if previous else None
    existing = {}
    for job in jobs:
        candidate = matching_run(root, job, plan)
        if job['key'] in previous_entries:
            if candidate != previous_entries[job['key']]:
                raise RuntimeError(f'Previously indexed run changed or disappeared: {job["key"]}')
        if candidate is not None:
            if job['key'] not in previous_entries and job['key'] != allowed_active:
                raise RuntimeError(f'Unregistered full run exists for {job["key"]}; inspect provenance before including it.')
            existing[job['key']] = candidate
    index_path.parent.mkdir(parents=True, exist_ok=True)
    progress = {
        'study_id': plan['study_id'], 'status': 'running',
        'plan_file_sha256': info['plan_file_sha256'], 'plan_frozen_commit': info['frozen_commit'],
        'execution_start_commit': _git(root, 'rev-parse', 'HEAD').decode().strip(),
        'prior_evidence': evidence, 'completed_runs': [existing[j['key']] for j in jobs if j['key'] in existing], 'active_job': None,
        'final_assessment_performed': False,
    }
    def persist():
        progress['updated_utc'] = datetime.now(timezone.utc).isoformat()
        write_json(index_path, progress)
    persist()
    try:
        for job in jobs:
            validate_plan(root, plan_path, require_committed=True)
            candidate = existing.get(job['key'])
            if candidate is None:
                progress['active_job'] = job['key']
                persist()
                print(f'Starting {job["key"]}', flush=True)
                launch_job(root, job)
                validate_plan(root, plan_path, require_committed=True)
                candidate = matching_run(root, job, plan)
                if candidate is None:
                    raise RuntimeError(f'No valid completed run was saved for {job["key"]}.')
            else:
                print(f'Reusing indexed completed run: {candidate["run_path"]}', flush=True)
            existing[job['key']] = candidate
            progress['completed_runs'] = [existing[j['key']] for j in jobs if j['key'] in existing]
            progress['active_job'] = None
            persist()
        validate_plan(root, plan_path, require_committed=True)
        progress['status'] = 'completed'
        persist()
        print('Completed all ten full training/monitoring runs. Final assessment was not performed.', flush=True)
        print(f'Study index: {index_path.relative_to(root)}', flush=True)
        return index_path
    except BaseException as error:
        progress.update(status='stopped', failure_type=type(error).__name__, failure=str(error))
        persist()
        raise
