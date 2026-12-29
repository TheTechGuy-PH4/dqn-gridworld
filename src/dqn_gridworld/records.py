"""Run records for NumPy baselines, without importing a neural framework."""
import csv
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version, PackageNotFoundError
import json
from pathlib import Path
import platform
import subprocess
import sys
from uuid import uuid4


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def write_csv(path, rows, columns):
    with Path(path).open('w', newline='', encoding='utf-8') as output:
        writer = csv.DictWriter(output, fieldnames=columns, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def initialize_run(root, family, config, mode):
    root = Path(root).resolve()
    def git(*args):
        result = subprocess.run(['git', *args], cwd=root, capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else None
    commit, status = git('rev-parse', 'HEAD'), git('status', '--porcelain')
    timestamp = datetime.now(timezone.utc)
    run_id = timestamp.strftime('%Y%m%dT%H%M%SZ') + '-' + mode + '-' + uuid4().hex[:8]
    destination = root / 'results' / family / run_id
    destination.mkdir(parents=True, exist_ok=False)
    packages = {}
    for name in ('numpy', 'torch', 'matplotlib'):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    record = {
        'schema_version': 1, 'family': family, 'run_id': run_id, 'mode': mode,
        'status': 'running', 'started_utc': timestamp.isoformat(),
        'git_commit': commit, 'git_status_before_run': status,
        'config_sha256': json_digest(config),
        'source_sha256': {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted((root / 'src/dqn_gridworld').glob('*.py'))},
        'python': platform.python_version(), 'platform': platform.platform(),
        'packages': packages, 'device': 'cpu', 'final_assessment_performed': False,
    }
    write_json(destination / 'config.json', config)
    write_json(destination / 'run.json', record)
    freeze = subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True)
    if freeze.returncode != 0:
        record.update(status='failed', failure='Could not capture package inventory.')
        write_json(destination / 'run.json', record)
        raise RuntimeError(record['failure'])
    (destination / 'packages.txt').write_text(freeze.stdout, encoding='utf-8')
    return destination, record
