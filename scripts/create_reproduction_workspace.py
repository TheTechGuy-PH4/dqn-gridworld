"""Create an isolated registered-training workspace; preserve the evidence release."""
import argparse
from pathlib import Path
import shutil
import shlex
import subprocess
import sys
from dqn_gridworld.publishing import verify_results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination',type=Path,required=True)
    args=parser.parse_args()
    source=Path.cwd().resolve();destination=args.destination.resolve()
    if destination.exists():raise SystemExit(f'Destination already exists; nothing copied: {destination}')
    data=verify_results(source)
    # Source/config/protocol plus prior diagnostics are sufficient for fresh runs.
    names=set(data['plan']['frozen_files_sha256'])
    names.add('configs/seed-study.json')
    for directory in ('src','scripts','tests'):
        names.update(p.relative_to(source).as_posix() for p in (source/directory).rglob('*.py') if '__pycache__' not in p.parts)
    for name in ('.gitignore','.gitattributes','pyproject.toml'):
        names.add(name)
    prior=data['training_index']['prior_evidence']
    for entry in prior.values():names.update(f'{entry["run_path"]}/{name}' for name in entry['artifact_sha256'])
    if any(not (source/name).is_file() for name in names):raise SystemExit('A required source file is missing; nothing copied.')
    destination.mkdir(parents=True,exist_ok=False)
    for name in sorted(names):
        path=destination/name;path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes((source/name).read_bytes())
    (destination/'README.md').write_text(
        '# Independent training reproduction workspace\n\n'
        'Source/configuration snapshot copied from the audited DQN GridWorld evidence release. '
        'Prior smoke/reference records are inherited provenance, not new experiments. '
        'Full-study and final-assessment outputs have not been copied. '
        'The new initial Git commit registers the unchanged training plan for this reproduction.\n\n'
        'Run the full-study script using the verified environment and declared GPU. '
        'Do not describe reused reserved movement seeds as a new independent validation set. '
        'This workspace is intended for independent training reproduction; keep the original release intact.\n',encoding='utf-8')
    subprocess.run(['git','init','-b','main'],cwd=destination,check=True)
    subprocess.run(['git','add','.'],cwd=destination,check=True)
    subprocess.run(['git','commit','-m','reproduction: register frozen GridWorld training snapshot'],cwd=destination,check=True)
    print(f'Created isolated training workspace: {destination}')
    print('The original study workspace and artifacts were not modified.')
    print('Activate/reuse the verified environment, then run from the new directory:')
    print('cd '+shlex.quote(str(destination)))
    print('PYTHONPATH=src '+shlex.join([sys.executable,'scripts/run_seed_study.py','--dry-run']))
    print('PYTHONPATH=src '+shlex.join([sys.executable,'-u','scripts/run_seed_study.py']))


if __name__=='__main__':main()
