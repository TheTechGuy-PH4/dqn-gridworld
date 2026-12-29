"""Audit selected checkpoints and monitoring evidence without final simulation."""
import argparse
from pathlib import Path
from dqn_gridworld.study_audit import audit_study
from dqn_gridworld.records import write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    parser.add_argument('--output',default='docs/TRAINING_STUDY_AUDIT_LOCAL.json')
    args=parser.parse_args()
    report=audit_study(Path.cwd(),checkpoint_device=args.device,require_committed=True)
    write_json(args.output,report)
    print(f'Verified {report["runs_verified"]} checkpoints and {report["monitoring_episodes_checked"]} monitoring episodes.')
    print(f'Saved: {args.output}')
    print('Reserved final scenarios were not evaluated.')


if __name__=='__main__':
    main()
