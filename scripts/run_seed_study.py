"""Run the predeclared GridWorld study; use --dry-run to inspect commands."""
import argparse
from pathlib import Path
from dqn_gridworld.study import run_study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', default='configs/seed-study.json')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    run_study(Path.cwd(), plan_path=args.plan, dry_run=args.dry_run)


if __name__ == '__main__':
    main()
