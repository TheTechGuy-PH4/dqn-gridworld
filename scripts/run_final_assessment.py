"""Execute or dry-run the registered reserved final policy assessment."""
import argparse
from pathlib import Path
from dqn_gridworld.final_assessment import run_final_assessment


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    run_final_assessment(Path.cwd(),dry_run=args.dry_run)


if __name__=='__main__':
    main()
