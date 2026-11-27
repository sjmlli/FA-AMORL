"""Usage: python -m benchmark.replay data/NAME.json deadlines/NAME.csv submissions/SCHEDULE.csv"""
import json
import sys
from .core import replay_schedule

if __name__ == '__main__':
    if len(sys.argv) != 4:
        raise SystemExit('Usage: python -m benchmark.replay DATA.json DEADLINE.csv SCHEDULE.csv')
    print(json.dumps(replay_schedule(*sys.argv[1:]), indent=2))
