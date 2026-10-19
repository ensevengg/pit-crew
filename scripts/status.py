"""Progress of local scoreboard runs: one line per results/<run>, newest last.

Usage:
  .venv/bin/python scripts/status.py            # all runs
  .venv/bin/python scripts/status.py v3 v4      # runs whose name contains any of these
  watch -n 30 .venv/bin/python scripts/status.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    filters = sys.argv[1:]
    running = subprocess.run(['pgrep', '-af', 'run_eval.py'], capture_output=True, text=True).stdout
    rows = []
    for meta in (ROOT / 'results').glob('*/run.json'):
        run = meta.parent
        if filters and not any(f in run.name for f in filters):
            continue
        info = json.loads(meta.read_text())
        results_file = run / 'task_results.jsonl'
        results = [json.loads(l) for l in results_file.read_text().splitlines() if l.strip()] \
            if results_file.exists() else []
        total, done = len(info['task_ids']), len(results)
        resolved = sum(str(r.get('resolved')).lower() == 'true' for r in results)
        started = time.mktime(time.strptime(info['started'], '%Y-%m-%d %H:%M:%S'))
        if f'--name {run.name} ' in running or running.rstrip().endswith(f'--name {run.name}'):
            elapsed = time.time() - started
            eta = f'~{elapsed / done * (total - done) / 60:.0f} min left' if done else 'starting'
            state = f'RUNNING  {eta}'
        else:
            state = 'done' if done == total else 'stopped'
        rows.append((started, f'{run.name:22} {done:3}/{total:<3} done  {resolved:2} resolved  '
                              f'started {info["started"][5:16]}  {state}'))
    for _, line in sorted(rows):
        print(line)
    queued = subprocess.run(['pgrep', '-af', 'queue-v'], capture_output=True, text=True).stdout
    for line in queued.splitlines():
        print('queued:', line.split()[-1])


if __name__ == '__main__':
    main()
