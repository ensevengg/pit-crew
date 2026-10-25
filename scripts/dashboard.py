"""Live dashboard for local scoreboard runs, at http://127.0.0.1:8765.

Usage:
  .venv/bin/python scripts/dashboard.py e4b-k2 e4b-k10b [--ref k2 --ref k10] [--port 8765]

Shows each run's progress, the current task's transcript as it streams in (results/<run>/logs/),
per-task outcomes side by side, the leak counts from scripts/leak_stats.py (--ref adds finished
Kaggle runs for comparison), vLLM throughput from :8000/metrics, the GPU, and the latest Kaggle
submission (checked every 10 min). Read-only; the page is scripts/dashboard.html, reread on every load.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import re
import subprocess
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import leak_stats

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / 'results'
PAGE = Path(__file__).with_name('dashboard.html')
ANSI = re.compile(r'\x1b\[[0-9;]*m')
EVENT = re.compile(r'^\s*\[\s*([\d.]+)s\]\s?(.*)$')
TOOL_CALL = re.compile(r'^\S+\s+(run_command|read_file|edit_file|write_file|get_code_neighbors'
                       r'|search_similar_code|get_code_subgraph)\b')

samples: collections.deque = collections.deque(maxlen=180)  # (time, generated tokens/s), every 5 s
live: dict = {'gpu': None, 'vllm': None, 'kaggle': None}
first_seen: dict = {}  # (run, task) -> estimated task start, since logs carry only relative times
leak_cache: dict = {}


def sample_forever() -> None:
    last = None
    while True:
        try:
            text = urllib.request.urlopen('http://127.0.0.1:8000/metrics', timeout=2).read().decode()
            m = {k: float(v) for k, v in re.findall(r'^vllm:(\w+)\{[^}]*\} (\S+)$', text, re.M)}
            now, gen = time.time(), m.get('generation_tokens_total', 0.0)
            if last and gen >= last[1]:
                samples.append((now, (gen - last[1]) / (now - last[0])))
            last = (now, gen)
            live['vllm'] = {'running': m.get('num_requests_running'), 'waiting': m.get('num_requests_waiting'),
                            'kv': m.get('kv_cache_usage_perc')}
        except (OSError, ValueError):
            live['vllm'], last = None, None
        try:
            out = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total,'
                                  'temperature.gpu,power.draw', '--format=csv,noheader,nounits'],
                                 capture_output=True, text=True, timeout=5).stdout
            util, used, total, temp, power = [x.strip() for x in out.splitlines()[0].split(',')]
            live['gpu'] = {'util': float(util), 'mem_used': float(used), 'mem_total': float(total),
                           'temp': float(temp), 'power': float(power) if power[:1].isdigit() else None}
        except (OSError, IndexError, ValueError, subprocess.TimeoutExpired):
            live['gpu'] = None
        time.sleep(5)


def kaggle_forever() -> None:
    while True:
        try:
            out = subprocess.run(['kaggle', 'competitions', 'submissions', 'gemma-4-developer-agent', '-v'],
                                 capture_output=True, text=True, timeout=90).stdout
            row = next(csv.DictReader(l for l in out.splitlines() if not l.startswith('Warning')))
            live['kaggle'] = {'ref': row['ref'], 'date': row['date'][:16],
                              'status': row['status'].replace('SubmissionStatus.', ''),
                              'score': row['publicScore'], 'checked': time.time()}
        except (OSError, KeyError, StopIteration, subprocess.TimeoutExpired):
            live['kaggle'] = {'status': 'UNAVAILABLE', 'checked': time.time()}
        time.sleep(600)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


def leaks(d: Path) -> dict | None:
    results = d / 'task_results.jsonl'
    if not results.exists():
        return None
    key = (results.stat().st_mtime, len(list(d.glob('traces/*.json'))))
    if leak_cache.get(d, (None,))[0] != key:
        leak_cache[d] = (key, leak_stats.stats(str(d)) | {'tasks': len(read_jsonl(results))})
    return leak_cache[d][1]


def transcript(log: Path) -> tuple[list, int]:
    """[seconds, text] per event from a task's live log, plus its tool-call count so far."""
    events: list = []
    for line in ANSI.sub('', log.read_text(errors='replace')).splitlines():
        m = EVENT.match(line)
        if m:
            events.append([float(m.group(1)), m.group(2).strip()])
        elif events and line.strip():
            events[-1][1] += ' ' + line.strip()
    return events, sum(bool(TOOL_CALL.match(text)) for _, text in events)


def run_state(name: str, procs: str) -> dict:
    d = RESULTS / name
    info = json.loads((d / 'run.json').read_text())
    budgets = info['budgets']
    results = {r['instance_id']: r for r in read_jsonl(d / 'task_results.jsonl')}
    running = any(re.search(rf'--name {re.escape(name)}(\s|$)', l) for l in procs.splitlines())
    started = time.mktime(time.strptime(info['started'], '%Y-%m-%d %H:%M:%S'))
    tasks = {}
    for t in info['task_ids']:
        r = results.get(t)
        if not r:
            tasks[t] = {'state': 'queued'}
            continue
        size, calls, dur = int(r['agent_patch_size']), int(r['tool_calls']), float(r['duration_seconds'])
        tasks[t] = {'state': 'solved' if str(r['resolved']).lower() == 'true' else 'empty' if size == 0 else 'failed',
                    'dur': dur, 'calls': calls, 'patch': size,
                    'hit_time': dur >= budgets['max_time_minutes'] * 60 * 0.97,
                    'hit_calls': calls >= budgets['max_tool_calls'],
                    'error': None if str(r.get('error')) == 'None' else r.get('error')}
    current = None
    logs = [p for p in d.glob('logs/*.log') if p.stem not in results and p.stem in tasks]
    if running and logs:
        log = max(logs, key=lambda p: p.stat().st_mtime)
        events, calls = transcript(log)
        start = first_seen.setdefault((name, log.stem), time.time() - (events[-1][0] if events else 0))
        current = {'task': log.stem, 'started': start, 'calls': calls, 'events': events[-120:]}
        tasks[log.stem] = {'state': 'running', 'calls': calls}
    done = len(results)
    elapsed = time.time() - started
    return {'name': name, 'submission': info['submission'].replace(str(ROOT) + '/', ''), 'budgets': budgets,
            'total': len(info['task_ids']), 'done': done, 'running': running, 'started': started,
            'eta': elapsed / done * (len(info['task_ids']) - done) if running and done else None,
            'tasks': tasks, 'current': current, 'leaks': leaks(d)}


def state(runs: list[str], refs: list[str]) -> dict:
    procs = subprocess.run(['pgrep', '-af', 'run_eval.py'], capture_output=True, text=True).stdout
    return {'now': time.time(), 'gpu': live['gpu'], 'vllm': live['vllm'], 'kaggle': live['kaggle'],
            'tokens': list(samples), 'runs': [run_state(r, procs) for r in runs],
            'refs': [{'name': r, 'leaks': leaks(RESULTS / f'kaggle-{r}' / 'results')} for r in refs]}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('runs', nargs='+', help='local runs under results/')
    p.add_argument('--ref', action='append', default=[], help='finished Kaggle run to compare leaks with')
    p.add_argument('--port', type=int, default=8765)
    args = p.parse_args()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == '/api/state':
                body, ctype = json.dumps(state(args.runs, args.ref)).encode(), 'application/json'
            elif self.path in ('/', '/index.html'):
                body, ctype = PAGE.read_bytes(), 'text/html; charset=utf-8'
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header('Content-Type', ctype)
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_) -> None:
            pass

    threading.Thread(target=sample_forever, daemon=True).start()
    threading.Thread(target=kaggle_forever, daemon=True).start()
    print(f'http://127.0.0.1:{args.port}')
    ThreadingHTTPServer(('127.0.0.1', args.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
