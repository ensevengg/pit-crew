"""Live view of Kaggle notebook eval runs (kaggle_push.py), at http://127.0.0.1:8766.

Usage:
  .venv/bin/python scripts/kaggle_live.py k34f k35c2 [--port 8766] [--every 60]
  .venv/bin/python scripts/kaggle_live.py --gstyle k25 k35c2   # gstyle runs (kaggle_push_gs.py)
  .venv/bin/python scripts/kaggle_live.py ... --host "$(tailscale ip -4)"   # view over Tailscale

--gstyle follows the kernels pit-crew-gs-<run> on the 26 Google-style tasks
(archive/research_notes/2026-11-18-gpu-ideas/gstyle/sound26.txt), reads graded results from
results/kaggle-gs-<run>/results, and shows no baseline (those tasks have no earlier runs).

It follows each notebook's live log stream (the agent's transcript, plus one line per finished
task: Phase 1 time, tool calls, patch size), and every --every seconds reads `kaggle kernels status`
and `kaggle quota`. It compares each finished task with
the same task in the earlier 8-minute, 28-call k13-family runs (BASELINE). Solves are not known until
the patches are graded locally; until then the page shows an estimate (each finished task's earlier
solve rate, 0 if its patch is empty). Once results/kaggle-<run>/results/graded exists, it shows the
real count. Read-only; the page is scripts/kaggle_live.html, reread on every load.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAGE = Path(__file__).with_name('kaggle_live.html')
KAGGLE = str(ROOT / '.venv/bin/kaggle')
BASELINE = ['k11', 'k15', 'k17b', 'k18', 'k23', 'k26']
TASKS = [t.strip() for t in (ROOT / 'eval/kaggle40.txt').read_text().split() if t.strip()]
SLUG_PREFIX = 'woonerv/pit-crew-eval-'
RESULTS_PREFIX = 'kaggle-'
TASK_LINE = re.compile(r'\[\s*([\d.]+) min\] \[(\d+)/(\d+)\] (\S+): phase1 (\d+)s, tools (\S+), '
                       r'patch (\S+), error (.*)$')
MIN_LINE = re.compile(r'\[\s*([\d.]+) min\] (.*)$')

state: dict = {'runs': {}, 'quota': None, 'updated': None}
lock = threading.Lock()
streams: dict = {}  # run -> list of stdout lines from the live log stream
TOOL = re.compile(r'^\s*\[\s*([\d.]+)s\] \S+\s+(read_file|run_command|edit_file|write_file|submit_patch|get_status)\b')
STEP = re.compile(r'^\s*\[\s*([\d.]+)s\]')


def stream_logs(run: str) -> None:
    """Follow the notebook's live log (SSE while running; the stream replays from the start)."""
    from kaggle.api.kaggle_api_extended import KaggleApi
    while True:
        lines: list[str] = []
        try:
            api = KaggleApi()
            api.authenticate()
            buf = ''
            for e in api.kernels_logs_stream(f'{SLUG_PREFIX}{run}'):
                if e.get('stream_name', 'stdout') != 'stdout':
                    continue
                d = e.get('data', '')
                try:
                    d = d.encode('latin-1').decode('utf-8')
                except (UnicodeEncodeError, UnicodeDecodeError):
                    pass
                buf += d
                *done, buf = buf.split('\n')
                lines.extend(done)
                with lock:
                    streams[run] = lines
        except Exception as ex:  # noqa: BLE001
            lines.append(f'[stream error: {ex}]')
            with lock:
                streams[run] = lines
        time.sleep(30)


def kaggle(*args: str, timeout: int = 120) -> str:
    try:
        p = subprocess.run([KAGGLE, *args], capture_output=True, text=True, timeout=timeout)
        return '\n'.join(l for l in (p.stdout + p.stderr).splitlines() if 'outdated' not in l)
    except Exception as e:  # noqa: BLE001
        return f'error: {e}'


def load_baseline() -> dict:
    per: dict = {t: {'solved': [], 'phase1': [], 'tools': [], 'empty': []} for t in TASKS}
    for run in BASELINE:
        d = ROOT / f'results/kaggle-{run}/results'
        timing = {}
        if (d / 'timing.jsonl').exists():
            for line in (d / 'timing.jsonl').read_text().splitlines():
                r = json.loads(line)
                timing[r['instance_id']] = r
        if not (d / 'task_results.jsonl').exists():
            continue
        for line in (d / 'task_results.jsonl').read_text().splitlines():
            r = json.loads(line)
            t = r['instance_id']
            if t not in per:
                continue
            per[t]['solved'].append(bool(r.get('resolved')))
            per[t]['empty'].append((r.get('agent_patch_size') or 0) == 0)
            if t in timing:
                per[t]['phase1'].append(timing[t].get('phase1_s') or 0)
                per[t]['tools'].append(timing[t].get('tool_calls') or 0)
    out = {}
    for t, v in per.items():
        n = len(v['solved']) or 1
        out[t] = {'solve_rate': sum(v['solved']) / n,
                  'phase1': statistics.median(v['phase1']) if v['phase1'] else None,
                  'tools': statistics.median(v['tools']) if v['tools'] else None,
                  'empty_rate': sum(v['empty']) / n, 'runs': len(v['solved'])}
    return out


def graded(run: str) -> dict | None:
    d = ROOT / f'results/{RESULTS_PREFIX}{run}/results'
    if not (d / 'graded').exists() or not (d / 'task_results.jsonl').exists():
        return None
    rows = [json.loads(l) for l in (d / 'task_results.jsonl').read_text().splitlines() if l.strip()]
    return {r['instance_id']: bool(r.get('resolved')) for r in rows}


def poll_run(run: str, base: dict) -> dict:
    slug = f'{SLUG_PREFIX}{run}'
    status = kaggle('kernels', 'status', slug)
    m = re.search(r'Status\.(\w+)', status)
    with lock:
        lines = list(streams.get(run, []))
    tasks, events, last_task_line = [], [], -1
    for n_line, line in enumerate(lines):
        tm = TASK_LINE.search(line)
        if tm:
            mins, i, n, tid, p1, tools, patch, err = tm.groups()
            b = base.get(tid, {})
            tasks.append({'i': int(i), 'n': int(n), 'task': tid, 'min': float(mins), 'phase1': int(p1),
                          'tools': None if tools == 'None' else int(tools),
                          'patch': None if patch == 'None' else int(patch),
                          'error': err.strip("'\"") or None, 'base_phase1': b.get('phase1'),
                          'base_tools': b.get('tools'), 'base_solve': b.get('solve_rate')})
            last_task_line = n_line
        mm = MIN_LINE.search(line)
        if mm:
            events.append({'min': float(mm.group(1)), 'text': mm.group(2)[:240]})
    cur_lines = [l for l in lines[last_task_line + 1:] if STEP.match(l) or l.startswith(' ')]
    steps = [STEP.match(l) for l in cur_lines]
    current = None
    if cur_lines and len(tasks) < len(TASKS) and m and m.group(1) == 'RUNNING':
        tid = TASKS[len(tasks)]
        current = {'task': tid, 'elapsed': max(float(x.group(1)) for x in steps if x) if any(steps) else 0,
                   'calls': sum(1 for l in cur_lines if TOOL.match(l)),
                   'base_phase1': base.get(tid, {}).get('phase1'), 'base_solve': base.get(tid, {}).get('solve_rate'),
                   'transcript': '\n'.join(cur_lines[-80:])[-12000:]}
    g = graded(run)
    for t in tasks:
        t['solved'] = g.get(t['task']) if g else None
    return {'run': run, 'current': current, 'status': m.group(1) if m else status[:200], 'tasks': tasks,
            'events': events[-40:], 'graded': g is not None, 'total': len(TASKS),
            'url': f'https://www.kaggle.com/code/{slug}'}


def poller(runs: list[str], every: int) -> None:
    base = load_baseline()
    with lock:
        state['baseline'] = base
        state['has_baseline'] = bool(BASELINE)
    while True:
        out = {r: poll_run(r, base) for r in runs}
        q = kaggle('quota')
        gpu = re.search(r'GPU\s+([\d.]+)h\s+([\d.]+)h\s+([\d.]+)h', q)
        with lock:
            state['runs'] = out
            state['quota'] = ({'used': float(gpu.group(1)), 'left': float(gpu.group(2)),
                               'total': float(gpu.group(3))} if gpu else None)
            state['updated'] = time.time()
        time.sleep(every)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # quiet
        pass

    def do_GET(self):
        if self.path.startswith('/api/state'):
            with lock:
                body = json.dumps(state).encode()
            ctype = 'application/json'
        else:
            body, ctype = PAGE.read_bytes(), 'text/html; charset=utf-8'
        self.send_response(200)
        self.send_header('Content-Type', ctype)
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('runs', nargs='+')
    p.add_argument('--port', type=int, default=8766)
    p.add_argument('--host', default='127.0.0.1', help='bind address, e.g. the Tailscale IP from `tailscale ip -4`')
    p.add_argument('--every', type=int, default=20)
    p.add_argument('--gstyle', action='store_true', help='gstyle runs: pit-crew-gs-<run>, 26 tasks, no baseline')
    a = p.parse_args()
    if a.gstyle:
        global SLUG_PREFIX, RESULTS_PREFIX, TASKS, BASELINE
        SLUG_PREFIX, RESULTS_PREFIX, BASELINE = 'woonerv/pit-crew-gs-', 'kaggle-gs-', []
        TASKS = [t.strip() for t in (ROOT / 'archive/research_notes/2026-11-18-gpu-ideas/gstyle/sound26.txt')
                 .read_text().split() if t.strip()]
    for r in a.runs:
        threading.Thread(target=stream_logs, args=(r,), daemon=True).start()
    threading.Thread(target=poller, args=(a.runs, a.every), daemon=True).start()
    print(f'http://{a.host}:{a.port}', flush=True)
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
