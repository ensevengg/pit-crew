"""Summarize a run_eval.py results dir: one row per task plus totals.

Usage: .venv/bin/python scripts/summarize.py results/<name> [results/<other> ...]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def task_rows(results: Path) -> list[dict]:
    rows = []
    for line in (results / 'task_results.jsonl').read_text().splitlines():
        r = json.loads(line)
        trace_path = results / 'traces' / f"trace_{r['instance_id']}.json"
        steps, metrics = [], {}
        if trace_path.exists():
            trace = json.loads(trace_path.read_text())
            steps = trace.get('steps', [])
            metrics = trace.get('final_metrics', {})
        elapsed = [s.get('extra', {}).get('elapsed_s') or 0 for s in steps]
        err = (r.get('error') or '')
        rows.append({
            'task': r['instance_id'],
            'ok': r['resolved'],
            'patch': r.get('agent_patch_size', 0),
            'tools': r.get('tool_calls') or 0,
            'llm': r.get('total_llm_calls') or 0,
            'agent_s': max(elapsed, default=0),
            'total_s': r.get('duration_seconds', 0),
            'out_tok': metrics.get('total_completion_tokens', 0),
            'in_tok': metrics.get('total_prompt_tokens', 0),
            'error': err.split('\n')[0][:70],
        })
    return rows


def summarize(results: Path) -> None:
    rows = task_rows(results)
    run = json.loads((results / 'run.json').read_text()) if (results / 'run.json').exists() else {}
    print(f'\n## {results.name}  budgets={run.get("budgets")}  time_scale={run.get("time_scale")}')
    print(f'{"task":<16}{"ok":>4}{"patch":>7}{"tools":>6}{"llm":>5}{"agent_s":>9}{"out_tok":>9}{"in_tok":>9}  error')
    for r in sorted(rows, key=lambda r: r['task']):
        print(f'{r["task"]:<16}{"Y" if r["ok"] else ".":>4}{r["patch"]:>7}{r["tools"]:>6}{r["llm"]:>5}'
              f'{r["agent_s"]:>9.0f}{r["out_tok"]:>9}{r["in_tok"]:>9}  {r["error"]}')
    n = len(rows)
    if not n:
        return
    solved = sum(r['ok'] for r in rows)
    patched = sum(r['patch'] > 0 for r in rows)
    avg = lambda k: sum(r[k] for r in rows) / n
    print(f'resolved {solved}/{n} ({solved / n:.0%}) | non-empty patch {patched}/{n} | '
          f'avg tools {avg("tools"):.1f}, llm calls {avg("llm"):.1f}, agent {avg("agent_s"):.0f}s, '
          f'out tokens {avg("out_tok"):.0f}, in tokens {avg("in_tok"):.0f}')


if __name__ == '__main__':
    for arg in sys.argv[1:]:
        summarize(Path(arg))
