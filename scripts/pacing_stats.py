"""Pacing metrics for Kaggle runs (from the 2026-11-08 failure anatomy).

For each run: solves on all 40 tasks and on the 29 winnable ones (the 40 minus the 11 that no config
can win, see AGENTS.md "Fifteenth round"), calls from the first read of a gold-patch file to the
first edit_file attempt, reads before the first edit, median read_file span, empty patches, and
Phase 1 seconds per task.

Usage: .venv/bin/python scripts/pacing_stats.py k13 k17b k23 ...
"""

from __future__ import annotations

import json
import re
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UNWINNABLE = {  # spec not knowable from the issue (7) + 100-650-line features (4)
    'fastapi_14479', 'fastapi_14487', 'fastapi_15023', 'rich_3105', 'rich_3944', 'rich_3942', 'rich_3953',
    'fastapi_14609', 'fastapi_15800', 'fastapi_14953', 'fastapi_14306'}


def gold_files() -> dict[str, set[str]]:
    out = {}
    with open(ROOT / 'data/competition/tasks.jsonl') as f:
        for line in f:
            t = json.loads(line)
            out[t['instance_id']] = set(re.findall(r'^\+\+\+ b/(\S+)', t['patch'], re.M))
    return out


def is_read(fn: str, a: dict) -> bool:
    return fn == 'read_file' or (fn == 'run_command' and bool(re.search(r'\b(sed -n|cat|head|tail)\b', str(a.get('command', '')))))


def run_stats(run: str, gold: dict[str, set[str]]) -> dict:
    rd = ROOT / f'results/kaggle-{run}/results'
    res = [json.loads(l) for l in (rd / 'task_results.jsonl').read_text().splitlines()]
    gaps, pre_reads, spans, empty = [], [], [], 0
    for r in res:
        iid = r['instance_id']
        p = rd / 'patches' / f'{iid}.patch'
        empty += not (p.exists() and p.read_text().strip())
        tp = rd / 'traces' / f'trace_{iid}.json'
        if not tp.exists():
            continue
        seq = []
        for s in json.loads(tp.read_text())['steps']:
            for tc in s.get('tool_calls') or []:
                fn, a = tc['function_name'], tc.get('arguments') or {}
                if fn in ('get_status', 'submit_patch'):
                    continue
                path = str(a.get('filepath', '')).removeprefix('/workspace/')
                gold_read = fn == 'read_file' and bool(path) and any(path.endswith(g) or g.endswith(path) for g in gold[iid])
                seq.append((fn, gold_read, is_read(fn, a)))
                if fn == 'read_file' and a.get('end_line'):
                    try:
                        spans.append(int(a['end_line']) - int(a.get('start_line', 1)) + 1)
                    except (TypeError, ValueError):
                        pass
        e = next((i for i, x in enumerate(seq) if x[0] == 'edit_file'), len(seq))
        g = next((i for i, x in enumerate(seq) if x[1]), None)
        pre_reads.append(sum(x[2] for x in seq[:e]))
        if g is not None and g < e:
            gaps.append(e - g - 1)
    timing = rd / 'timing.jsonl'
    ph1 = [json.loads(l).get('phase1_s') for l in timing.read_text().splitlines()] if timing.exists() else []
    ph1 = [x for x in ph1 if x]
    win = [r for r in res if r['instance_id'] not in UNWINNABLE]
    return {
        'run': run, 'tasks': len(res), 'solved': sum(r['resolved'] for r in res),
        'winnable': f"{sum(r['resolved'] for r in win)}/{len(win)}",
        'gold_read_to_edit': round(st.mean(gaps), 1) if gaps else None,
        'reads_before_edit': round(st.mean(pre_reads), 1) if pre_reads else None,
        'median_read_span': st.median(spans) if spans else None,
        'empty': empty, 'phase1_s': round(st.mean(ph1)) if ph1 else None,
    }


def main() -> None:
    gold = gold_files()
    rows = [run_stats(r, gold) for r in sys.argv[1:]]
    cols = list(rows[0])
    print(' | '.join(cols))
    for r in rows:
        print(' | '.join(str(r[c]) for c in cols))


if __name__ == '__main__':
    main()
