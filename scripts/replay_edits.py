"""Replay each failed task's edit_file calls and grade every intermediate tree.

Answers: how often did the agent reach a passing tree and then edit it into a failing one
("coherence collapse")? For every unresolved task in the given Kaggle runs, the snapshot is
unpacked, the trace's successful edit_file calls are re-applied in order with swegemma's own
apply_replacement, and the git diff after each edit is saved. A replay is "faithful" when its
final diff matches the run's real patch on the files it touched (commands like `sed -i` can
change files outside edit_file). Intermediate diffs are then graded in our Docker sandbox.

Usage: .venv/bin/python scripts/replay_edits.py k11 k15 ... [--out results/replay] [--grade]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import tarfile
import tempfile
from collections import defaultdict
from pathlib import Path

from swegemma.edit import apply_replacement

ROOT = Path(__file__).resolve().parent.parent
SNAP = ROOT / 'data/competition/snapshots'


def files_in(diff: str) -> set[str]:
    return {l[6:] for l in diff.splitlines() if l.startswith('+++ b/')}


def file_hunks(diff: str, keep: set[str]) -> str:
    out, cur = [], None
    for l in diff.splitlines():
        if l.startswith('diff --git '):
            cur = l.split(' b/', 1)[1]
        if cur in keep:
            out.append(l)
    return '\n'.join(l for l in out if not l.startswith('index '))


def replay(run_dir: Path, iid: str) -> dict | None:
    trace = json.loads((run_dir / 'traces' / f'trace_{iid}.json').read_text())
    edits = []
    for s in trace['steps']:
        obs = (s.get('observation') or {})
        results = obs.get('results') if isinstance(obs, dict) and 'results' in obs else [obs]
        for i, tc in enumerate(s.get('tool_calls') or []):
            if tc.get('function_name') != 'edit_file':
                continue
            content = (results[i] if i < len(results) else {}).get('content', '')
            try:
                ok = json.loads(content).get('status') == 'ok'
            except Exception:
                ok = False
            if ok:
                edits.append(tc['arguments'])
    if not edits:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(SNAP / f'{iid}.tgz') as t:
            t.extractall(tmp, filter='data')
        diffs, applied_ok = [], True
        for a in edits:
            p = Path(tmp) / a['filepath'].removeprefix('/workspace/').lstrip('/')
            try:
                text = p.read_text(encoding='utf-8', errors='replace')
                am = str(a.get('allow_multiple', '')).lower() in ('true', '1', 'yes')
                res = apply_replacement(text, a['old_string'], a['new_string'],
                                        filepath=p.name, allow_multiple=am)
                with open(p, 'w', encoding='utf-8', newline='') as f:
                    f.write(res.new_content)
            except Exception:
                applied_ok = False
                break
            d = subprocess.run(['git', 'diff'], cwd=tmp, capture_output=True, text=True).stdout
            diffs.append(d)
    real = (run_dir / 'patches' / f'{iid}.patch')
    real = real.read_text() if real.exists() else ''
    final = diffs[-1] if diffs else ''
    touched = files_in(final)
    faithful = applied_ok and file_hunks(final, touched) == file_hunks(real, touched) \
        and files_in(real) - touched <= {f for f in files_in(real) if not f.endswith('.py') or '/' not in f}
    return {'edits': len(edits), 'faithful': faithful, 'diffs': diffs, 'real': real}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('runs', nargs='+')
    p.add_argument('--out', type=Path, default=ROOT / 'results/replay')
    p.add_argument('--grade', action='store_true')
    p.add_argument('--concurrency', type=int, default=4)
    p.add_argument('--max-per-run', type=int, default=6, help='intermediate trees kept per task run')
    args = p.parse_args()

    items = []  # (run, iid, step index, diff)
    stats = defaultdict(int)
    for run in args.runs:
        rd = ROOT / f'results/kaggle-{run}/results'
        for line in (rd / 'task_results.jsonl').read_text().splitlines():
            r = json.loads(line)
            if r['resolved']:
                continue
            stats['failed'] += 1
            rep = replay(rd, r['instance_id'])
            if rep is None:
                stats['no_edit'] += 1
                continue
            stats['faithful' if rep['faithful'] else 'unfaithful'] += 1
            seen = {rep['real'].strip()}
            cand = []
            for k, d in enumerate(rep['diffs'][:-1] if rep['faithful'] else rep['diffs']):
                if d.strip() and d.strip() not in seen:
                    seen.add(d.strip())
                    cand.append((run, r['instance_id'], k + 1, rep['edits'], rep['faithful'], d))
            if len(cand) > args.max_per_run:  # keep evenly spaced trees, always the last one
                step = len(cand) / args.max_per_run
                cand = [cand[min(len(cand) - 1, round((j + 1) * step) - 1)] for j in range(args.max_per_run)]
            items.extend(cand)
    print(dict(stats), 'intermediate trees to grade:', len(items))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'items.jsonl').write_text(''.join(json.dumps(
        {'run': a, 'iid': b, 'after_edit': c, 'edits': n, 'faithful': f, 'diff': d}) + '\n'
        for a, b, c, n, f, d in items))
    if not args.grade:
        return

    # Pack into batches with unique instance ids (the evaluator keys results by instance id).
    batches: list[dict[str, int]] = []
    for idx, it in enumerate(items):
        for b in batches:
            if it[1] not in b:
                b[it[1]] = idx
                break
        else:
            batches.append({it[1]: idx})

    import local_grader
    from adk_eval_core.tracing import SessionTrace
    from gold_check import DATA, default_wheels_dir, use_wheels_cache
    from swegemma.cli import _build_cli_model_registry
    from swegemma.config import EvalConfig
    from swegemma.evaluate import Evaluator

    class PatchEvaluator(Evaluator):
        def __init__(self, config, patches):
            super().__init__(config)
            self.patches = patches

        async def _run_agent_sandbox(self, task, snapshot_path, task_index, total_tasks, **kw):
            return self.patches.get(task.instance_id, ''), None, SessionTrace()

    wheels = default_wheels_dir()
    use_wheels_cache(wheels)
    verdicts = {}
    for bi, b in enumerate(batches):
        gd = args.out / f'graded-{bi}'
        local_grader.install(gd / 'local_grader.log')
        config = EvalConfig(
            tasks_path=DATA / 'tasks.jsonl', snapshots_dir=DATA / 'snapshots', results_dir=gd,
            submission_dir=ROOT / 'submission', models=_build_cli_model_registry(),
            image='swebench-sandbox:latest', wheels_dir=wheels, task_ids=list(b),
            concurrency=args.concurrency, display_mode='quiet')
        res = asyncio.run(PatchEvaluator(config, {iid: items[i][5] for iid, i in b.items()}).run())
        for tr in res.task_results:
            verdicts[b[tr.instance_id]] = bool(tr.resolved)
        print(f'batch {bi + 1}/{len(batches)}: {sum(verdicts.get(i, False) for i in b.values())}/{len(b)} pass', flush=True)
    with open(args.out / 'verdicts.jsonl', 'w') as f:
        for idx, it in enumerate(items):
            f.write(json.dumps({'run': it[0], 'iid': it[1], 'after_edit': it[2], 'edits': it[3],
                                'faithful': it[4], 'resolved': verdicts.get(idx)}) + '\n')
    passed = [items[i] for i, v in verdicts.items() if v]
    print('passing intermediate trees:', len(passed),
          'in', len({(a, b) for a, b, *_ in passed}), 'failed task runs')


if __name__ == '__main__':
    main()
