"""Grade another run's patches (e.g. a Kaggle notebook run) in our Docker sandbox.

The Kaggle notebook's subprocess sandbox lacks test dependencies, so its `resolved` is not
trusted. This replays each task's patch through local Phase 2 verification (local_grader
fix-ups, data/wheels-local), then rewrites <run>/task_results.jsonl with the local verdicts so
scripts/summarize.py works on the run. The original is kept as task_results.kaggle.jsonl.

Usage: .venv/bin/python scripts/grade_patches.py results/kaggle-k1/results [--concurrency 4]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
from pathlib import Path

from adk_eval_core.tracing import SessionTrace
from swegemma.cli import _build_cli_model_registry
from swegemma.config import EvalConfig
from swegemma.evaluate import Evaluator

import local_grader
from gold_check import DATA, ROOT, default_wheels_dir, use_wheels_cache


class PatchEvaluator(Evaluator):
    """Evaluator whose 'agent' returns the patch the other run produced."""

    def __init__(self, config: EvalConfig, patches: dict[str, str]) -> None:
        super().__init__(config)
        self.patches = patches

    async def _run_agent_sandbox(self, task, snapshot_path, task_index, total_tasks, **kwargs):
        return self.patches.get(task.instance_id, ''), None, SessionTrace()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('run', type=Path, help='dir with task_results.jsonl and patches/')
    p.add_argument('--concurrency', type=int, default=4)
    p.add_argument('--image', default='swebench-sandbox:latest')
    p.add_argument('--wheels-dir', type=Path, default=default_wheels_dir())
    args = p.parse_args()

    original = args.run / 'task_results.kaggle.jsonl'
    if not original.exists():
        shutil.copyfile(args.run / 'task_results.jsonl', original)
    rows = [json.loads(l) for l in original.read_text().splitlines() if l.strip()]
    patches = {r['instance_id']: (args.run / 'patches' / f'{r["instance_id"]}.patch').read_text()
               for r in rows if (args.run / 'patches' / f'{r["instance_id"]}.patch').exists()}

    graded_dir = args.run / 'graded'
    shutil.rmtree(graded_dir, ignore_errors=True)
    local_grader.install(graded_dir / 'local_grader.log')
    use_wheels_cache(args.wheels_dir)
    config = EvalConfig(
        tasks_path=DATA / 'tasks.jsonl',
        snapshots_dir=DATA / 'snapshots',
        results_dir=graded_dir,
        submission_dir=ROOT / 'submission',
        models=_build_cli_model_registry(),
        image=args.image,
        wheels_dir=args.wheels_dir,
        task_ids=[r['instance_id'] for r in rows],
        concurrency=args.concurrency,
        display_mode='quiet',
    )
    result = asyncio.run(PatchEvaluator(config, patches).run())
    verdict = {r.instance_id: r.resolved for r in result.task_results}
    with open(args.run / 'task_results.jsonl', 'w') as f:
        for r in rows:
            f.write(json.dumps({**r, 'resolved': verdict.get(r['instance_id'], False),
                                'kaggle_resolved': r['resolved']}) + '\n')
    print(f'{result.resolved}/{len(rows)} resolved locally '
          f'({sum(r["resolved"] for r in rows)} on Kaggle\'s sandbox)')


if __name__ == '__main__':
    main()
