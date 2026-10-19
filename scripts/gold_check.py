"""Run Phase 2 verification with each task's gold patch (no agent, no model).

Tells us which public tasks our local grader can score at all. A task that fails
with its own gold patch is a grader/environment problem, not an agent problem.

Usage:
  .venv/bin/python scripts/gold_check.py [--results-dir results/gold] [--concurrency 4] [--task-ids ...]
  .venv/bin/python scripts/gold_check.py --empty   # empty patch instead: tasks that pass for free
"""

from __future__ import annotations

import argparse
import asyncio
import tempfile
from pathlib import Path

from adk_eval_core.tracing import SessionTrace
from swegemma.cli import _build_cli_model_registry
from swegemma.config import EvalConfig
from swegemma.evaluate import Evaluator

import local_grader

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data' / 'competition'


def default_wheels_dir() -> Path:
    """data/wheels-local (built by scripts/build_test_wheels.sh) if present, else the shipped wheels."""
    local = ROOT / 'data' / 'wheels-local'
    return local if local.is_dir() else DATA / 'wheels'


def use_wheels_cache(wheels_dir: Path) -> None:
    """Give each wheels dir its own unpacked-wheels cache.

    swegemma caches the unpacked wheels in $TMPDIR/swegemma_sp_cache_v8 without keying on
    the wheels dir, so switching dirs would silently reuse the old set.
    """
    cache = Path('/tmp') / f'pit-crew-{wheels_dir.resolve().name}'
    cache.mkdir(exist_ok=True)
    tempfile.tempdir = str(cache)


class GoldEvaluator(Evaluator):
    """Evaluator whose 'agent' returns the task's gold patch (or nothing with --empty)."""

    def __init__(self, config: EvalConfig, empty: bool) -> None:
        super().__init__(config)
        self.empty = empty

    async def _run_agent_sandbox(self, task, snapshot_path, task_index, total_tasks, **kwargs):
        return ('' if self.empty else task.patch), None, SessionTrace()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--results-dir', type=Path, default=ROOT / 'results' / 'gold')
    p.add_argument('--concurrency', type=int, default=4)
    p.add_argument('--task-ids', nargs='+')
    p.add_argument('--empty', action='store_true')
    p.add_argument('--image', default='swebench-sandbox:latest')
    p.add_argument('--wheels-dir', type=Path, default=default_wheels_dir())
    p.add_argument('--stock', action='store_true', help='skip the local_grader fix-ups')
    args = p.parse_args()
    if not args.stock:
        local_grader.install(args.results_dir / 'local_grader.log')
    use_wheels_cache(args.wheels_dir)

    config = EvalConfig(
        tasks_path=DATA / 'tasks.jsonl',
        snapshots_dir=DATA / 'snapshots',
        results_dir=args.results_dir,
        submission_dir=ROOT / 'submission',
        models=_build_cli_model_registry(),
        image=args.image,
        wheels_dir=args.wheels_dir,
        task_ids=args.task_ids,
        concurrency=args.concurrency,
        display_mode='quiet',
    )
    result = asyncio.run(GoldEvaluator(config, args.empty).run())
    print(f'{result.resolved}/{result.total} resolved ({result.resolution_rate:.2%})')


if __name__ == '__main__':
    main()
