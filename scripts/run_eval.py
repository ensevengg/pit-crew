"""Local scoreboard: run our submission on public tasks, the way the scorer does.

Mirrors the getting-started notebook's EvalConfig (eval_config.yaml budgets, context
cache, history compaction, graph/embedding dirs), but uses the Docker sandbox, the
local_grader fix-ups and data/wheels-local so that 104 public tasks are gradeable.

Needs the model server running (./scripts/serve_local.sh) and Docker access.

Usage:
  .venv/bin/python scripts/run_eval.py --tasks-file eval/dev.txt --name baseline
  .venv/bin/python scripts/run_eval.py --task-ids fastapi_12942 --name smoke
  .venv/bin/python scripts/run_eval.py --tasks-file eval/dev.txt --name e4b-try --model gemma-4-e4b-it-qat-w4a16-ct
Then: .venv/bin/python scripts/summarize.py results/<name>
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import shutil
import time
from pathlib import Path

import litellm
import yaml
from adk_submission import VllmConfig, VllmServer, discover_adapters
from adk_submission.discovery import discover_declared_models
from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps._configs import EventsCompactionConfig
from swegemma.config import ALLOWED_ADAPTER_EXTENSIONS, EvalConfig, build_submission_limits
from swegemma.evaluate import Evaluator

import local_grader
from gold_check import DATA, ROOT, default_wheels_dir, use_wheels_cache


def read_eval_config(submission: Path) -> dict:
    """Same defaults as the notebook / scorer when a key is missing."""
    path = next((p for n in ('eval_config.yaml', 'eval_config.yml') if (p := submission / n).is_file()), None)
    raw = (yaml.safe_load(path.read_text()) or {}) if path else {}
    sec = raw.get('evaluation', raw)
    turns = sec.get('max_turns', sec.get('max_llm_calls'))
    return {
        'timeout_seconds': int(sec.get('timeout_seconds', 300)),
        'verification_timeout_seconds': int(sec.get('verification_timeout_seconds', 300)),
        'max_tool_calls': int(sec.get('max_tool_calls', 100)),
        'max_time_minutes': float(sec.get('max_time_minutes', 60.0)),
        'max_turns': int(turns) if turns is not None else None,
    }


def with_model(submission: Path, model: str, dest: Path) -> Path:
    """Copy the submission to dest with every agent's model swapped (the notebook's regex),
    so a 12B submission can run on the model served locally."""
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(submission, dest)
    for path in [dest / 'agent.yaml', *sorted((dest / 'sub_agents').glob('*.yaml'))]:
        if path.is_file():
            path.write_text(re.sub(r'^(\s*model:\s*).*$', rf'\g<1>{model}', path.read_text(), flags=re.M))
    return dest


def model_registry(submission: Path, adapters):
    """The registry the scorer builds (VllmServer.create_model_registry, which also installs
    adk_submission's litellm reasoning patch), pointed at our already-running local server."""
    declared = discover_declared_models(submission)
    assert len(declared) == 1, f'expected exactly 1 declared model, got {sorted(declared)}'
    model = next(iter(declared))
    server = VllmServer(
        VllmConfig(model=model, host='127.0.0.1', port=8000, reasoning_parser='gemma4',
                   enable_lora=bool(getattr(adapters, 'adapters', None))),
        adapter_manifest=adapters,
    )
    return server.create_model_registry(aliases=[model], model_prefix='openai/', api_key='EMPTY')


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--name', required=True, help='results go to results/<name>')
    p.add_argument('--submission', type=Path, default=ROOT / 'submission')
    p.add_argument('--model', help='run on this model instead of the declared one, '
                                   'e.g. gemma-4-e4b-it-qat-w4a16-ct (copied to results/<name>/submission)')
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--tasks-file', type=Path, help='file with one instance_id per line')
    g.add_argument('--task-ids', nargs='+')
    p.add_argument('--max-time-minutes', type=float, help='override eval_config.yaml')
    p.add_argument('--max-tool-calls', type=int, help='override eval_config.yaml')
    p.add_argument('--max-turns', type=int, help='override eval_config.yaml')
    p.add_argument('--time-scale', type=float, default=1.0,
                   help='multiply max_time_minutes (our GPU is slower than the scorer)')
    p.add_argument('--concurrency', type=int, default=1)
    p.add_argument('--wheels-dir', type=Path, default=default_wheels_dir())
    args = p.parse_args()

    results_dir = ROOT / 'results' / args.name
    if args.model:
        args.submission = with_model(args.submission, args.model, results_dir / 'submission')
    task_ids = args.task_ids or [
        l.strip() for l in args.tasks_file.read_text().splitlines() if l.strip()
    ]
    budgets = read_eval_config(args.submission)
    for key in ('max_time_minutes', 'max_tool_calls', 'max_turns'):
        if getattr(args, key) is not None:
            budgets[key] = getattr(args, key)
    budgets['max_time_minutes'] *= args.time_scale

    litellm.drop_params = True
    use_wheels_cache(args.wheels_dir)
    local_grader.install(results_dir / 'local_grader.log')
    limits, gen_constraints = build_submission_limits()
    adapters = discover_adapters(str(args.submission), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS)

    config = EvalConfig(
        tasks_path=DATA / 'tasks.jsonl',
        snapshots_dir=DATA / 'snapshots',
        results_dir=results_dir,
        submission_dir=args.submission,
        models=model_registry(args.submission, adapters),
        sandbox='docker',
        **budgets,
        limits=limits,
        generation_constraints=gen_constraints,
        adapter_manifest=adapters,
        context_cache_config=ContextCacheConfig(min_tokens=2048, ttl_seconds=1800, cache_intervals=10),
        events_compaction_config=EventsCompactionConfig(
            compaction_interval=15,
            overlap_size=2,
            token_threshold=14336,
            event_retention_size=5,
        ),
        graph_dir=str(DATA / 'graphs'),
        embeddings_dir=str(DATA / 'embeddings'),
        wheels_dir=args.wheels_dir,
        task_ids=task_ids,
        concurrency=args.concurrency,
        display_mode='quiet',
    )

    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / 'run.json').write_text(json.dumps({
        'started': time.strftime('%Y-%m-%d %H:%M:%S'),
        'submission': str(args.submission),
        'time_scale': args.time_scale,
        'budgets': budgets,
        'task_ids': task_ids,
    }, indent=2))
    result = asyncio.run(Evaluator(config).run())
    print(f'{result.resolved}/{result.total} resolved ({result.resolution_rate:.2%})')


if __name__ == '__main__':
    main()
