"""Run a submission on public tasks in a private Kaggle notebook (4x L4, the scorer's GPUs).

Fills scripts/kaggle_eval_kernel.py with the submission's files and the task list, writes
build/kaggle/<name>/ and pushes it as the private kernel <user>/pit-crew-eval-<name>.
One-time setup: upload data/wheels-local as the private dataset <user>/pit-crew-wheels-local
(see AGENTS.md).

Usage:
  .venv/bin/python scripts/kaggle_push.py --name k1 --tasks-file eval/kaggle40.txt
  kaggle kernels status <user>/pit-crew-eval-k1
  kaggle kernels output <user>/pit-crew-eval-k1 -p results/kaggle-k1
  .venv/bin/python scripts/grade_patches.py results/kaggle-k1/results
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# The getting-started notebook's image: the wheelhouse is built for its Python 3.12.
DOCKER_IMAGE = 'gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461'


def kaggle_user() -> str:
    out = subprocess.run(['kaggle', 'config', 'view'], capture_output=True, text=True, check=True).stdout
    return re.search(r'username:\s*(\S+)', out).group(1)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--name', required=True, help='kernel slug suffix and results name, e.g. k1')
    p.add_argument('--submission', type=Path, default=ROOT / 'submission')
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--tasks-file', type=Path)
    g.add_argument('--task-ids', nargs='+')
    p.add_argument('--budget-hours', type=float, default=6.0,
                   help='stop starting new tasks after this long (the session limit is 12 h)')
    p.add_argument('--dummy-lora-rank', type=int,
                   help='attach a zero LoRA of this rank to the root agent, built in the kernel '
                        '(scripts/make_dummy_lora.py), to time LoRA serving')
    p.add_argument('--dry-run', action='store_true', help='build the folder, do not push')
    args = p.parse_args()

    task_ids = args.task_ids or [l.strip() for l in args.tasks_file.read_text().splitlines() if l.strip()]
    files = {str(f.relative_to(args.submission)): f.read_text(encoding='utf-8')
             for f in sorted(args.submission.rglob('*')) if f.is_file() and f.suffix in ('.yaml', '.yml', '.md')}
    assert 'agent.yaml' in files, f'no agent.yaml in {args.submission}'
    assert not any(args.submission.rglob('*.safetensors')), 'adapters are not supported yet'
    # The root may be a SequentialAgent with no model of its own, so take it from any YAML file.
    models = {m for text in files.values() for m in re.findall(r'^model:\s*(\S+)', text, re.M)}
    assert len(models) == 1, f'expected one base model, found {models}'
    model = models.pop()
    dummy_lora = None
    if args.dummy_lora_rank:
        assert not re.search(r'^adapter:', files['agent.yaml'], re.M), 'agent.yaml already sets an adapter'
        files['agent.yaml'] = re.sub(r'^(model:.*)$', r'\1\nadapter: dummy', files['agent.yaml'], count=1, flags=re.M)
        dummy_lora = {'rank': args.dummy_lora_rank,
                      'source': (ROOT / 'scripts' / 'make_dummy_lora.py').read_text()}

    code = (ROOT / 'scripts' / 'kaggle_eval_kernel.py').read_text()
    for key, value in {'__SUBMISSION_FILES__': files, '__TASK_IDS__': task_ids,
                       '__BUDGET_HOURS__': args.budget_hours, '__RUN_NAME__': args.name,
                       '__DUMMY_LORA__': dummy_lora}.items():
        assert key in code, key
        code = code.replace(key, repr(value))

    user = kaggle_user()
    slug = f'pit-crew-eval-{args.name}'
    build = ROOT / 'build' / 'kaggle' / args.name
    build.mkdir(parents=True, exist_ok=True)
    (build / 'eval.py').write_text(code)
    (build / 'kernel-metadata.json').write_text(json.dumps({
        'id': f'{user}/{slug}',
        'title': slug,
        'code_file': 'eval.py',
        'language': 'python',
        'kernel_type': 'script',
        'is_private': True,
        'enable_gpu': True,
        'enable_tpu': False,
        'enable_internet': False,
        'dataset_sources': ['metric/gemma-4-developer-agent-wheelhouse', f'{user}/pit-crew-wheels-local'],
        'competition_sources': ['gemma-4-developer-agent'],
        'kernel_sources': [],
        'model_sources': [f'google/gemma-4/Other/{model}/2'],
        'docker_image': DOCKER_IMAGE,
        'machine_shape': 'NvidiaL4',
    }, indent=2))
    print(f'{build}: {len(task_ids)} tasks, model {model}, files {sorted(files)}')
    if not args.dry_run:
        subprocess.run(['kaggle', 'kernels', 'push', '-p', str(build)], check=True)
        print(f'status: kaggle kernels status {user}/{slug}')


if __name__ == '__main__':
    main()
