"""Push the teacher-notes kernel (e4b/scripts/kaggle_teacher_kernel.py) as a private Kaggle notebook on 4x L4.

    .venv/bin/python e4b/scripts/kaggle_teacher_push.py --name t1 --prompts e4b/data/train-src/teacher/trial.jsonl
    kaggle kernels status <user>/pit-crew-teacher-t1
    kaggle kernels output <user>/pit-crew-teacher-t1 -p e4b/results/teacher-t1

Small prompt sets are embedded (gzip+base64); for big ones upload the jsonl as a private dataset and pass
--dataset <user>/<slug> instead.
"""
import argparse, base64, gzip, json, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # repo root
E4B = ROOT / 'e4b'
sys.path.insert(0, str(ROOT / 'scripts'))
from kaggle_push import DOCKER_IMAGE, kaggle_user  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--name', required=True)
    p.add_argument('--prompts', type=Path)
    p.add_argument('--dataset', help='private dataset holding prompts.jsonl (for runs too big to embed)')
    p.add_argument('--model', default='gemma-4-31b-it-qat-w4a16-ct')
    p.add_argument('--concurrency', type=int, default=48)
    p.add_argument('--budget-hours', type=float, default=9.5,
                   help='stop sending new requests after this; keep it well under the 12 h session limit')
    p.add_argument('--skip-done', type=Path, nargs='*', default=[],
                   help='earlier teacher_out.jsonl files: their ids are left out (resume after a cut-off run)')
    p.add_argument('--max-tokens', type=int, default=4096)
    p.add_argument('--thinking-budget', type=int, default=1024)
    p.add_argument('--temperature', type=float, default=0.7)
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    assert bool(a.prompts) != bool(a.dataset), 'give --prompts or --dataset'
    assert a.budget_hours <= 10.5, 'the session stops at 12 h, and the output of a killed session can be lost'
    b64 = None
    if a.prompts:
        rows = a.prompts.read_text().splitlines()
        done = set()
        for f in a.skip_done:
            for l in f.open():
                try:
                    r = json.loads(l)
                except ValueError:
                    continue
                if r.get('finish_reason') == 'stop' and 'VERDICT' in (r.get('text') or ''):
                    done.add(r['instance_id'])     # cut-off or empty answers are asked again
        rows = [l for l in rows if l.strip() and json.loads(l)['instance_id'] not in done]
        print(f'{len(rows)} prompts ({len(done)} already done)')
        b64 = base64.b64encode(gzip.compress(('\n'.join(rows) + '\n').encode(), 9)).decode()
    elif a.skip_done:
        raise SystemExit('--skip-done works with --prompts; for a dataset, upload the remaining prompts instead')
    code = (E4B / 'scripts/kaggle_teacher_kernel.py').read_text()
    gen = {'max_tokens': a.max_tokens, 'temperature': a.temperature, 'top_p': 0.95, 'top_k': 64,
           'thinking_token_budget': a.thinking_budget}
    for k, v in {'__PROMPTS_B64__': b64, '__PROMPTS_GLOB__': '/kaggle/input/**/prompts.jsonl', '__MODEL__': a.model,
                 '__GEN__': gen, '__CONCURRENCY__': a.concurrency, '__BUDGET_HOURS__': a.budget_hours}.items():
        assert k in code, k
        code = code.replace(k, repr(v))
    user = kaggle_user()
    slug = f'pit-crew-teacher-{a.name}'
    build = E4B / 'build/kaggle-teacher' / a.name
    build.mkdir(parents=True, exist_ok=True)
    (build / 'teacher.py').write_text(code)
    (build / 'kernel-metadata.json').write_text(json.dumps({
        'id': f'{user}/{slug}', 'title': slug, 'code_file': 'teacher.py', 'language': 'python',
        'kernel_type': 'script', 'is_private': True, 'enable_gpu': True, 'enable_tpu': False,
        'enable_internet': False,
        'dataset_sources': ['metric/gemma-4-developer-agent-wheelhouse'] + ([a.dataset] if a.dataset else []),
        # Attached like the eval kernels: without it t1 got 2x T4 instead of 4x L4.
        'competition_sources': ['gemma-4-developer-agent'], 'kernel_sources': [],
        'model_sources': [f'google/gemma-4/Other/{a.model}/2'],
        'docker_image': DOCKER_IMAGE, 'machine_shape': 'NvidiaL4'}, indent=2))
    print(f'{build}: script {len(code) / 1e6:.2f} MB')
    if not a.dry_run:
        subprocess.run(['kaggle', 'kernels', 'push', '-p', str(build)], check=True)
        print(f'status: kaggle kernels status {user}/{slug}')


if __name__ == '__main__':
    main()
