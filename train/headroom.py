"""Headroom test: how often is the model's first edit right, given the gold path up to it?

For each holdout episode, the conversation is cut just before its first edit turn (the searches and reads
before it, with the teacher's notes as earlier thoughts), and the served model writes the next turn with the
harness's sampling (temperature 0.2, thinking budget 4096). Each sample is graded:
  edit_ok     edit_file on a gold file whose result has the same AST as one gold edit applied alone to base
  edit_other  edit_file that applies but matches no gold edit
  edit_fail   edit_file that doesn't apply (no match, several matches, missing argument, unknown file)
  wrong_file  edit_file on a file the gold patch doesn't touch
  not_edit    another tool (read, search) or no tool call

    # vLLM serving the QAT model (with --enable-lora --lora-modules name=path for an adapter) on :8000
    .venv/bin/python train/headroom.py --model gemma-4-e4b-it-qat-w4a16-ct --out results/headroom/base.jsonl
"""
import argparse, ast, collections, json, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import harness_format as hf  # noqa: E402
from render import messages_for  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def norm_path(p):
    p = p.strip().strip('`')
    for pre in ('/workspace/', './'):
        if p.startswith(pre):
            p = p[len(pre):]
    return p


def same_code(a, b):
    try:
        return ast.dump(ast.parse(a)) == ast.dump(ast.parse(b))
    except SyntaxError:
        return a == b


def grade(ep, resp):
    calls = resp.get('tool_calls') or []
    if not calls or calls[0]['function']['name'] != 'edit_file':
        return 'not_edit', None
    try:
        args = json.loads(calls[0]['function']['arguments'])
        fp = norm_path(args['filepath'])
        old, new = args['old_string'], args['new_string']
    except Exception:
        return 'edit_fail', 'bad arguments'
    gold = [s['args'] for s in ep['steps'] if s['kind'] == 'edit']
    if fp not in {g['filepath'] for g in gold}:
        return 'wrong_file', fp
    base = (ROOT / 'data/train-src/snap' / ep['instance_id'] / 'base' / fp).read_text()
    try:
        out = hf.apply_replacement(base, old, new, fp).new_content
    except ValueError as e:
        return 'edit_fail', str(e)[:80]
    for g in gold:
        if g['filepath'] != fp:
            continue
        try:
            if same_code(out, hf.apply_replacement(base, g['old_string'], g['new_string'], fp).new_content):
                return 'edit_ok', None
        except ValueError:
            pass
    return 'edit_other', None


def ask(url, model, msgs, seed):
    body = {'model': model, 'messages': msgs, 'tools': hf.TOOLS, 'max_completion_tokens': 8192,
            'temperature': 0.2, 'top_p': 0.95, 'top_k': 64, 'thinking_token_budget': 4096, 'seed': seed,
            **hf.REQUEST_KW}
    req = urllib.request.Request(url, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    r = json.load(urllib.request.urlopen(req, timeout=900))
    return r['choices'][0]['message'], r['usage']['completion_tokens']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--notes', type=Path, default=ROOT / 'data/train-src/teacher/t6.holdout.notes.jsonl')
    ap.add_argument('--samples', type=int, default=4)
    ap.add_argument('--concurrency', type=int, default=8)
    ap.add_argument('--url', default='http://127.0.0.1:8000/v1/chat/completions')
    a = ap.parse_args()
    eps = {}
    for l in (ROOT / 'data/train-src/episodes.jsonl').open():
        e = json.loads(l)
        if e['split'] == 'holdout':
            eps[e['instance_id']] = e
    jobs = []
    for l in a.notes.open():
        r = json.loads(l)
        ep = eps[r['instance_id']]
        assert r['hash'] == ep['hash']
        fe = [s['kind'] for s in ep['steps']].index('edit')
        msgs = messages_for(ep, r['notes'])[:2 + 2 * fe]
        jobs += [(ep, msgs, s) for s in range(a.samples)]

    def run(job):
        ep, msgs, s = job
        try:
            msg, ntok = ask(a.url, a.model, msgs, s)
            g, why = grade(ep, msg)
        except Exception as e:  # noqa: BLE001
            msg, ntok, g, why = {}, 0, 'error', str(e)[:120]
        return {'instance_id': ep['instance_id'], 'sample': s, 'grade': g, 'why': why, 'tokens': ntok,
                'tool_calls': msg.get('tool_calls'), 'reasoning': msg.get('reasoning_content') or msg.get('reasoning')}

    a.out.parent.mkdir(parents=True, exist_ok=True)
    counts = collections.Counter()
    per_task = collections.defaultdict(list)
    with a.out.open('w') as fh, ThreadPoolExecutor(a.concurrency) as pool:
        for i, res in enumerate(pool.map(run, jobs), 1):
            fh.write(json.dumps(res) + '\n'); fh.flush()
            counts[res['grade']] += 1
            per_task[res['instance_id']].append(res['grade'] == 'edit_ok')
            if i % 20 == 0:
                print(i, '/', len(jobs), dict(counts), flush=True)
    n = sum(counts.values())
    print('samples', n, {k: f'{v} ({v / n:.0%})' for k, v in counts.most_common()})
    print('tasks with >=1 edit_ok', sum(any(v) for v in per_task.values()), 'of', len(per_task))


if __name__ == '__main__':
    main()
