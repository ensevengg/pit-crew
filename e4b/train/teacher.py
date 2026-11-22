"""Teacher prompts for episodes (e4b/train/build_edits.py), parsing of the teacher's notes, and the leak check.

    .venv/bin/python e4b/train/teacher.py prompts --n 20 --out e4b/data/train-src/teacher/trial20.jsonl
    .venv/bin/python e4b/train/teacher.py check e4b/data/train-src/teacher/trial20.out.jsonl   # parse + leak report
"""
import argparse, json, random, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # repo root
E4B = ROOT / 'e4b'
PROMPT = Path(__file__).with_name('teacher_prompt.md').read_text()
EPISODES = E4B / 'data/train-src/episodes.jsonl'
BANNED = re.compile(r'\b(correct fix|the fix is to|as expected|the solution|gold|ground truth|the test(s)? (expect|want|check)'
                    r'|step \d|this prompt|the steps)\b', re.I)
WORD_LIMITS = {'search': (4, 50), 'read': (4, 60), 'edit1': (25, 190), 'edit1_small': (15, 120), 'edit': (8, 90)}
FENCE = re.compile(r'```.*?(```|$)', re.S)


def clean_note(note):
    """Drop fenced code (the edit call carries the code); a colon left dangling before it becomes a full stop."""
    if '```' not in note:
        return note.strip()
    out = FENCE.sub('\n', note)
    out = re.sub(r':\s*$', '.', out.strip())
    return re.sub(r'\n{3,}', '\n\n', out).strip()


def small_edit(step):
    """At most two changed lines on either side (context lines don't count)."""
    import difflib
    a, b = step['args']['old_string'].splitlines(), step['args']['new_string'].splitlines()
    ops = difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
    return max(sum(i2 - i1 for t, i1, i2, _, _ in ops if t != 'equal'),
               sum(j2 - j1 for t, _, _, j1, j2 in ops if t != 'equal')) <= 2


def render(ep):
    parts = []
    for k, s in enumerate(ep['steps'], 1):
        a = s['args']
        if s['kind'] == 'search':
            parts.append(f"[{k}] run_command: {a['command']}\noutput:\n```\n{s['output'] or '(no output)'}\n```")
        elif s['kind'] == 'read':
            parts.append(f"[{k}] read_file {a['filepath']} lines {a['start_line']}-{a['end_line']}\n"
                         f"```python\n{s['code']}\n```")
        else:
            parts.append(f"[{k}] edit_file {a['filepath']}\nold_string:\n```python\n{a['old_string']}\n```\n"
                         f"new_string:\n```python\n{s['teacher_new']}\n```")
    return PROMPT.format(repo=ep['repo'], issue=ep['problem_statement'].strip(), tree=ep['tree'],
                         steps='\n\n'.join(parts))


def parse(text, n_steps):
    """-> (verdict, reason, [note per step]) or raises ValueError."""
    text = re.sub(r'(?s)^.*?(?=VERDICT:)', '', text.strip())
    m = re.match(r'VERDICT:\s*\**\s*(SUPPORTED|PARTIAL|UNSUPPORTED)\**\s*[-:–—]?\s*(.*)', text)
    if not m:
        raise ValueError('no verdict')
    notes = re.split(r'(?m)^\s*\[(\d+)\]\s*', text)
    got = {int(notes[i]): notes[i + 1].strip() for i in range(1, len(notes) - 1, 2)}
    if sorted(got) != list(range(1, n_steps + 1)):
        raise ValueError(f'notes {sorted(got)} for {n_steps} steps')
    return m.group(1), m.group(2).split('\n')[0].strip(), [clean_note(got[i]) for i in range(1, n_steps + 1)]


IDENT = re.compile(r'`([^`\n]{2,80})`|\b([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+|[A-Za-z]+_[A-Za-z0-9_]+'
                   r'|[a-z]+[A-Z][A-Za-z0-9]*|[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*)\b')


import builtins, keyword, sys, typing
sys.path.insert(0, str(Path(__file__).parent))
from build_edits import defined_in  # noqa: E402
COMMON = set(keyword.kwlist) | set(dir(builtins)) | set(dir(typing)) | {'NaN', 'nan', 'inf', 'self', 'cls', 'args', 'kwargs', 'utf-8'}


def leaks(ep, notes):
    """Per note: code-like names it uses that the agent couldn't have seen by that step."""
    seen = ep['problem_statement'] + '\n' + ep['tree']
    out = []
    for s, note in zip(ep['steps'], notes):
        if s['kind'] == 'edit':      # a note may describe its own call, but not helpers only the gold code uses
            own = s['args']['old_string'] + '\n' + ' '.join(defined_in(s['args']['new_string']))
            own += '\n' + ' '.join(re.findall(r'''['"]([^'"\n]*)['"]''', s['args']['new_string']))
        else:
            own = json.dumps(s['args'])
        visible = seen + '\n' + own
        visible_lower = visible.lower()
        bad = []
        for m in IDENT.finditer(note):
            tok = (m.group(1) or m.group(2)).strip()
            if m.group(1):   # backticked: check the code-like names inside it, not prose words
                pieces = [w for w in re.findall(r'[A-Za-z_][A-Za-z0-9_.]*[A-Za-z0-9_]', tok)
                          if ' ' not in tok or re.search(r'[_.]|[a-z][A-Z]|^[A-Z]{2,}$', w)]
            else:
                pieces = [tok]
            for piece in pieces:
                if piece in COMMON or piece.split('.')[0] in sys.stdlib_module_names or re.fullmatch(r'__\w+__', piece):   # builtins, typing, dunder protocols
                    continue
                if (not m.group(1) and re.fullmatch(r'[A-Za-z][a-z0-9]*(?:[A-Z][a-z0-9]*)+', piece)
                        and piece.lower() in visible_lower):            # prose names like NumPy, LangChain
                    continue
                if piece not in visible and piece.split('.')[-1] not in visible:
                    bad.append(piece)
        out.append(sorted(set(bad)))
        seen += '\n' + (s.get('code') or s.get('output') or '') + '\n' + json.dumps(s['args'])
    return out


def check_note(ep, verdict, notes, allow_partial=False):
    """List of problems; empty means usable. PARTIAL is rejected by default: in the t3 hand grade about half
    the PARTIAL notes didn't match their edit or invented a reason."""
    probs = []
    if verdict == 'UNSUPPORTED' or (verdict == 'PARTIAL' and not allow_partial):
        probs.append(verdict.lower())
    first_edit = next(i for i, s in enumerate(ep['steps']) if s['kind'] == 'edit')
    for i, (s, note) in enumerate(zip(ep['steps'], notes)):
        kind = s['kind'] if s['kind'] in ('read', 'search') else (('edit1_small' if small_edit(s) else 'edit1')
                                                   if i == first_edit else 'edit')
        lo, hi = WORD_LIMITS[kind]
        w = len(note.split())
        if not lo <= w <= hi:
            probs.append(f'[{i + 1}] {w} words')
        if BANNED.search(note):
            probs.append(f'[{i + 1}] banned: {BANNED.search(note).group(0)}')
    for i, bad in enumerate(leaks(ep, notes)):
        if bad:
            probs.append(f'[{i + 1}] leak: {", ".join(bad[:5])}')
    return probs


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('prompts')
    p.add_argument('--n', type=int)
    p.add_argument('--split', default='train')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', type=Path, required=True)
    c = sub.add_parser('check')
    c.add_argument('outputs', type=Path)
    c.add_argument('--allow-partial', action='store_true')
    c.add_argument('--prompts', type=Path, nargs='*', help="the prompt files the outputs came from (for each row's hash)")
    c.add_argument('--out', type=Path, help='write usable {instance_id, verdict, notes} here (render.py --notes)')
    a = ap.parse_args()
    eps = [json.loads(l) for l in EPISODES.open()]
    if a.cmd == 'prompts':
        eps = [e for e in eps if e['split'] == a.split]
        random.Random(a.seed).shuffle(eps)
        eps = eps[:a.n]
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with a.out.open('w') as fh:
            for e in eps:
                fh.write(json.dumps({'instance_id': e['instance_id'], 'hash': e['hash'], 'prompt': render(e)}) + '\n')
        print(f'{len(eps)} prompts -> {a.out}')
    else:
        by_id = {e['instance_id']: e for e in eps}
        prompt_hash = {}
        for pf in a.prompts or []:
            prompt_hash.update({json.loads(l)['instance_id']: json.loads(l).get('hash') for l in pf.open()})
        import collections
        tally = collections.Counter()
        keep = []
        for l in a.outputs.open():
            r = json.loads(l)
            ep = by_id.get(r['instance_id'])
            want = r.get('hash') or prompt_hash.get(r['instance_id'])
            if ep is None or want != ep['hash']:
                tally['stale'] += 1
                print(r['instance_id'], 'STALE: episode changed since the prompt was made')
                continue
            try:
                verdict, reason, notes = parse(r['text'], len(ep['steps']))
            except ValueError as e:
                tally['unparsed'] += 1
                print(r['instance_id'], 'UNPARSED', e)
                continue
            probs = check_note(ep, verdict, notes, a.allow_partial)
            tally[verdict] += 1
            tally['usable' if not probs else 'rejected'] += 1
            tally['code_stripped'] += '```' in r['text']
            if not probs:
                keep.append({'instance_id': r['instance_id'], 'hash': ep['hash'], 'verdict': verdict, 'notes': notes})
            print(r['instance_id'], verdict, '|', reason[:80], '|', '; '.join(probs) or 'ok')
        print(dict(tally))
        if a.out:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(''.join(json.dumps(k) + '\n' for k in keep))
            print(f'{len(keep)} usable -> {a.out}')


if __name__ == '__main__':
    main()
