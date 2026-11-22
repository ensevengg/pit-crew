"""Build teacher prompts (e4b/train/teacher_prompt.md) from a gold patch and the edited file at base_commit.

Each hunk becomes one edit_file call: old_string = context + removed lines, new_string = context + added
lines. The code window is the region the agent would have read (up to 150 lines around the hunks).

    .venv/bin/python e4b/train/teacher_inputs.py --demo   # prints the prompt for Delgan__loguru-1306
"""
import argparse, json, re
from pathlib import Path

PROMPT = Path(__file__).with_name('teacher_prompt.md').read_text()


def hunks(patch: str):
    """Yield (filepath, start_line_in_old, old_string, new_string) per hunk."""
    path = None
    lines = patch.splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith('diff --git'):
            path = ln.split(' b/', 1)[1]
        elif ln.startswith('@@'):
            start = int(re.match(r'@@ -(\d+)', ln).group(1))
            old, new = [], []
            i += 1
            while i < len(lines) and not lines[i].startswith(('@@', 'diff --git')):
                l = lines[i]
                if l.startswith('-'):
                    old.append(l[1:])
                elif l.startswith('+'):
                    new.append(l[1:])
                elif l.startswith(' ') or l == '':
                    old.append(l[1:]); new.append(l[1:])
                i += 1
            # trim shared leading/trailing context down to 1 line each, so old_string stays small but unique-ish
            while len(old) > 1 and len(new) > 1 and old[0] == new[0] and old[1] == new[1]:
                old.pop(0); new.pop(0); start += 1
            while len(old) > 1 and len(new) > 1 and old[-1] == new[-1] and old[-2] == new[-2]:
                old.pop(); new.pop()
            yield path, start, '\n'.join(old), '\n'.join(new)
            continue
        i += 1


def window(src: str, first: int, last: int, cap: int = 150):
    """Lines around [first, last] (1-based), at most `cap`, starting at the enclosing def/class if it fits."""
    lines = src.splitlines()
    start = first
    while start > 1 and not re.match(r'(def |class |async def )', lines[start - 1].lstrip()) and first - start < 60:
        start -= 1
    start = max(1, start - 2)
    end = min(len(lines), max(last + 20, start + 60), start + cap - 1)
    return start, end, '\n'.join(lines[start - 1:end])


def build(issue: str, patch: str, src: str):
    hs = list(hunks(patch))
    path = hs[0][0]
    first = hs[0][1]
    last = hs[-1][1] + hs[-1][2].count('\n')
    start, end, code = window(src, first, last)
    edits = '\n\n'.join(
        f'{k + 1}. edit_file({path})\nold_string:\n```python\n{o}\n```\nnew_string:\n```python\n{n}\n```'
        for k, (_, _, o, n) in enumerate(hs))
    return PROMPT.format(issue=issue.strip(), filepath=path, start=start, end=end, code=code, edits=edits), hs


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--demo', action='store_true')
    a = ap.parse_args()
    import pandas as pd
    df = pd.read_parquet('e4b/data/train-src/rebench/filtered.parquet').set_index('instance_id')
    r = df.loc['Delgan__loguru-1306']
    p, hs = build(r.problem_statement, r.patch, Path('e4b/data/train-src/files/loguru_colorama.py').read_text())
    for h in hs:
        assert Path('e4b/data/train-src/files/loguru_colorama.py').read_text().count(h[2]) == 1, 'old_string not unique'
    print(p)
