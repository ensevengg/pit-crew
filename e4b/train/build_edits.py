"""Turn fetched SWE-rebench tasks (e4b/train/fetch_src.py, e4b/train/fetch_repo.py) into harness-format episodes.

Per task: the gold change is split into edit_file calls (difflib on base vs gold, nearby changes merged,
context added until old_string is unique), checked by applying them with swegemma's own matcher (must be
an exact match and reproduce the gold file). Every read is found the way the agent finds code: a search for
a name it has already seen (from the issue, or from code it read), run on the real checkout, then a
read_file starting near a hit. So every line number in a call comes from an earlier tool result.

- The first file is the one a name from the issue leads to: `git grep -n "name" -- '*.py' | head -20`
  (the system prompt's example). Later reads of a known file search inside it with `grep -n`.
- Within a file, import-only edits come after the fix (they follow from it, they don't lead to it).
- Tasks whose fix edits setup.py or a version string, or whose edits use a name defined nowhere the agent
  has looked, are dropped; so are duplicate issues and duplicate edit sets.

Thoughts are left empty for the teacher (e4b/train/teacher_prompt.md). Writes e4b/data/train-src/episodes.jsonl
(one episode per task, each with a `hash` of what the teacher sees) and prints filter counts.

    .venv/bin/python e4b/train/build_edits.py [--limit N]
"""
import warnings
warnings.filterwarnings('ignore', category=SyntaxWarning)
import argparse, ast, builtins, collections, difflib, hashlib, json, keyword, re, subprocess, sys
from pathlib import Path

import harness_format as hf

ROOT = Path(__file__).resolve().parents[2]  # repo root
E4B = ROOT / 'e4b'
SNAP = E4B / 'data/train-src/snap'
REPOS = E4B / 'data/train-src/repos'
OUT = E4B / 'data/train-src/episodes.jsonl'
MAX_EDITS, MAX_NEW_LINES, MAX_CONTEXT, MERGE_GAP = 6, 60, 6, 3
HEAD = 20                      # `| head -20`
DEF = re.compile(r'\s*(async\s+def|def|class)\s')
IMPORT_LINE = re.compile(r'\s*(from\s+[\w.]+\s+import\b|import\s+[\w.]+)')
NAME = re.compile(r'[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*')
COMMON = (set(keyword.kwlist) | set(dir(builtins)) | set(sys.stdlib_module_names)
          | {'self', 'cls', 'args', 'kwargs', 'None', 'True', 'False'})
METHODS = set().union(*(dir(t) for t in (str, bytes, list, dict, set, tuple, int, float)))
FILE_EXT = {'py', 'pyi', 'txt', 'md', 'json', 'yaml', 'yml', 'toml', 'cfg', 'ini', 'rst', 'html', 'csv', 'sql', 'log',
            'js', 'sh', 'xml', 'png', 'jpg', 'pdf', 'egg', 'whl', 'zip', 'gz', 'com', 'org', 'io', 'net'}
VERSION = re.compile(r'''(__version__|\bversion)\s*=\s*['"]''')


def split_of(repo):
    """Repo-disjoint held-out split: about 4% of repos."""
    return 'holdout' if int(hashlib.md5(repo.encode()).hexdigest(), 16) % 25 == 0 else 'train'


# --- edits -------------------------------------------------------------------------------------

def edits_for(base, gold):
    """List of (old_string, new_string) turning base into gold, applied top to bottom."""
    a, b = base.splitlines(keepends=True), gold.splitlines(keepends=True)
    ops = [o for o in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if o[0] != 'equal']
    groups = []
    for o in ops:
        if groups and o[1] - groups[-1][2] <= MERGE_GAP:
            g = groups[-1]
            groups[-1] = (g[0], g[1], o[2], g[3], o[4])
        else:
            groups.append(o)
    edits, cur = [], base
    for _, i1, i2, j1, j2 in groups:
        for ctx in range(MAX_CONTEXT + 1):
            lo, hi = max(0, i1 - ctx), min(len(a), i2 + ctx)
            pre, post = a[lo:i1], a[i2:hi]
            old = ''.join(pre + a[i1:i2] + post)
            new = ''.join(pre + b[j1:j2] + post)
            if old.endswith('\n') and new.endswith('\n'):
                old, new = old[:-1], new[:-1]
            if old.strip() and cur.count(old) == 1:
                break
        else:
            return None, 'old_string not unique'
        if new.count('\n') + 1 > MAX_NEW_LINES:
            return None, 'edit too long'
        cur, _, strategy = hf.edit_result(cur, 'x.py', old, new)
        if strategy != 'exact':
            return None, f'strategy {strategy}'
        edits.append((old, new))
    if cur != gold:
        return None, 'replay differs from gold'
    return edits, None


def _code_ast(src):
    """AST dump without docstrings (comments are already gone), or None if it doesn't parse."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None
    for n in ast.walk(tree):
        body = getattr(n, 'body', None)
        if (isinstance(body, list) and body and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str)):
            n.body = body[1:] or [ast.Pass()]
    return ast.dump(tree)


def drop_cosmetic(base, gold, edits):
    """Remove edits that change only comments, docstrings or formatting (same AST without docstrings).

    Returns the kept edits, or None if the remaining ones don't stay unique or don't give gold's code."""
    keep, cur = [], base
    for old, new in edits:
        if cur.count(old) != 1:
            return None
        nxt = cur.replace(old, new, 1)
        a, b = _code_ast(cur), _code_ast(nxt)
        if a is None or b is None or a != b:
            keep.append((old, new))
            cur = nxt
    if _code_ast(cur) != _code_ast(gold):
        return None
    return keep


def changed_lines(old, new):
    a, b = old.splitlines(), new.splitlines()
    out = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag != 'equal':
            out += a[i1:i2] + b[j1:j2]
    return [l for l in out if l.strip()]


def import_only(old, new):
    lines = changed_lines(old, new)
    in_paren = 'import (' in old or 'import (' in new
    return bool(lines) and all(IMPORT_LINE.match(l) or (in_paren and re.fullmatch(r'[\w\s,]*\)?\s*', l))
                               for l in lines)


def reorder(base, edits):
    """Fix first, import-only edits last. Falls back to file order if the new order doesn't replay."""
    order = [e for e in edits if not import_only(*e)] + [e for e in edits if import_only(*e)]
    if order == edits:
        return edits
    cur = base
    for old, new in order:
        if cur.count(old) != 1:
            return edits
        cur = cur.replace(old, new, 1)
    ref = base
    for old, new in edits:
        ref = ref.replace(old, new, 1)
    return order if cur == ref else edits


def strip_comments(new, old):
    """For the teacher only: drop added comment lines, so gold comments can't leak into thoughts."""
    olds = set(old.splitlines())
    return '\n'.join(l for l in new.splitlines() if l in olds or not l.strip().startswith('#'))


def defined_in(code):
    """Names an edit introduces itself: defs, classes, parameter names, assignment targets, keyword
    arguments. Annotations and default values are uses, not definitions."""
    out = set(re.findall(r'(?:def|class)\s+(\w+)', code))
    for params in re.findall(r'def\s+\w+\s*\(([^)]*)', code):
        for prm in params.split(','):
            m = re.match(r'\s*\**(\w+)', prm)
            if m:
                out.add(m.group(1))
    out |= set(re.findall(r'(?m)^\s*(?:self\.)?(\w+)\s*(?::[^=\n]+)?=(?!=)', code))
    out |= set(re.findall(r'self\.(\w+)\s*=(?!=)', code))
    out |= set(re.findall(r'[(,]\s*(\w+)\s*=(?!=)', code))
    out |= set(re.findall(r'\bas\s+(\w+)', code))
    out |= set(re.findall(r'for\s+(\w+)', code))
    return out


def unseen_names(old, new, seen, repo):
    """Names the edit adds that the repo defines in one or two places (def, class, module-level
    assignment) but the agent has never seen, and that the edit doesn't define itself: helpers it couldn't
    know exist. Library APIs and names many files define (`logger`, `value`) are left alone."""
    new_code = strip_comments(new, old)
    added = set()
    for l in changed_lines(old, new_code):
        if l.lstrip().startswith('#'):
            continue
        l = re.sub(r"""(['"]).*?\1""", '', l)            # string contents are free text
        for m in NAME.finditer(l):
            for part in m.group(0).split('.'):
                added.add(part)
    allowed = defined_in(new_code) | COMMON | METHODS
    return sorted(n for n in added if n not in allowed and len(n) > 1
                  and not re.search(rf'\b{re.escape(n)}\b', seen) and 1 <= repo.defines(n) <= 2)


# --- search -------------------------------------------------------------------------------------

class Repo:
    """The task's checkout, with the agent's edits so far applied, for `git grep` / `grep` emulation."""

    def __init__(self, d: Path):
        files = subprocess.run(['git', 'ls-files', '-z', '--', '*.py'], cwd=d, capture_output=True,
                               check=True).stdout.decode('utf-8', 'surrogateescape').split('\0')
        self.paths = sorted((p for p in files if p and (d / p).is_file() and not (d / p).is_symlink()),
                            key=lambda p: p.encode('utf-8', 'surrogateescape'))
        self.d, self.cache, self.live = d, {}, {}

    def text(self, p):
        if p in self.live:
            return self.live[p]
        if p not in self.cache:
            raw = (self.d / p).read_bytes()
            self.cache[p] = None if b'\0' in raw else raw.decode('utf-8', 'replace')
        return self.cache[p]

    @staticmethod
    def pattern(name):   # basic regex: only '.' is special in a dotted name
        return re.compile(re.escape(name).replace(r'\.', '.'))

    def git_grep(self, name, limit=None):
        """[(path, line_no, line)] in git grep's order."""
        rx, out = self.pattern(name), []
        for p in self.paths:
            t = self.text(p)
            if t is None or name.split('.')[-1] not in t:
                continue
            for i, line in enumerate(t.split('\n'), 1):
                if rx.search(line):
                    out.append((p, i, line))
                    if limit and len(out) >= limit:
                        return out
        return out

    def defines(self, name):
        """How many files define `name` (def, class, or a module-level assignment)."""
        rx = re.compile(rf'(?m)^\s*(?:async\s+def|def|class)\s+{re.escape(name)}\b|^{re.escape(name)}\s*[:=]')
        return sum(1 for t in map(self.text, self.paths) if t and name in t and rx.search(t))

    def grep_file(self, name, p):
        rx = self.pattern(name)
        return [(p, i, l) for i, l in enumerate(self.text(p).split('\n'), 1) if rx.search(l)]


def git_grep_cmd(name):
    return f'git grep -n "{name}" -- \'*.py\' | head -{HEAD}'


# --- names the agent can search for -------------------------------------------------------------

URL = re.compile(r'https?://\S+|www\.\S+|\S+@\S+\.\w+')
FENCED = re.compile(r'```[^\n]*\n(.*?)(?:```|$)', re.S)
SPAN = re.compile(r'`([^`\n]+)`')
TRACE = re.compile(r'File "[^"]+", line \d+, in (\w+)')


def _code_names(text):
    """Identifiers in code: every name of 4+ characters, dotted names also split into their parts."""
    out = set()
    for m in NAME.finditer(text):
        full = m.group(0)
        parts = full.split('.')
        if parts[-1] in FILE_EXT:
            continue
        for n in ([full] if len(parts) > 1 else []) + parts:
            if len(n) >= 4 and n not in COMMON and not re.fullmatch(r'__\w+__', n):
                out.add(n)
    return out


def _code_only(text):
    """Code with comments, docstrings and string literals blanked out (roughly), so prose in them isn't
    taken for names."""
    text = re.sub(r'"""[\s\S]*?("""|$)|\'\'\'[\s\S]*?(\'\'\'|$)', ' ', text)
    text = re.sub(r"""(['"])(?:\\.|(?!\1)[^\\\n])*\1""", ' ', text)   # alternatives can't overlap: no backtracking blow-up
    return re.sub(r'#[^\n]*', ' ', text)


def _shaped(n):
    return '_' in n.strip('_') or '.' in n or bool(re.search(r'[a-z][A-Z]', n))


def issue_names(issue):
    """Names an engineer would search for from the issue text. Identifier-shaped names (snake_case,
    camelCase, dotted) anywhere outside URLs; a plain word only when it is used as code: a whole `span`,
    called as `word(`, accessed as `.word` / `word.`, imported, or a traceback frame."""
    text = URL.sub(' ', issue)
    out = {n for n in _code_names(text) if _shaped(n)}
    spans = SPAN.findall(FENCED.sub(' ', text))
    for sp in spans:
        m = re.fullmatch(r'\s*([A-Za-z_]\w*)(?:\(\))?\s*', sp)
        if m:
            out |= _code_names(m.group(1))
    out |= _code_names(' '.join(TRACE.findall(text)))
    for n in _code_names(text):
        e = re.escape(n)
        ext = '|'.join(FILE_EXT)
        if re.search(rf'\b{e}\(|[\w)\]]\.{e}\b|\b{e}\.(?!(?:{ext})\b)[A-Za-z_]'
                     rf'|^\s*(?:>>>\s*)?(?:from\s+{e}[\w.]*\s+import|import\s+{e}\b|from\s+[\w.]+\s+import\s+[\w, (]*\b{e}\b)', text, re.M):
            out.add(n)
    return out


def candidates(known, from_issue, recent, content, first, last, anywhere=False):
    """Known names that occur in the file near the edit (or anywhere in it), best first: from the issue,
    from the latest tool result, defined in the file, identifier-shaped, rarer in the file."""
    lines = content.split('\n')
    near = content if anywhere else '\n'.join(lines[max(0, first - 141):last + 50])
    names = [n for n in known if re.search(rf'\b{re.escape(n)}\b', near)]
    count = {n: len(re.findall(rf'\b{re.escape(n)}\b', content)) for n in names}
    defined = {n for n in names if re.search(rf'(def|class)\s+{re.escape(n.rsplit(".", 1)[-1])}\b', content)}
    return sorted(names, key=lambda n: (n not in from_issue, n not in recent, n not in defined,
                                        not _shaped(n), count[n], -len(n), n))


def read_range(total, hit, first, last):
    """read_file range for an agent that saw `hit` and must end up seeing lines first..last, or None."""
    start = max(1, min(hit - 6, first - 10))
    if hit - start > 50:
        return None
    end = min(total, max(start + 79, last + 15), start + 149)
    if last > end:
        return None
    return start, end


def run_search(repo, name, f, known_file):
    """(command, stdout, hits in f that the output shows)."""
    if known_file:
        hits = repo.grep_file(name, f)
        cmd, stdout = f'grep -n "{name}" {f}', ''.join(f'{i}:{l}\n' for _, i, l in hits)
    else:
        hits = repo.git_grep(name, limit=HEAD)
        cmd, stdout = git_grep_cmd(name), ''.join(f'{p}:{i}:{l}\n' for p, i, l in hits)
    stdout = stdout[:5000]
    shown = [i for p, i, _ in hits if p == f and (f'{p}:{i}:' in stdout if not known_file
                                                    else f'\n{i}:' in '\n' + stdout)]
    return cmd, stdout, shown, len(hits)


def find_read(repo, f, content, first, last, names, known_file):
    """Search + read range that shows lines first..last of f, from a list of names in preference order.
    Returns (command, stdout, start, end) or None."""
    total = len(content.splitlines())
    best = None
    for name in names[:12]:
        cmd, stdout, shown, n_hits = run_search(repo, name, f, known_file)
        for i in shown:
            rr = read_range(total, i, first, last)
            if rr:
                score = (abs(i - first) > 60, n_hits, abs(i - first))
                if best is None or score < best[0]:
                    best = (score, cmd, stdout, *rr)
        if best and not best[0][0]:
            break
    return best and best[1:]


def anchor_read(repo, f, content, first, names):
    """First of two hops: the hit in f closest to the edit, for the best issue name that reaches f at all,
    and an 80-line read there."""
    total = len(content.splitlines())
    for name in names[:8]:
        cmd, stdout, shown, _ = run_search(repo, name, f, False)
        if shown:
            i = min(shown, key=lambda i: abs(i - first))
            s = max(1, i - 6)
            return cmd, stdout, s, min(total, s + 79)
    return None


# --- episodes ------------------------------------------------------------------------------------

class Episode:
    """Steps so far, what the agent has seen, and which lines of each file are on screen."""

    def __init__(self, issue, tree):
        self.steps, self.seen = [], issue + '\n' + tree
        self.from_issue = issue_names(issue)
        self.known = set(self.from_issue)
        self.recent = set()
        self.shown = collections.defaultdict(list)       # file -> [(start, end)] in current line numbers
        self.outputs = set()

    def on_screen(self, f, first, last):
        return any(s <= first and last <= e for s, e in self.shown[f])

    def add_read(self, content, f, cmd, stdout, s, e):
        new_names = _code_names(_code_only(stdout))
        if (cmd, stdout) not in self.outputs:      # the same search with the same output is still on screen
            self.steps.append({'kind': 'search', 'file': f, 'args': {'command': cmd},
                               'result': hf.command_result(stdout), 'output': stdout})
            self.outputs.add((cmd, stdout))
            self.seen += '\n' + cmd + '\n' + stdout
        res, snippet = hf.read_result(content, f, s, e)
        self.steps.append({'kind': 'read', 'file': f, 'args': {'filepath': f, 'start_line': s, 'end_line': e},
                           'result': res, 'code': snippet, 'start': s, 'end': e})
        self.seen += '\n' + snippet
        self.recent = new_names | _code_names(_code_only(snippet))
        self.known |= self.recent
        self.shown[f].append((s, e))

    def after_edit(self, f, first, last, old, new):
        delta = new.count('\n') - old.count('\n')
        self.shown[f] = [(s + delta, e + delta) if s > last else (s, e + delta) if e >= first else (s, e)
                         for s, e in self.shown[f]]
        self.seen += '\n' + new
        self.known |= _code_names(_code_only(new))


def locate(ep, repo, f, cur, first, last):
    """Add the search and read steps that bring lines first..last of f on screen, or return False."""
    known_file = any(s['file'] == f for s in ep.steps)
    names = candidates(ep.known, ep.from_issue, ep.recent, cur, first, last)
    found = find_read(repo, f, cur, first, last, names, known_file)
    if found:
        ep.add_read(cur, f, *found)
        return True
    if known_file:
        return False
    # Two hops: an issue name leads into the file elsewhere; that read names something near the edit.
    hop = anchor_read(repo, f, cur, first, candidates(ep.from_issue, ep.from_issue, set(), cur, 1, 0,
                                                      anywhere=True))
    if not hop:
        return False
    before = set(ep.known)
    ep.add_read(cur, f, *hop)
    if ep.on_screen(f, first, last):
        return True
    fresh = ep.recent - before
    names = candidates(fresh, set(), fresh, cur, first, last)
    found = find_read(repo, f, cur, first, last, names, True)
    if not found:
        return False
    ep.add_read(cur, f, *found)
    return True


def build(d: Path):
    meta = json.loads((d / 'meta.json').read_text())
    if not (REPOS / d.name / '.done').exists():
        return None, 'no checkout'
    if any(Path(f).name in ('setup.py', 'version.py', '_version.py', '__version__.py') for f in meta['files']):
        return None, 'setup or version file'
    tree = hf.tree_from_paths((d / 'tree.txt').read_text().split('\n'))
    issue = meta['problem_statement']
    user = hf.user_message(meta['repo'], issue, tree)
    repo = Repo(REPOS / d.name)
    per_file = []
    for f in meta['files']:
        base = (d / 'base' / f).read_text(encoding='utf-8')
        gold = (d / 'gold' / f).read_text(encoding='utf-8')
        if base == gold:
            continue
        eds, why = edits_for(base, gold)
        if eds is None:
            return None, why
        eds = drop_cosmetic(base, gold, eds)
        if eds is None:
            return None, 'cosmetic drop broke the replay'
        if any(VERSION.search(l) for o, n in eds for l in changed_lines(o, n)):
            return None, 'version string'
        if eds:
            per_file.append((f, base, reorder(base, eds)))
    n_edits = sum(len(e) for _, _, e in per_file)
    if not n_edits:
        return None, 'no source change'
    if n_edits > MAX_EDITS:
        return None, 'too many edits'
    # The file a name from the issue leads to comes first; the rest keep the patch's order.
    from_issue = issue_names(issue)

    def issue_leads(item):
        f, base, eds = item
        first = base[:base.index(eds[0][0])].count('\n') + 1
        last = first + eds[0][0].count('\n')
        names = candidates(from_issue, from_issue, set(), base, first, last)
        return find_read(repo, f, base, first, last, names, False) is None
    per_file.sort(key=issue_leads)

    ep = Episode(issue, tree)
    for f, base, eds in per_file:
        cur = base
        for old, new in eds:
            first = cur[:cur.index(old)].count('\n') + 1
            last = first + old.count('\n')
            if not ep.on_screen(f, first, last):
                if not locate(ep, repo, f, cur, first, last):
                    return None, 'no search leads to the edit'
                if old not in ep.steps[-1]['code']:
                    return None, 'edit not inside read window'
            if unseen_names(old, new, ep.seen, repo):
                return None, 'edit uses unseen names'
            cur, res, _ = hf.edit_result(cur, f, old, new)
            repo.live[f] = cur
            ep.after_edit(f, first, last, old, new)
            ep.steps.append({'kind': 'edit', 'file': f,
                             'args': {'filepath': f, 'old_string': old, 'new_string': new}, 'result': res,
                             'teacher_new': strip_comments(new, old)})
    steps = ep.steps
    out = {'instance_id': meta['instance_id'], 'repo': meta['repo'], 'split': split_of(meta['repo']),
           'problem_statement': issue, 'tree': tree, 'user': user, 'steps': steps,
           'n_edits': n_edits, 'n_reads': sum(s['kind'] == 'read' for s in steps),
           'files': meta['files'], 'FAIL_TO_PASS': meta['FAIL_TO_PASS'], 'docker_image': meta['docker_image'],
           'license': meta['license']}
    out['hash'] = episode_hash(out)
    return out, None


def episode_hash(ep):
    """What the teacher's notes are written against: the task message and every call and result."""
    return hashlib.md5(json.dumps([ep['user'], [(s['kind'], s['args'], s['result']) for s in ep['steps']]])
                       .encode()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int)
    ap.add_argument('--only', nargs='*')
    ap.add_argument('--out', type=Path, default=OUT)
    a = ap.parse_args()
    dirs = sorted(p for p in SNAP.iterdir() if (p / 'meta.json').exists())
    if a.only:
        dirs = [d for d in dirs if d.name in a.only]
    dirs = dirs[:a.limit]
    why = collections.Counter()
    seen_issue, seen_edits = set(), set()
    with a.out.open('w') as fh:
        for d in dirs:
            try:
                ep, w = build(d)
            except Exception as e:  # unreadable file, odd encoding
                ep, w = None, f'error {type(e).__name__}'
            if ep is not None:
                ki = re.sub(r'\s+', ' ', ep['problem_statement']).strip().lower()
                ke = json.dumps([s['args'] for s in ep['steps'] if s['kind'] == 'edit'])
                if ki in seen_issue or ke in seen_edits:
                    ep, w = None, 'duplicate'
                else:
                    seen_issue.add(ki)
                    seen_edits.add(ke)
            if ep is None:
                why[w] += 1
                continue
            why['kept ' + ep['split']] += 1
            fh.write(json.dumps(ep, ensure_ascii=False) + '\n')
    print(dict(why))


if __name__ == '__main__':
    main()
